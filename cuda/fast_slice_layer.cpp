#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

extern "C" {
    void * slice_init(int dev_id, int max_batch);
    int slice_run_batch(void * c, int n_exp, int score_mode,
                        const void * hg, const void * hu, const void * hd,
                        void * og, void * ou, void * od);
    void slice_free(void * c);
}

static bool full_pread(int fd, uint8_t * buf, size_t len, off_t off) {
    size_t got = 0;
    while (got < len) {
        ssize_t n = ::pread(fd, buf + got, len - got, off + (off_t)got);
        if (n <= 0) return false;
        got += (size_t)n;
    }
    return true;
}

static bool full_pwrite(int fd, const uint8_t * buf, size_t len, off_t off) {
    size_t put = 0;
    while (put < len) {
        ssize_t n = ::pwrite(fd, buf + put, len - put, off + (off_t)put);
        if (n <= 0) return false;
        put += (size_t)n;
    }
    return true;
}

// Persistent dual-V100 slicer library callable from Python!
extern "C" {
struct DualSlice {
    void * c0;
    void * c1;
};

DualSlice * dual_init() {
    DualSlice * d = new DualSlice();
    d->c0 = slice_init(0, 64);
    d->c1 = slice_init(1, 64);
    return d;
}

int dual_repack_layer(
    DualSlice * d,
    int in_fd,  uint64_t g_in_off,  uint64_t u_in_off,  uint64_t d_in_off,
    int out_fd, uint64_t g_out_off, uint64_t u_out_off, uint64_t d_out_off
) {
    static constexpr size_t EXP_IN  = 5849088ULL;
    static constexpr size_t EXP_OUT = 2924544ULL;
    int err0 = 0, err1 = 0;

    auto worker = [&](void * ctx, int e_begin, int e_end, int * out_err) {
        const int BS = 64;
        std::vector<uint8_t> gi(BS * EXP_IN), ui(BS * EXP_IN), di(BS * EXP_IN);
        std::vector<uint8_t> go(BS * EXP_OUT), uo(BS * EXP_OUT), do_buf(BS * EXP_OUT);
        for (int e = e_begin; e < e_end; e += BS) {
            int cur = (e + BS <= e_end) ? BS : (e_end - e);
            size_t ib = (size_t)cur * EXP_IN;
            size_t ob = (size_t)cur * EXP_OUT;

            // Parallel 3-way pread across gate, up, down!
            bool ok_g = false, ok_u = false, ok_d = false;
            std::thread tg([&]() { ok_g = full_pread(in_fd, gi.data(), ib, (off_t)(g_in_off + (size_t)e * EXP_IN)); });
            std::thread tu([&]() { ok_u = full_pread(in_fd, ui.data(), ib, (off_t)(u_in_off + (size_t)e * EXP_IN)); });
            ok_d = full_pread(in_fd, di.data(), ib, (off_t)(d_in_off + (size_t)e * EXP_IN));
            tg.join(); tu.join();
            if (!ok_g || !ok_u || !ok_d) { *out_err = -10; return; }

            int rc = slice_run_batch(ctx, cur, 0, gi.data(), ui.data(), di.data(), go.data(), uo.data(), do_buf.data());
            if (rc != 0) { *out_err = rc; return; }

            bool wg = false, wu = false, wd = false;
            std::thread twg([&]() { wg = full_pwrite(out_fd, go.data(), ob, (off_t)(g_out_off + (size_t)e * EXP_OUT)); });
            std::thread twu([&]() { wu = full_pwrite(out_fd, uo.data(), ob, (off_t)(u_out_off + (size_t)e * EXP_OUT)); });
            wd = full_pwrite(out_fd, do_buf.data(), ob, (off_t)(d_out_off + (size_t)e * EXP_OUT));
            twg.join(); twu.join();
            if (!wg || !wu || !wd) { *out_err = -20; return; }
        }
    };

    std::thread t0(worker, d->c0, 0,   448, &err0);
    std::thread t1(worker, d->c1, 448, 896, &err1);
    t0.join();
    t1.join();
    return err0 != 0 ? err0 : err1;
}

void dual_free(DualSlice * d) {
    if (!d) return;
    slice_free(d->c0);
    slice_free(d->c1);
    delete d;
}
}
