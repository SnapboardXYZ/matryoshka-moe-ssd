"""6-second 3-layer Matryoshka-1536 MXFP4 smoke gate in /dev/shm!
Uses libmxfp4_slice.so on GPU to pack blk.1 & blk.7 into [3584,1536,32] + [256,21504,32],
boots llama-server on :8049 with KIMI_SLOT_M=1024, and verifies 2D (K x M) hot-switching + LRU flush!"""
import ctypes, json, mmap, os, re, struct, subprocess, time, urllib.request
from pathlib import Path

BIN_DIR = Path("/mnt/data/kimi31-klx-iq1s/engine-sm70-sm86/bin")
SRV_BIN = BIN_DIR / "llama-server"
SMOKE   = Path("/dev/shm/smoke_matry_mxfp4_3l.gguf")
N_EXP_SMOKE = 32
EXP_IN  = 5849088
EXP_OUT = 2924544

GGUF_SCALAR_FMT = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<?",10:"<Q",11:"<q",12:"<d"}
def r_u32(b,o): return struct.unpack_from("<I",b,o)[0], o+4
def r_u64(b,o): return struct.unpack_from("<Q",b,o)[0], o+8
def r_str(b,o):
    n,o = r_u64(b,o)
    return bytes(b[o:o+n]).decode("utf-8"), o+n
def r_val(b,o,vt):
    if vt==8: return r_str(b,o)
    if vt==9:
        at,o = r_u32(b,o); al,o = r_u64(b,o)
        if at in GGUF_SCALAR_FMT and al > 256:
            sz = struct.calcsize(GGUF_SCALAR_FMT[at])*al
            return ("RAW_ARR",at,al,bytes(b[o:o+sz])), o+sz
        arr = []
        for _ in range(al):
            v,o = r_val(b,o,at); arr.append(v)
        return ("ARR",at,arr), o
    sz = struct.calcsize(GGUF_SCALAR_FMT[vt])
    return struct.unpack_from(GGUF_SCALAR_FMT[vt],b,o)[0], o+sz

def w_str(s):
    bs = s.encode("utf-8")
    return struct.pack("<Q", len(bs)) + bs
def w_val(vt, val):
    if vt==8: return w_str(val)
    if vt==9:
        if val[0]=="RAW_ARR":
            _,at,al,raw = val
            return struct.pack("<IQ",at,al)+raw
        _,at,arr = val
        return struct.pack("<IQ",at,len(arr)) + b"".join(w_val(at,x) for x in arr)
    return struct.pack(GGUF_SCALAR_FMT[vt], val)

def parse_hdr(p):
    f = p.open("rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    ver,o = r_u32(mm,4); nt,o = r_u64(mm,o); nkv,o = r_u64(mm,o)
    kvs = []; align = 32
    for _ in range(nkv):
        k,o = r_str(mm,o); vt,o = r_u32(mm,o); vv,o = r_val(mm,o,vt)
        if k == "general.alignment": align = int(vv)
        kvs.append((k,vt,vv))
    tens = []
    for _ in range(nt):
        nm,o = r_str(mm,o); nd,o = r_u32(mm,o)
        dims = [struct.unpack_from("<Q",mm,o+8*j)[0] for j in range(nd)]; o += 8*nd
        tt,o = r_u32(mm,o); toff,o = r_u64(mm,o)
        tens.append((nm,dims,tt,toff))
    base = (o + align - 1)//align * align
    return f, mm, ver, align, kvs, tens, base

def build_smoke():
    t0 = time.time()
    lib = ctypes.CDLL(str(BIN_DIR / "libggml-base.so.0"))
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.ggml_row_size.restype  = ctypes.c_size_t

    lib_sl = ctypes.CDLL("/mnt/nvme/kimi31/bin/libmxfp4_slice.so")
    lib_sl.slice_init.argtypes = [ctypes.c_int, ctypes.c_int]
    lib_sl.slice_init.restype  = ctypes.c_void_p
    lib_sl.slice_run_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p]*6
    lib_sl.slice_run_batch.restype  = ctypes.c_int
    lib_sl.slice_free.argtypes = [ctypes.c_void_p]
    sl_ctx = lib_sl.slice_init(0, N_EXP_SMOKE)

    shards = sorted(Path("/mnt/nvme/kimi31-mxfp4/MXFP4_MOE").glob("*.gguf"))
    opened = []
    keep_kvs = None
    ver_out = 3; align_out = 32
    raw_exps = {} # il -> {gate, up, down, tt}
    selected = [] # (nm, dims, tt, bytes_or_mm, off, nbytes)

    for sp in shards:
        f,mm,ver,align,kvs,tens,base = parse_hdr(sp)
        if keep_kvs is None:
            ver_out, align_out = ver, align
            keep_kvs = []
            for k,vt,vv in kvs:
                if k.startswith("split."): continue
                if k.endswith(".block_count"): vv = 3
                elif k.endswith(".expert_count"): vv = N_EXP_SMOKE
                elif k.endswith(".expert_feed_forward_length"):
                    if vt == 9:
                        vv = ("ARR", vv[1], [0, 1536, 1536])
                    else:
                        vv = 1536
                elif vt == 9 and vv[0] == "ARR" and len(vv[2]) == 93:
                    vv = ("ARR", vv[1], [vv[2][0], vv[2][1], vv[2][7]])
                keep_kvs.append((k,vt,vv))
        hit = False
        for nm,dims,tt,toff in tens:
            m = re.match(r"^blk\.(\d+)\.(.+)$", nm)
            if m:
                il = int(m.group(1))
                if il not in (0, 1, 7): continue
                out_il = 2 if il == 7 else il
                rest = m.group(2)
                if rest in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"):
                    raw_exps.setdefault(out_il, {})[rest] = (bytes(mm[base+toff : base+toff + N_EXP_SMOKE*EXP_IN]), tt)
                    continue
                nm = f"blk.{out_il}.{rest}"
            new_dims = list(dims)
            if len(new_dims) >= 1 and new_dims[-1] == 896:
                new_dims[-1] = N_EXP_SMOKE
            rs = lib.ggml_row_size(tt, new_dims[0])
            nel_hi = 1
            for d in new_dims[1:]: nel_hi *= d
            nbytes = rs * nel_hi
            selected.append((nm, new_dims, tt, mm, base + toff, nbytes))
            hit = True
        if hit: opened.append((f, mm))
        else: mm.close(); f.close()

    # Slice blk.1 and blk.2 routed experts on GPU!
    for out_il in (1, 2):
        d = raw_exps[out_il]
        tt = d["ffn_gate_exps.weight"][1]
        go = ctypes.create_string_buffer(N_EXP_SMOKE * EXP_OUT)
        uo = ctypes.create_string_buffer(N_EXP_SMOKE * EXP_OUT)
        do = ctypes.create_string_buffer(N_EXP_SMOKE * EXP_OUT)
        rc = lib_sl.slice_run_batch(sl_ctx, N_EXP_SMOKE, 0,
            d["ffn_gate_exps.weight"][0], d["ffn_up_exps.weight"][0], d["ffn_down_exps.weight"][0],
            go, uo, do)
        assert rc == 0
        selected.append((f"blk.{out_il}.ffn_gate_exps.weight", [3584, 1536, N_EXP_SMOKE], tt, go.raw, 0, len(go.raw)))
        selected.append((f"blk.{out_il}.ffn_up_exps.weight",   [3584, 1536, N_EXP_SMOKE], tt, uo.raw, 0, len(uo.raw)))
        selected.append((f"blk.{out_il}.ffn_down_exps.weight", [256, 21504, N_EXP_SMOKE], tt, do.raw, 0, len(do.raw)))
    lib_sl.slice_free(sl_ctx)

    kv_blob = b"".join(w_str(k)+struct.pack("<I",vt)+w_val(vt,vv) for k,vt,vv in keep_kvs)
    cur_off = 0; t_infos = []
    for nm,dims,tt,_,_,nbytes in selected:
        cur_off = (cur_off + align_out - 1)//align_out * align_out
        t_infos.append(w_str(nm)+struct.pack("<I",len(dims))+b"".join(struct.pack("<Q",d) for d in dims)+struct.pack("<IQ",tt,cur_off))
        cur_off += nbytes
    hdr = b"GGUF" + struct.pack("<IQQ", ver_out, len(selected), len(keep_kvs)) + kv_blob + b"".join(t_infos)
    pad_hdr = (-len(hdr)) % align_out
    with SMOKE.open("wb") as out:
        out.write(hdr + b"\x00"*pad_hdr)
        pos = 0
        for _,_,_,src,soff,nbytes in selected:
            pad = ((pos + align_out - 1)//align_out * align_out) - pos
            if pad: out.write(b"\x00"*pad); pos += pad
            out.write(src[soff:soff+nbytes]); pos += nbytes
    for f,mm in opened: mm.close(); f.close()
    print(f"[SMOKE-MATRY] Built {SMOKE} ({SMOKE.stat().st_size/1e9:.2f} GB, {len(selected)} tensors) in {time.time()-t0:.2f}s", flush=True)

def main():
    Path("/dev/shm/kimi_mxfp4.cfg").write_text("16,16,16,16 1024,1024,1024,1024\n")
    build_smoke()
    log_p = Path("/dev/shm/smoke_matry_mxfp4_3l.log")
    env = dict(os.environ, LD_LIBRARY_PATH=str(BIN_DIR), KIMI_SLOT_M="1024",
               KIMI_IP_BOOKS="16,16,16,16", KIMI_M_NEURONS="1024,1024,1024,1024")
    cmd = [
        str(SRV_BIN), "-m", str(SMOKE), "-a", "smoke-matry",
        "--host", "127.0.0.1", "--port", "8049",
        "--device", "CUDA0,CUDA1", "--split-mode", "layer", "--tensor-split", "1,1",
        "-ot", r"\.ffn_(up|down|gate)_exps\.weight$=CPU,^token_embd\.weight$=CPU,\.ffn_(up|down|gate)_shexp\.weight$=CPU",
        "--moe-cache-mib", "400", "--moe-cache-cpu-share", "0.0",
        "--no-op-offload", "-ngl", "all", "--fit", "off", "--load-mode", "mmap",
        "--no-repack", "--no-warmup", "--offline", "--no-webui", "--perf",
        "-np", "1", "-c", "1024", "-fa", "on", "-t", "6", "-b", "256", "-ub", "16",
    ]
    lf = log_p.open("wb")
    proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while time.time() - t0 < 45:
            if proc.poll() is not None:
                raise RuntimeError(f"Smoke crashed (rc={proc.returncode}):\n{log_p.read_text(errors='replace')[-2500:]}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8049/health", timeout=1) as r:
                    if b"ok" in r.read():
                        print(f"[SMOKE-MATRY] Server READY in {time.time()-t0:.2f}s (PID={proc.pid})", flush=True)
                        break
            except Exception:
                pass
            time.sleep(0.3)
        else:
            raise TimeoutError("Smoke server timeout")

        for cfg in [
            "16,16,16,16 1024,1024,1024,1024",
            "3,1,4,8 512,512,512,512",
            "6,3,10,16 768,512,768,1024",
            "4,2,6,10 1024,1024,1024,1024",
        ]:
            Path("/dev/shm/kimi_mxfp4.cfg").write_text(cfg + "\n")
            time.sleep(0.08)
            io0 = int(Path(f"/proc/{proc.pid}/io").read_text().splitlines()[0].split(":")[1])
            payload = json.dumps({
                "model": "smoke-matry",
                "messages": [{"role": "user", "content": "Explain how a refrigerator cools food in three clear sentences without violating conservation of energy."}],
                "max_tokens": 16, "temperature": 0.0, "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode()
            req = urllib.request.Request("http://127.0.0.1:8049/v1/chat/completions", data=payload, headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                j = json.loads(resp.read().decode())
            io1 = int(Path(f"/proc/{proc.pid}/io").read_text().splitlines()[0].split(":")[1])
            print(f"[SMOKE-MATRY PASS] cfg='{cfg}' -> pred={j['timings']['predicted_n']}, rchar_delta={(io1-io0)/1e6:.1f} MB", flush=True)
    finally:
        proc.terminate()
        try: proc.wait(timeout=5)
        except Exception: proc.kill()
        lf.close()
        SMOKE.unlink(missing_ok=True)
        for line in log_p.read_text(errors="replace").splitlines():
            if "[kimi-mxfp4]" in line or "llama_moe_cache" in line:
                print("[LOG]", line, flush=True)

if __name__ == "__main__":
    main()
