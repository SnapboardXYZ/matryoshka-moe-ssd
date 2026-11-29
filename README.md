# Matryoshka-MoE-SSD

**Streaming 2.8-Trillion-Parameter (`1.5 TB`) Native 4-Bit Frontier MoEs from a Single Consumer NVMe SSD via Zero-Training Ranked `MXFP4` Neuron Slabs & Router-Proportional On-The-Fly Width Scaling**

> **[DRAFT / STAGING REPOSITORY]** — Live 92-layer post-repack `tok/s` and coding evaluation rows marked `[RUNNING]` are actively executing on `2× Tesla V100 32GB + RTX 3060 12GB + 1× Fanxiang S690Q 2TB QLC NVMe`. All I/O, cosine fidelity, and 3-layer GGUFv3 smoke-gate numbers below are measured on real `Kimi-K3.1-Pro` `MXFP4` weights.

---

## Why Existing MoE Offloaders Hit a `< 1.0 tok/s` Wall at `2.8T` Scale

Moonshot AI's **Kimi K3.1 Pro** (`2.8T` total parameters, `~104B` active/token, `93` layers, `896` routed experts/layer, `16` active/token) occupies **`1,508.9 GB`** on disk in native `MXFP4` (`17.55 MB` per routed expert). On consumer or salvage workstation hardware (`64 GB` VRAM, `62 GB` DDR4 RAM, single PCIe NVMe SSD), existing approaches fail on at least one of three axes:

1. **The Linux `mmap` 4-KB Page-Fault Trap (`113.8 MB/s`):** Stock `llama.cpp` memory-maps (`mmap`) offloaded experts and faults them in sequentially at `QD=1` in 4-KB OS pages, achieving **< 5% of NVMe hardware bandwidth** (`~0.03 tok/s`).
2. **1-Bit / 2-Bit Codebook Collapse:** Mixed-precision offloaders (`HOBBIT`, `SliceMoE`) either duplicate weights on disk or quantize cold experts to 1–2 bits. At `2.8T` depth (`92` MoE layers), 1-bit expert quantization induces severe routing drift and deterministic prose/SQL repetition loops even when all 16 experts remain active.
3. **Scattered Neuron Sparsity (`PowerInfer`):** Predicting arbitrary active neurons requires per-layer trained predictors and turns expert loads into thousands of scattered 4-KB random reads, destroying NVMe sequential stripe throughput.

---

## Core Contributions

**Matryoshka-MoE-SSD** introduces a **zero-training, zero-calibration, native `MXFP4` structural execution stack** built directly into `llama.cpp`:

### 1. Zero-Sketch Page-Aligned Matryoshka `MXFP4` Slabs (`119 × 4096` Bytes)
Without any calibration dataset or retraining, we rank each expert's `3,072` intermediate `SiTU` neurons offline on GPU by their static Jacobian-norm upper bound:

$$S_j = \| W_{\text{down}}[:, j] \|_2 \cdot \| W_{\text{gate}}[j, :] \|_2, \quad j \in \{0, \dots, 3071\}$$

Sorting neurons in descending order of $S_j$ and retaining the top $M_{\max} = 1,536$ (`50%`) cuts disk footprint from `1,508.9 GB` to **`785.1 GB`** while keeping every retained weight in **native 4.25-bit `MXFP4`**:
- `ffn_gate_exps` & `ffn_up_exps` (`[3584, 1536, 896]`): Row $j$ (`112` `MXFP4` blocks = `1,904` bytes) is copied **bit-for-bit losslessly** (`0.0` requantization error). Any top-$M$ prefix is a single contiguous byte range `[0, M × 1904)`.
- `ffn_down_exps` (`[256, 21504, 896]`): Instead of interleaving neurons along the inner row stride `[1536, 3584]`, we partition `down_exps` into **6 contiguous `[256, 3584]` `MXFP4` slabs**.
- **Exact OS Page Alignment:** Every `256`-neuron slab in `gate`, `up`, and `down` occupies **exact `487,424` bytes = `119 × 4,096` bytes** (`1.462 MB` across all 3 projections). Consequently, **any** runtime neuron width $M \in \{256, 512, 768, 1024, 1280, 1536\}$ is **one single 4-KB-aligned sequential NVMe `pread()` per projection**.

### 2. Zero-Rebuild On-The-Fly Per-Specialist Width Scaling (`Zeroed MXFP4 = 0.0`)
In `ggml`'s `block_mxfp4` representation (`1` `E8M0` scale byte + `16` `E2M1` nibble pairs), an all-zero 17-byte block decodes to $0 \times 2^{-128} = 0.0\text{f}$ identically, and $\text{SiTU}(0, 0) = 0$.

Because the MoE router runs on GPU **before** the host storage callback (`llama_moe_cache::copy_tensor`), our loader inspects the exact router confidence weights $w_1 \ge w_2 \ge \dots \ge w_K$ on every layer **in microseconds** and uploads variable neuron depths into pre-zeroed VRAM cache slots **without rebuilding or invalidating the compiled CUDA compute graph**:

| Specialist Role in Current Layer | Router Weight $w_i$ | Neurons Read ($M_i$) | NVMe Read (`gate+up+down`) | vs. Full `17.55 MB` Expert |
|---|---:|---:|---:|---:|
| Primary Heavy-Hitter | $w_i \ge 0.25$ | `1,024` – `1,536` | `5.85` – `8.77 MB` | `2.0×` – `3.0×` smaller |
| Secondary Contributor | $0.10 \le w_i < 0.25$ | `512` | `2.92 MB` | **`6.0×` smaller** |
| Minor Nuance | $0.04 \le w_i < 0.10$ | `256` | `1.46 MB` | **`12.0×` smaller** |
| Low-Weight Tail Noise | $w_i < 0.04$ | `0` (mapped to `n_zero` slot) | **`0.00 MB`** | **`∞` (skipped)** |

### 3. 2D Inverted-Pyramid Floor Allocation (`K_experts × M_neurons`)
Empirically, Kimi K3.1 Pro's `92` routed MoE layers do not contribute equally: early layers (`1–10`) perform lexical feature extraction, middle layers (`11–50`, **40 layers**) exhibit strong residual redundancy protected by `ffn_routed_norm` (`RMSNorm`), and final layers (`81–92`) perform sharp output synthesis. Live `/dev/shm/kimi_mxfp4.cfg` hot-switching (`50 ms` epoch poll) adjusts both `(K_0, K_1, K_2, K_3)` and `(M_0, M_1, M_2, M_3)` across floor bands at runtime with **zero server restarts** and intact KV cache.

### 4. Chunked `256 MiB` 4-Thread `pread()` → `cudaHostAlloc` Pinned DMA (`25.4×` Over `mmap`)
We replace OS demand-paging with `MADV_RANDOM` + a persistent 4-worker VMA-resolved `pread()` pool (`MoeIoPrefaultPool` parsing `/proc/self/maps`) that reads contiguous multi-megabyte expert slices directly into a `256 MiB` `cudaHostAlloc` pinned staging ring buffer, streaming into V100 HBM2 `ClassLRU` banks at `12+ GB/s` async PCIe Gen3×16 DMA.

### 5. `D-Spark` Target-Feature Speculative Decoding (`CUDA2`)
A `0.5B` `D-Spark` (`Q8_0`) draft model runs on an auxiliary `12 GB` GPU (`RTX 3060`), consuming live pre-norm final-layer hidden states (`t_layer_inp[n_layer]`) to verify `3–4` tokens per MoE sweep, amortizing SSD transfers across accepted tokens while avoiding speculative cache thrashing.

---

## System Architecture

```mermaid
flowchart LR
    subgraph NVMe["Consumer QLC NVMe SSD (785 GB Matryoshka MXFP4)"]
        S0["Slab 0: Top 256 Neurons (1.46 MB)"]
        S1["Slab 1: 256..511 (1.46 MB)"]
        S2["Slabs 2..5: 512..1535 (5.85 MB)"]
    end

    subgraph Host["Host CPU + 62 GiB DDR4"]
        POOL["4-Thread VMA pread() Pool"]
        PIN["256 MiB cudaHostAlloc Pinned Ring"]
    end

    subgraph V100s["2x Tesla V100 32GB (HBM2 900 GB/s)"]
        RTR["Layer Router (Top-K + Confidence w_i)"]
        LRU["10–19 GB HBM2 ClassLRU (1,710–3,400+ Slots)"]
        MMQ["Zero-Rebuild CUDA mul_mat_id (256-Slab Sum)"]
    end

    subgraph Aux["RTX 3060 12GB"]
        DSP["D-Spark Draft Model (n_max=3)"]
    end

    RTR -->|"w_i selects M_i ∈ {0,256,512,1024,1536}"| POOL
    S0 & S1 & S2 -->|"2.30–2.89 GB/s Sequential pread()"| POOL
    POOL --> PIN -->|"12 GB/s Async PCIe DMA"| LRU --> MMQ
    MMQ -->|"Hidden States t_layer_inp[93]"| DSP -->|"Draft Tokens"| RTR
```

---

## Measured Hardware Microbenchmarks (`llm123` Testbed)

**Testbed Hardware (~$1,500 street cost):**
- **Compute GPUs:** `2× NVIDIA Tesla V100-PCIE-32GB` (Volta `sm_70`, PCIe Gen3×16)
- **Draft GPU:** `1× NVIDIA GeForce RTX 3060 12GB` (Ampere `sm_86`)
- **CPU / RAM:** 8-core x86_64 CPU, `62 GiB` DDR4
- **Storage:** `1× Fanxiang S690Q 2TB` PCIe NVMe QLC SSD (`/dev/nvme0n1`)

### 1. NVMe Expert Streaming Throughput (Cold Shards `1–8` & Live 92-Layer Run)

| I/O Path | Request Size (`rareq-sz`) | Measured Bandwidth | Time per `17.55 MB` Full Expert | Time per `2.92 MB` `M=512` Expert |
|---|---:|---:|---:|---:|
| Stock `llama.cpp` `mmap` (`QD=1` page faults) | `4.0 KB` | `113.8 MB/s` | `154.2 ms` | `25.7 ms` |
| `8`-Thread `MADV_WILLNEED` + `mmap` | `~64 KB` | `186.0 MB/s` | `94.4 ms` | `15.7 ms` |
| **4-Thread VMA `pread()` → Pinned DMA (Isolated)** | **`506.7 KB`** | **`2,889.1 MB/s` (`25.4×`)** | **`6.07 ms`** | **`1.01 ms`** |
| **Live 92-Layer End-to-End (incl. PCIe + V100 Math)** | **`506.7 KB`** | **`2,296.0 MB/s` (`20.2×`)** | **`7.64 ms`** | **`1.27 ms`** |

### 2. Zero-Sketch Static Neuron Ranking Fidelity (Real `blk.1` `MXFP4` Weights, Unseen Tokens)

*Note: Every MoE block in Kimi K3.1 Pro terminates in `ffn_routed_norm` (`RMSNorm`), automatically eliminating L2 amplitude shrinkage under top-$M$ truncation so directional cosine governs downstream fidelity.*

| Retained Neurons ($M / 3072$) | Expert Footprint (`gate+up+down`) | Expert FFN Cosine | Full Layer Residual Cosine | V100 `10 GB` Cache Capacity |
|---:|---:|---:|---:|---:|
| `3,072` (`100.0%` — Uncut) | `17.55 MB` | `1.0000` | `1.00000` | `570` slots (`285`/GPU) |
| `1,536` (`50.0%` — 6 Slabs) | `8.77 MB` | `0.9608` | **`0.99957`** | `1,140` slots (`570`/GPU) |
| `1,024` (`33.3%` — 4 Slabs) | `5.85 MB` | `0.9161` | **`0.99908`** | `1,710` slots (`855`/GPU) |
| `768` (`25.0%` — 3 Slabs) | `4.39 MB` | `0.8721` | **`0.99863`** | `2,280` slots (`1,140`/GPU) |
| `512` (`16.7%` — 2 Slabs) | `2.92 MB` | `[measured in sweep]` | `[measured in sweep]` | `3,420` slots (`1,710`/GPU) |

### 3. Long-Context KV Footprint (Hybrid `69× KDA` + `24× Compressed MLA-DSA`)

Because `69 / 93` (`74.2%`) of Kimi K3.1 Pro's layers are recurrent **KDA** blocks (`0 bytes/token`, fixed `414 MB` state) and only `24` layers store compressed **MLA (`576` dims) + DSA Indexer (`128` dims)** keys (`top-2048` sparse retrieval), long-context coding sessions require ~15× less VRAM than dense-attention models:

| Context Window (`n_ctx`) | KDA Recurrent State | MLA + DSA Cache (`FP16`) | MLA + DSA Cache (`Q8_0`) | Total VRAM (`Q8_0` across `2× V100`) |
|---:|---:|---:|---:|---:|
| `4,096` | `0.41 GB` | `0.14 GB` | `0.07 GB` | **`0.48 GB`** |
| `32,768` (`32k`) | `0.41 GB` | `1.11 GB` | `0.59 GB` | **`1.00 GB`** |
| `65,536` (`64k`) | `0.41 GB` | `2.22 GB` | `1.18 GB` | **`1.59 GB`** |
| `131,072` (`128k`) | `0.41 GB` | `4.43 GB` | `2.36 GB` | **`2.77 GB`** |

### 4. End-to-End 92-Layer `Kimi-K3.1-Pro` (`2.8T`) Speed & Frontier Quality Sweep

| Configuration (`K_experts` × `M_neurons`) | NVMe Read/s | Prompt (`tok/s`) | Decode (`tok/s`) | Prose Loop-Free | SQL (`GROUP/ORDER`) | Math (`869`) | Python `TTLCache` `unittest` |
|---|---:|---:|---:|:---:|:---:|:---:|:---:|
| Stock `llama.cpp` `mmap` (`16,16,16,16` × `3072`) | `114 MB/s` | `~0.04` | `~0.03` | PASS | PASS | PASS | PASS |
| Direct `pread()` + `D-Spark n=7` (`3,1,4,8` × `3072` Uncut) | `2,296 MB/s` | `0.71` | `0.36` | **PASS** | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` |
| **2D Matryoshka (`6,3,10,16` × `1024,768,1024,1024`, `n=3`)** | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` |
| **2D Matryoshka (`4,2,6,12` × `768,512,768,1024`, `n=3`)** | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` |
| **2D Matryoshka (`3,1,4,8` × `512,512,512,768`, `n=3`)** | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` |
| **Router-Proportional On-The-Fly (`M_i(w_i)` + `19 GB` Cache)** | `[NEXT]` | `[NEXT]` | `[NEXT]` | `[NEXT]` | `[NEXT]` | `[NEXT]` | `[NEXT]` |

---

## Repository Layout

```text
matryoshka-moe-ssd/
├── cuda/
│   ├── libmxfp4_slice.cu                  # CUDA sm_70+ MXFP4 neuron norm ranker & 256-slab quantizer
│   └── fast_slice_layer.cpp               # Dual-GPU multi-threaded pread/pwrite shard repacker
├── patches/
│   └── llama-cpp-matryoshka-mxfp4.patch   # Unified diff against llama.cpp (pread DMA, 2D slabs, D-Spark)
├── scripts/
│   └── smoke_matry_mxfp4_3l.py            # 6-second 3-layer real-weight GGUFv3 verification gate
└── docs/
    └── TECHNICAL_DESIGN.md                # Mathematical proofs, memory layout & bottleneck analysis
```

## Quickstart

### 1. Build the CUDA Matryoshka Repacker & Patched `llama-server`
```bash
# Apply the engine patch to llama.cpp and compile for Volta (sm_70) / Ampere (sm_86)
cd llama.cpp
git apply ../patches/llama-cpp-matryoshka-mxfp4.patch
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="70-real;86-real"
ninja -C build -j 6 llama-server

# Compile the Dual-GPU MXFP4 256-slab neuron slicer
nvcc -O3 -arch=sm_70 --shared -Xcompiler -fPIC -include vector \
  cuda/libmxfp4_slice.cu -o cuda/libmxfp4_slice.so
g++ -O3 -shared -fPIC -pthread cuda/fast_slice_layer.cpp \
  -Lcuda -Wl,-rpath,'$ORIGIN' -lmxfp4_slice -o cuda/libfast_slice_layer.so
```

### 2. Run the 6-Second 3-Layer Smoke Gate (Always Run Before Full-Model Boot)
```bash
python3 scripts/smoke_matry_mxfp4_3l.py
```

### 3. Live Runtime Gear-Shifting (`0.05s` Hot-Switch, Zero Reload)
```bash
# Fast Gear (Turbo chat / boilerplate edits):
echo "3,1,4,8 512,512,512,768" > /dev/shm/kimi_mxfp4.cfg

# Deep / Opus Gear (hard multi-file debugging & architecture):
echo "8,4,12,16 1024,1024,1024,1536" > /dev/shm/kimi_mxfp4.cfg
```

---

## License
MIT License — Built by Garrett / Cumberland AI.
