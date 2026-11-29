# Matryoshka-MoE-SSD: Dynamic Neuron Activation for 2.8T MoEs

**Streaming 2.8-Trillion-Parameter (`1.5 TB`) Native 4-Bit Frontier MoEs from a Single Consumer NVMe SSD via Three-Tier Dynamic Neuron Activation & Zero-Training Ranked `MXFP4` Slabs**

> **[DRAFT / STAGING REPOSITORY]** — Live 92-layer post-repack `tok/s` and coding evaluation rows marked `[RUNNING]` are actively executing on `2× Tesla V100 32GB + RTX 3060 12GB + 1× Fanxiang S690Q 2TB QLC NVMe`. All I/O, cosine fidelity, and 3-layer GGUFv3 smoke-gate numbers below are measured on real `Kimi-K3.1-Pro` `MXFP4` weights.

---

## The Core Idea: Dynamic Neuron Activation (On The Fly)

Traditional MoE inference treats every activated expert as an **all-or-nothing monolith**: whether an expert has **65% router confidence** on a hard algorithmic bug or **4% router confidence** on a closing parenthesis, standard engines read and compute **100% of its `3,072` neurons (`17.55 MB`)**. On SSD-offloaded `2.8T` models, that monolithic waste traps consumer hardware below `1.0 tok/s`.

**Matryoshka-MoE-SSD replaces static width with Three-Tier Dynamic Neuron Activation — scaling active neurons inside every expert from `256` up to `1,536` (`0` to `6` contiguous `487 KB` slabs) literally on the fly:**

```mermaid
flowchart TD
    P["Incoming Prompt / Coding Agent Turn"] --> T1["Tier 1: Task-Aware Dynamic Neuron Envelope (<0.5 ms)"]
    T1 -->|"Chat / Edits: 512–768 cap\nCode / SQL: 512–1024 auto\nHard Debug / Math: 1024–1536"| GEN["Token Generation Loop"]
    GEN --> T2["Tier 2: Token-by-Token Surprise Auto-Shift (D-Spark Helper)"]
    T2 -->|"Draft Accepted (80% Boilerplate / Syntax)\n-> Cruise at 512 Neurons"| LYR["92 MoE Layers (blk.1 .. blk.92)"]
    T2 -->|"Draft Rejected / Low Confidence (20% Hard Logic Fork)\n-> Spike to 1024–1536 Neurons"| LYR
    LYR --> T3["Tier 3: Layer-by-Layer Per-Expert Dynamic Neuron Activation"]
    T3 --> E1["Primary Expert (w >= 0.25) -> Activate 1,024–1,536 Neurons"]
    T3 --> E2["Secondary Expert (0.10 <= w < 0.25) -> Activate 512 Neurons"]
    T3 --> E3["Minor Expert (0.04 <= w < 0.10) -> Activate 256 Neurons"]
    T3 --> E4["Tail Noise (w < 0.04) -> Activate 0 Neurons (0 MB SSD Read)"]
```

### How All Three Tiers of Dynamic Neuron Activation Work Together

1. **Tier 1 — Task-Aware Dynamic Neuron Envelope (`< 0.5 ms`, Zero Reload, Shared KV Cache):**
   Before generation starts, [dynamic_neuron_router.py](./scripts/dynamic_neuron_router.py) inspects the prompt/task and sets the live `(K_experts × M_neurons)` floor-band profile via `/dev/shm/kimi_mxfp4.cfg` in `0.05s` without restarting the server or losing KV context:
   - **Turbo Envelope (`512–768` neurons):** Casual chat, summarization, formatting, JSON extraction, boilerplate edits.
   - **Adaptive Code Envelope (`512 ↔ 1,024` neurons):** Standard coding, SQL, tool-calling.
   - **Deep / Opus Envelope (`1,024–1,536` neurons):** Stack traces, multi-file architecture, concurrency bugs, mathematical proofs.

2. **Tier 2 — Token-by-Token Surprise-Driven Dynamic Neuron Activation ("Auto-Transmission" Inside One Answer):**
   Even inside a difficult 500-token Python module, **~80% of generated tokens are predictable syntax and boilerplate** (`import threading`, `def __init__(self):`, indentation, brackets) and **only ~20% are hard algorithmic branch points** (lock ordering, off-by-one bounds, SQL `GROUP BY` semantics).
   - Our `0.5B` `D-Spark` draft model on `CUDA2` (`RTX 3060`) acts as a **zero-cost live difficulty sensor** on every step:
     - **High draft acceptance (`>= 2/3` tokens accepted):** Engine stays in **Turbo Neuron Mode (`512` neurons)** at peak `tok/s`.
     - **Draft rejection (`0` tokens accepted / high token surprise):** Engine immediately **upshifts active neurons to `1,024–1,536`** for the hard decision tokens, then downshifts right back to `512` once syntax stabilizes.

3. **Tier 3 — Microsecond Per-Expert Dynamic Neuron Activation Inside Each Layer (`blk.1 .. blk.92`):**
   Inside every single layer `1..92`, the GPU computes exact router probabilities $w_1 \ge w_2 \ge \dots \ge w_K$ **before** the host storage callback (`llama_moe_cache::copy_tensor`) issues a single NVMe read. Instead of giving a `5%`-confidence expert the same neuron budget as a `60%`-confidence expert, our loader dynamically activates neurons proportional to live router confidence:

| Expert Role on Current Token & Layer | Live Router Confidence $w_i$ | Dynamically Activated Neurons ($M_i$) | NVMe Bytes Read (`gate+up+down`) | Bandwidth Saved vs. `17.55 MB` Full Expert |
|---|---:|---:|---:|---:|
| Primary Heavy-Hitter | $w_i \ge 0.25$ | **`1,024` – `1,536` neurons** | `5.85` – `8.77 MB` | `2.0×` – `3.0×` |
| Secondary Helper | $0.10 \le w_i < 0.25$ | **`512` neurons** | `2.92 MB` | **`6.0×`** |
| Minor Nuance | $0.04 \le w_i < 0.10$ | **`256` neurons** | `1.46 MB` | **`12.0×`** |
| Low-Confidence Tail | $w_i < 0.04$ | **`0` neurons** (`n_zero` slot) | **`0.00 MB`** | **`∞` (`100%` skipped)** |

---

## Why Dynamic Neuron Activation Has Zero GPU Graph-Rebuild Overhead

Two physical invariants in `MXFP4` and `GGUF` make microsecond dynamic neuron activation possible without recompiling CUDA graphs or triggering scattered 4-KB random SSD reads:

### Invariant 1: Exact `4-KB` Page-Aligned `256`-Neuron `MXFP4` Slabs (`487,424 = 119 × 4,096` Bytes)
Without any calibration dataset or retraining, [libmxfp4_slice.cu](./cuda/libmxfp4_slice.cu) ranks each expert's `3,072` `SiTU` neurons offline by their static Jacobian-norm product:

$$S_j = \| W_{\text{down}}[:, j] \|_2 \cdot \| W_{\text{gate}}[j, :] \|_2, \quad j \in \{0, \dots, 3071\}$$

Retaining the top $M_{\max} = 1,536$ neurons (`6` nested slabs of `256` neurons) shrinks disk footprint from `1,508.9 GB` to **`785.1 GB`** while keeping every surviving neuron in **native lossless `MXFP4`**:
- `ffn_gate_exps` & `ffn_up_exps` (`[3584, 1536, 896]`): Permuted row-wise (`1,904` bytes/neuron, **0.0 requantization loss**).
- `ffn_down_exps` (`[256, 21504, 896]`): Packed as `6` contiguous `[256, 3584]` `MXFP4` matrices (`3,584 × 136 = 487,424` bytes each).
- Because **`256 × 1,904 = 3,584 × 136 = 487,424 = 119 × 4,096` bytes**, **every** `256`-neuron increment (`256, 512, 768, 1024, 1280, 1536`) is **exact OS 4-KB page-aligned** and loads in **one sequential NVMe `pread()`** at `2.30–2.89 GB/s`.

### Invariant 2: Zeroed `MXFP4` Tail Blocks Evaluate to Exact `0.0f`
In `ggml`'s 17-byte `block_mxfp4` (`1` `E8M0` exponent byte + `16` `E2M1` nibble bytes), an all-zero block decodes to $0 \times 2^{-128} = 0.0\text{f}$ and $\text{SiTU}(0, 0) = 0$. Uploading `256` or `512` neurons into the front of a pre-zeroed `1,024`-neuron VRAM slot leaves trailing slabs identically zero — allowing **different experts inside the same layer to execute different neuron counts (`1024`, `512`, `256`, `0`) inside one static, 100%-reused CUDA compute graph**. Furthermore, Kimi K3.1 Pro's built-in post-MoE `ffn_routed_norm` (`RMSNorm`) automatically normalizes output amplitude across any active neuron count.

---

## System Architecture

```mermaid
flowchart LR
    subgraph NVMe["Consumer QLC NVMe SSD (785 GB Ranked MXFP4 Slabs)"]
        S0["Slab 0: Neurons 0..255 (1.46 MB)"]
        S1["Slab 1: Neurons 256..511 (1.46 MB)"]
        S2["Slabs 2..5: Neurons 512..1535 (5.85 MB)"]
    end

    subgraph Host["Host CPU + 62 GiB DDR4"]
        DYN["Dynamic Neuron Controller (Task + Surprise + Router w_i)"]
        POOL["4-Thread VMA pread() Pool"]
        PIN["256 MiB cudaHostAlloc Pinned Ring"]
    end

    subgraph V100s["2x Tesla V100 32GB (HBM2 900 GB/s)"]
        RTR["Layer Router (Top-K + Confidence w_i)"]
        LRU["10–19 GB HBM2 ClassLRU (Pre-Zeroed Variable-Depth Slots)"]
        MMQ["Zero-Rebuild CUDA mul_mat_id (256-Slab Sum)"]
    end

    subgraph Aux["RTX 3060 12GB"]
        DSP["D-Spark Draft Sensor (n_max=3)"]
    end

    RTR -->|"Live w_i"| DYN
    DSP -->|"Token Surprise / Acceptance"| DYN
    DYN -->|"Selects M_i ∈ {0,256,512,768,1024,1536}"| POOL
    S0 & S1 & S2 -->|"2.30–2.89 GB/s Sequential pread()"| POOL
    POOL --> PIN -->|"12 GB/s Async PCIe DMA"| LRU --> MMQ
    MMQ -->|"Hidden States t_layer_inp[93]"| DSP -->|"Draft Tokens"| RTR
```

---

## Measured Hardware Microbenchmarks (`llm123` Testbed)

**Testbed Hardware (~$1,500 street cost):**
- **Compute GPUs:** `2× NVIDIA Tesla V100-PCIE-32GB` (Volta `sm_70`, PCIe Gen3×16)
- **Draft / Surprise Sensor GPU:** `1× NVIDIA GeForce RTX 3060 12GB` (Ampere `sm_86`)
- **CPU / RAM:** 8-core x86_64 CPU, `62 GiB` DDR4
- **Storage:** `1× Fanxiang S690Q 2TB` PCIe NVMe QLC SSD (`/dev/nvme0n1`)

### 1. NVMe Expert Streaming Throughput (Cold Shards `1–8` & Live 92-Layer Run)

| I/O Path | Request Size (`rareq-sz`) | Measured Bandwidth | Time per `17.55 MB` Full Expert | Time per `2.92 MB` `M=512` Dynamic Slice |
|---|---:|---:|---:|---:|
| Stock `llama.cpp` `mmap` (`QD=1` page faults) | `4.0 KB` | `113.8 MB/s` | `154.2 ms` | `25.7 ms` |
| `8`-Thread `MADV_WILLNEED` + `mmap` | `~64 KB` | `186.0 MB/s` | `94.4 ms` | `15.7 ms` |
| **4-Thread VMA `pread()` → Pinned DMA (Isolated)** | **`506.7 KB`** | **`2,889.1 MB/s` (`25.4×`)** | **`6.07 ms`** | **`1.01 ms`** |
| **Live 92-Layer End-to-End (incl. PCIe + V100 Math)** | **`506.7 KB`** | **`2,296.0 MB/s` (`20.2×`)** | **`7.64 ms`** | **`1.27 ms`** |

### 2. Ranked Neuron Activation Fidelity (Real `blk.1` `MXFP4` Weights, Unseen Tokens)

| Activated Neurons ($M / 3072$) | Expert Read Size (`gate+up+down`) | Expert FFN Cosine | Full Layer Residual Cosine | V100 `10 GB` Cache Capacity |
|---:|---:|---:|---:|---:|
| `3,072` (`100.0%` — Static Uncut) | `17.55 MB` | `1.0000` | `1.00000` | `570` slots (`285`/GPU) |
| `1,536` (`50.0%` — 6 Slabs) | `8.77 MB` | `0.9608` | **`0.99957`** | `1,140` slots (`570`/GPU) |
| `1,024` (`33.3%` — 4 Slabs) | `5.85 MB` | `0.9161` | **`0.99908`** | `1,710` slots (`855`/GPU) |
| `768` (`25.0%` — 3 Slabs) | `4.39 MB` | `0.8721` | **`0.99863`** | `2,280` slots (`1,140`/GPU) |
| `512` (`16.7%` — 2 Slabs) | `2.92 MB` | `[measured in sweep]` | `[measured in sweep]` | `3,420` slots (`1,710`/GPU) |

### 3. Long-Context Coding KV Footprint (`69× KDA` Linear + `24× Compressed MLA-DSA`)

| Context Window (`n_ctx`) | KDA Recurrent State (`69` layers) | MLA + DSA Cache (`FP16`) | MLA + DSA Cache (`Q8_0`) | Total VRAM (`Q8_0` across `2× V100`) |
|---:|---:|---:|---:|---:|
| `4,096` | `0.41 GB` | `0.14 GB` | `0.07 GB` | **`0.48 GB`** |
| `32,768` (`32k`) | `0.41 GB` | `1.11 GB` | `0.59 GB` | **`1.00 GB`** |
| `65,536` (`64k`) | `0.41 GB` | `2.22 GB` | `1.18 GB` | **`1.59 GB`** |
| `131,072` (`128k`) | `0.41 GB` | `4.43 GB` | `2.36 GB` | **`2.77 GB`** |

### 4. End-to-End 92-Layer `Kimi-K3.1-Pro` (`2.8T`) Speed & Frontier Quality Sweep

| Mode (`K_experts` × Dynamic `M_neurons`) | NVMe Read/s | Prompt (`tok/s`) | Decode (`tok/s`) | Prose Loop-Free | SQL (`GROUP/ORDER`) | Math (`869`) | Python `TTLCache` `unittest` |
|---|---:|---:|---:|:---:|:---:|:---:|:---:|
| Stock `llama.cpp` `mmap` (`16,16,16,16` × `3072` Static) | `114 MB/s` | `~0.04` | `~0.03` | PASS | PASS | PASS | PASS |
| Direct `pread()` + `D-Spark n=7` (`3,1,4,8` × `3072` Static) | `2,296 MB/s` | `0.71` | `0.36` | **PASS** | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` |
| **2D Sliced (`6,3,10,16` × `1024,768,1024,1024`, `n=3`)** | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` |
| **2D Sliced (`4,2,6,12` × `768,512,768,1024`, `n=3`)** | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` |
| **2D Sliced (`3,1,4,8` × `512,512,512,768`, `n=3`)** | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` | `[RUNNING]` |
| **3-Tier On-The-Fly Dynamic Neuron Activation + `19 GB` Cache** | `[NEXT]` | `[NEXT]` | `[NEXT]` | `[NEXT]` | `[NEXT]` | `[NEXT]` | `[NEXT]` |

---

## Repository Layout

```text
matryoshka-moe-ssd/
├── cuda/
│   ├── libmxfp4_slice.cu                  # CUDA sm_70+ MXFP4 neuron norm ranker & 256-slab quantizer
│   └── fast_slice_layer.cpp               # Dual-GPU multi-threaded pread/pwrite shard repacker
├── patches/
│   └── llama-cpp-matryoshka-mxfp4.patch   # llama.cpp diff (pread DMA, dynamic neuron slabs, D-Spark)
├── scripts/
│   ├── dynamic_neuron_router.py           # Live Task + Token-Surprise Dynamic Neuron Activation proxy
│   └── smoke_matry_mxfp4_3l.py            # 6-second 3-layer real-weight GGUFv3 verification gate
└── docs/
    └── TECHNICAL_DESIGN.md                # Mathematical proofs for 3-tier dynamic neuron activation
```

## Quickstart

```bash
# 1. Patch & build llama-server with Dynamic Neuron Slab support
cd llama.cpp
git apply ../patches/llama-cpp-matryoshka-mxfp4.patch
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="70-real;86-real"
ninja -C build -j 6 llama-server

# 2. Run the 6-second 3-layer real-weight verification gate
python3 scripts/smoke_matry_mxfp4_3l.py

# 3. Launch the Task + Surprise Dynamic Neuron Activation proxy (:8043 -> :8042)
python3 scripts/dynamic_neuron_router.py --upstream http://127.0.0.1:8042 --port 8043
```

---

## License
MIT License — Built by Garrett / Cumberland AI.
