# Matryoshka-MoE-SSD: Dynamic Specialist-Set & Neuron Activation for 2.8T MoEs

**Running `Kimi-K3.1-Pro` (`2.8T`, `1.5 TB` Native `MXFP4`, 93 Layers, 896 Routed Experts/Layer) on a Single Consumer PCIe Gen3 NVMe SSD at `2.5–3.9 tok/s` Decode & `4.7–5.1 tok/s` Long-Prompt Prefill (`80–125×` Faster than Stock `mmap`)**

---

## Overview

Standard MoE inference treats both **specialist count ($K$)** and **expert FFN width ($M$)** as rigid constants: whether an expert has **65% router confidence** on a subtle concurrency bug or **3% router confidence** on a closing bracket, stock engines read and compute all `16` experts at full `3,072`-neuron width (`17.55 MB/expert`, `27.4 GB/token`). On consumer PCIe Gen3×4 NVMe hardware (`2.4 GB/s` physical ceiling), stock `mmap` stalls at **`0.03 tok/s` (`114 MB/s`)**.

**Matryoshka-MoE-SSD (`V4.2`)** combines five orthogonal systems breakthroughs to stream a `2.8T` frontier model from a single consumer SSD on `2× Tesla V100 32GB + 1× RTX 3060 12GB + 62 GiB DDR4`:

1. **Zero-Training `256`-Neuron `MXFP4` Matryoshka Slab Repack (`1,508.9 GB → 785.1 GB`):**
   Ranks all `3,072` `SiTU` neurons of all `82,432` routed experts offline by $S_j = \|W_{\text{down}}[:, j]\|_2 \cdot \|W_{\text{gate}}[j, :]\|_2$ and repacks `ffn_down_exps` into `6` contiguous `[256, 3584]` `MXFP4` slabs of **`487,424 = 119 × 4,096` bytes** (`exact 4-KB OS page alignment` across `gate`, `up`, and `down` with **0.0 requantization loss** on `gate`/`up`).
2. **True Unbiased Router-Weight Sorting + Per-Expert Dynamic Neuron Width:**
   Fixes `ggml-cuda` `topk_moe`'s load-balancing bias ordering (`selection_probs = probs + exp_probs_b`) with zero extra GPU syncs so `rank 0` is guaranteed to be the true #1 specialist (`1,536` neurons), mid-ranks run `768` neurons, and tail helpers run `512` neurons inside a **100%-reused static CUDA graph** (with incremental slab upgrades when a cached `512`-neuron helper is promoted to lead specialist).
3. **Cache-Aware Dynamic Specialist-Set Switching (`Top-P` Confidence Cutoff + Free VRAM Hits):**
   Each layer dynamically collapses its active specialist set on confident tokens (routing cold low-confidence misses past cumulative confidence $P_{\text{cut}} \in [0.65, 0.78]$ to permanently zeroed GPU bank slots — `0` NVMe reads, `0` cache evictions) while **retaining already-cached L1 VRAM helpers active for free** and automatically expanding up to `4,2,6,12` / `6,3,10,16` on uncertain reasoning layers.
4. **Two-Tier `58 GiB` Specialist Memory Hierarchy (`20 GiB` V100 HBM2 L1 + `38 GiB` Scan-Resistant TinyLFU DDR4 Slab L2):**
   Shrinking only the 8 giant `Q8_0` dense/shared-expert projection families in Shards `31–33` to `Q4_K` frees `22.3 GiB` of VRAM, moving 100% of `ffn_*_shexp` onto `900 GB/s` V100 HBM2 and doubling L1 `ClassLRU` to `20 GiB` (`2,324` variable-depth GPU slots), backed by an `81,747`-slab (`38 GiB`) TinyLFU DDR4 L2 cache (`POSIX_FADV_RANDOM` + `POSIX_FADV_DONTNEED` + prefill scan protection + per-GPU `24 MiB` ping-pong pinned DMA).
5. **Hybrid `ngram-mod` + `D-Spark` (`CUDA2`) Speculative Verification (`Up to 87.6%` Code Acceptance):**
   Pairs rolling prompt/context n-gram suffix lookup with a `0.5B` parallel diffusion/Markov `D-Spark` drafter pinned on an auxiliary `RTX 3060`, achieving **`66.8%` draft acceptance (`5.68` tokens/step)** on fresh Python generation and **`87.6%` acceptance (`5.95` tokens/step)** on multi-turn code refactoring.

---

## Architecture (`V4.2`)

```mermaid
flowchart LR
    subgraph NVMe["Consumer Gen3x4 NVMe SSD (785 GB Ranked MXFP4 Slabs)"]
        S0["Core Slabs 0..1: Neurons 0..511 (2.92 MB)"]
        S2["Upper Slabs 2..5: Neurons 512..1535 (5.85 MB)"]
    end

    subgraph Host["Host i7-9700K + 62 GiB DDR4"]
        L2["38 GiB TinyLFU L2 Slab Cache\n(81,747 x 476 KiB Core Slabs, Scan-Resistant)"]
        DMA["Per-GPU Ping-Pong Pinned DMA\n(6-Thread Ascending-LBA pread + FADV_RANDOM)"]
    end

    subgraph V100s["2x Tesla V100 32GB (HBM2 900 GB/s)"]
        RTR["Layer Router + Unbiased Weight Sort\n+ Cache-Aware Top-P Set Cutoff"]
        L1["20 GiB HBM2 L1 ClassLRU\n(2,324 Variable-Depth Slots + Zero Slots)"]
        SHEXP["Resident Q4_K Shared Experts + MLA/KDA"]
    end

    subgraph Aux["RTX 3060 12GB"]
        SPEC["Hybrid ngram-mod + D-Spark Drafter\n(5.68 - 5.95 Accepted Tokens/Step on Code)"]
    end

    S0 & S2 -->|"2.30 - 2.45 GB/s Sequential pread()"| L2
    L2 -->|"28 GB/s DDR4 -> 13 GB/s Dual PCIe x8"| DMA --> L1
    RTR -->|"Free Hit or Zero-Slot Gate"| L1
    L1 & SHEXP -->|"Hidden States"| SPEC -->|"Candidate Draft Block"| RTR
```

---

## Measured 92-Layer `Kimi-K3.1-Pro` (`2.8T`) Progression on `llm123`

**Testbed Hardware:** `2× Tesla V100-PCIE-32GB` (PCIe Gen3×8), `1× RTX 3060 12GB`, `Intel Core i7-9700K` (8C), `62 GiB DDR4`, `1× Fanxiang S690Q 2TB` QLC NVMe (capped at PCIe Gen3×4 = `2.4 GB/s` physical link ceiling).

| Engine Generation & Active Config | Disk Footprint | Prompt Read (`tok/s`) | Decode (`tok/s`) | Draft Acceptance | Prose (Loop-Free) | SQL (`GROUP / ORDER`) | Exact Math (`869`) | Python `TTLCache` Coding |
|---|---:|---:|---:|---:|:---:|:---:|:---:|:---:|
| Stock `llama.cpp` `mmap` (`16,16,16,16` × `3072`) | `1,508.9 GB` | `~0.04` | `~0.03` | — | PASS | PASS | PASS | PASS |
| **V1:** 4-Thread `pread()` + `D-Spark` (`3,1,4,8` × `3072` Uncut) | `1,508.9 GB` | `0.71` | `0.36` | `26.7%` | **PASS** | PASS | PASS | — |
| **V2:** Matryoshka Uniform `1,024` (`4,2,6,12` × `1024`, `10 GB` L1) | `785.1 GB` | `2.05` | `1.38` | `49.1%` | Drift | Partial | **`869` (PASS)** | — |
| **V3:** GPU `shexp` + `20 GB` L1 + Unsorted Dyn Neurons (`4,2,6,12`) | `762.8 GB` | `2.67` | `2.45` | `63.3%` | **PASS** | **PASS** | **`869` (PASS)** | `AST=PASS` (`Order` bug) |
| **V4.2 (`Code/Balanced`):** Weight-Sorted Dyn Neurons + `65%` Dyn Set + `38 GB` TinyLFU L2 (`4,2,6,12`) | `762.8 GB` | `2.84 – 3.06` | **`2.48 – 3.34`** | **`66.8%` (`87.6%` refactor)** | **PASS** | **PASS** | **`869` (PASS)** | `AST=PASS` (91-line module; 1-line zero-CoT slip) |
| **V4.2 (`Turbo / Long-Prefill`):** `-ub 64` + Scan-Resistant L2 (`3,1,4,8`) | `762.8 GB` | **`4.74 – 5.11`** | **`3.74 – 3.91`** | `51.7%` | **PASS** (w/ low-think) | — | **`869`** (w/ low-think) | Fast Edits |

---

## Live Hot-Reload Configuration (`/dev/shm/kimi_mxfp4.cfg`)

The engine polls `/dev/shm/kimi_mxfp4.cfg` every `50 ms` and switches specialist ceilings, neuron slab depths, post-norm MMSE scaling (`rho`), per-rank neuron tiers (`r_full,r_mid`), and per-layer cumulative router confidence cutoffs (`top_p,w_rel`) **in `<50 ms` without restarting or losing the KV cache**:

```text
# Format: K0,K1,K2,K3 M0,M1,M2,M3 rho r_full,r_mid top_p,w_rel
4,2,6,12 1536,1536,1536,1536 0.92 1,3 0.65,0.12
```

- `K0..K3`: Specialist ceiling across layer bands (`0..10`, `11..50`, `51..80`, `81..92`).
- `M0..M3`: Max neuron width (`256`-multiples up to `1536`).
- `rho`: Post-`ffn_routed_norm` MMSE shrinkage factor (`0.90–0.94`).
- `r_full,r_mid`: Number of top weight-sorted specialists receiving full `M` (`1536`) and mid `768` neurons; remaining helpers run `512` neurons.
- `top_p,w_rel`: Per-layer cumulative router confidence cutoff (`e.g., 0.65,0.12`). Cold misses past `top_p` map to zero slots (`0` I/O); warm L1 VRAM hits run for free.

---

## Repository Layout

```text
matryoshka-moe-ssd/
├── cuda/
│   ├── libmxfp4_slice.cu                  # CUDA sm_70+ MXFP4 Jacobian-norm ranker & 256-slab packer
│   └── fast_slice_layer.cpp               # Dual-GPU multi-threaded pread/pwrite atomic shard repacker
├── patches/
│   └── llama-cpp-matryoshka-mxfp4.patch   # Full V4.2 llama.cpp diff (weight-sorted Tier-3, Top-P set gate, 38 GB TinyLFU L2, ping-pong DMA)
├── scripts/
│   ├── dynamic_neuron_router.py           # Live Task + D-Spark Surprise Dynamic Set/Neuron proxy (:8043 -> :8042)
│   └── smoke_matry_mxfp4_3l.py            # 6-second 3-layer real-weight GGUFv3 verification gate
└── docs/
    └── TECHNICAL_DESIGN.md                # Exact slab geometry, TinyLFU math, and cache-aware set cutoff design
```

## License
MIT License — Built by Garrett / Cumberland AI.
