# Technical Design: Matryoshka-MoE-SSD (V4.2 Engine)

## 1. Exact Byte & Page Geometry of `256`-Neuron `MXFP4` Slabs

In `ggml`, `GGML_TYPE_MXFP4` quantizes blocks of `QK_MXFP4 = 32` weights into `sizeof(block_mxfp4) = 17` bytes:
- `1` byte `e`: shared unsigned `E8M0` power-of-two exponent ($d = 2^{e - 128}$ for $e \ge 2$).
- `16` bytes `qs`: thirty-two doubled `E2M1` signed 4-bit indices (`kvalues_mxfp4 = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}`), packed with `[0..15]` in low nibbles and `[16..31]` in high nibbles.

For Kimi K3.1 Pro (`n_embd_latent = 3584`, `n_ff_exp = 3072`, `n_expert = 896`):
- **Original Uncut Layout (`17,547,264` bytes = `17.55 MB` per expert, `1,508.9 GB` total across 92 MoE layers):**
  - `ffn_gate_exps`: `[3584, 3072, 896]` (`row_size = 112 × 17 = 1,904` bytes; `3072 × 1,904 = 5,849,088` bytes/expert).
  - `ffn_up_exps`: `[3584, 3072, 896]` (`5,849,088` bytes/expert).
  - `ffn_down_exps`: `[3072, 3584, 896]` (`row_size = 96 × 17 = 1,632` bytes; `3584 × 1,632 = 5,849,088` bytes/expert).

**Why Naive `down_exps` Slicing Fails on SSD:**
In `[3072, 3584, 896]`, neurons `0..M-1` sit inside the inner dimension `ne[0] = 3072` across all `3,584` output rows. Reading only `M = 512` neurons from `[3072, 3584]` would require `3,584` non-contiguous `272`-byte reads per expert (`~110 MB/s` random IOPS collapse).

**The `256`-Slab Matryoshka Transform (`[256, 21504, 896]`):**
Let $\pi_e: \{0, \dots, 3071\} \to \{0, \dots, 3071\}$ sort expert $e$'s neurons in descending order of $S_j = \|W_{\text{down}}[:, j]\|_2 \cdot \|W_{\text{gate}}[j, :]\|_2$. Keeping the top $M_{\max} = 1,536$ (`6` slabs of `256` neurons, shrinking model disk footprint from `1,508.9 GB` to **`785.1 GB`**):
1. `gate_exps` and `up_exps` permute rows along `ne[1]` into `[3584, 1536, 896]` (**100% bit-exact copy, zero requantization**). Each `256`-neuron prefix occupies:
   $$256 \times 1,904\text{ bytes} = 487,424\text{ bytes} = 119 \times 4,096\text{ bytes}$$
2. `down_exps` gathers columns $\pi_e(256s + 0 \dots 256s + 255)$ for slab $s \in \{0, \dots, 5\}$ into `6` contiguous `[256, 3584]` `MXFP4` matrices stacked along `ne[1]` (`6 × 3584 = 21,504`). Each slab occupies:
   $$3,584 \times \left(\frac{256}{32} \times 17\right)\text{ bytes} = 3,584 \times 136 = 487,424\text{ bytes} = 119 \times 4,096\text{ bytes}$$
3. Because matrix multiplication decomposes additively over inner blocks:
   $$W_{\text{down}}[:, 0:256k] \, h[0:256k] = \sum_{s=0}^{k-1} W_{\text{down}}^{(s)} \, h[256s : 256(s+1)]$$
   every `256`-neuron slab across **`gate`, `up`, and `down` has identical `487,424`-byte (`476 KiB`) 4-KB page-aligned geometry**, enabling O(1) uniform slab caching and incremental slot upgrades (`512 → 768 → 1536` reads only the missing delta slabs).

---

## 2. True Unbiased Router-Weight Sorting (`topk_moe` Bias Fix)

Kimi K3.1 Pro selects experts via DeepSeek-style load-balancing biases (`selection_probs = probs + exp_probs_b`), and `ggml-cuda`'s fused `topk_moe` kernel returns `selected_experts` without sorting them by unbiased `probs`. Naively assigning full `1,536` neuron width to index `r = 0` of `selected_experts` frequently truncates the **true #1 highest-weight specialist** down to `512` neurons while assigning `1,536` neurons to a low-weight biased helper.

In V4, `build_moe_cache_slots` binds the contiguous `[1, n_expert_used, n_tokens]` unbiased `weights` tensor directly to the `slots` lookup node. Inside `llama_moe_cache::copy`, both `sel` and `weights` (`<= 256` bytes) are fetched asynchronously prior to the single backend stream synchronization (**zero extra GPU syncs**), and each token's `n_used` specialists are sorted strictly descending by true router weight $w_{(0)} \ge w_{(1)} \ge \dots \ge w_{(K-1)}$.

---

## 3. Cache-Aware Dynamic Expert-Set Cutoff ("Free-Hit + Confidence-Gated Miss")

Instead of fixing active specialist count $K$ uniformly across easy and hard layers, V4 allocates `n_zero = 32..64` permanently zeroed GPU bank slots (`g.n_slots .. g.n_slots + n_zero - 1`, decoupled from CPU fallback graph creation) and evaluates cumulative router confidence per token and layer:
- Keep rank `0` unconditionally, and continue keeping specialists while cumulative normalized router share $\sum_{r < j} \tilde{w}_{(r)} < P_{\text{cut}}$ (e.g., `0.65`) and $w_{(j)} \ge w_{\text{rel}} \, w_{(0)}$.
- **Cache-Aware Resolution:** If a tail specialist below the cutoff is **already resident in V100 L1 HBM2 (`slot < g.n_slots`)**, V4 **retains it active for free** (`0` bytes I/O, `0` cache evictions). Only tail specialists that would incur a cold cache miss on all tokens in the micro-batch are routed to zeroed GPU slots (`0` NVMe/RAM reads, `0` VRAM evictions).

---

## 4. Two-Tier `58 GiB` Specialist Hierarchy (`20 GiB` HBM2 L1 + `38 GiB` TinyLFU DDR4 Slab L2)

1. **Dense `Q8_0 → Q4_K` Offload Recovery (`+22.3 GiB` VRAM Freed):**
   Repacking only the 8 large `Q8_0` dense/shared-expert projection families in Shards `31–33` to `Q4_K` (preserving `F32` routers, norms, MLA LoRA `q_a/b`, `kv_a/b`, `indexer`, and `routed_down/up`) moves 100% of `ffn_*_shexp` onto `900 GB/s` V100 HBM2 and doubles V100 L1 `ClassLRU` budget from `10 GiB` to **`20 GiB` (`2,324` variable-depth GPU slots)**.
2. **Scan-Resistant TinyLFU Host-RAM L2 Slab Cache (`38 GiB` = `81,747` × `476 KiB` Slabs):**
   - Plain FIFO/Clock host caching suffers catastrophic **0.0% cyclic Belady thrashing** during `-ub 64` prompt prefill (`~290,000` slabs/sweep `> 81,747` capacity).
   - V4.1 maintains a `196 KB` global TinyLFU frequency table across all `92 × 896 = 82,432` experts, prioritizes core `0..512`-neuron slabs (`s < 2`, holding **`13,624` complete helper experts** in DDR4), disables L2 eviction during large prefill scans (`n_tok > 16`, sustaining **`4.74 – 5.11 tok/s`** long-prompt reading), sets `POSIX_FADV_RANDOM` on raw GGUF descriptors (eliminating `18–20%` Linux readahead waste), and calls `POSIX_FADV_DONTNEED` post-`pread` so zero RAM is wasted on duplicate kernel page-cache copies.
3. **Per-GPU Double-Buffered Pinned DMA (`2 × 32 MiB` per GPU) + Ascending LBA Sort:**
   Sorting `work_slots` by expert index linearizes NVMe reads while `24 MiB` ping-pong pinned buffers overlap PCIe Gen3×8 H2D DMA with 6-thread NVMe/DDR4 staging without cross-GPU synchronization stalls.
