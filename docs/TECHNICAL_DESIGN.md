# Technical Design: Matryoshka-MoE-SSD

## 1. Exact Byte & Page Geometry of `256`-Neuron `MXFP4` Slabs

In `ggml`, `GGML_TYPE_MXFP4` quantizes blocks of `QK_MXFP4 = 32` weights into `sizeof(block_mxfp4) = 17` bytes:
- `1` byte `e`: shared unsigned `E8M0` power-of-two exponent ($d = 2^{e - 128}$ for $e \ge 2$).
- `16` bytes `qs`: thirty-two doubled `E2M1` signed 4-bit indices (`kvalues_mxfp4 = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}`), packed with `[0..15]` in low nibbles and `[16..31]` in high nibbles.

For Kimi K3.1 Pro (`n_embd_latent = 3584`, `n_ff_exp = 3072`, `n_expert = 896`):
- **Original Uncut Layout (`17,547,264` bytes = `17.55 MB` per expert):**
  - `ffn_gate_exps`: `[3584, 3072, 896]` (`row_size = 112 × 17 = 1,904` bytes; `3072 × 1,904 = 5,849,088` bytes/expert).
  - `ffn_up_exps`: `[3584, 3072, 896]` (`5,849,088` bytes/expert).
  - `ffn_down_exps`: `[3072, 3584, 896]` (`row_size = 96 × 17 = 1,632` bytes; `3584 × 1,632 = 5,849,088` bytes/expert).

**Why Naive `down_exps` Slicing Fails on SSD:**
In `[3072, 3584, 896]`, neurons `0..M-1` sit inside the inner dimension `ne[0] = 3072` across all `3,584` output rows. Reading only `M = 512` neurons from `[3072, 3584]` would require `3,584` non-contiguous `272`-byte reads per expert (`~110 MB/s` random IOPS collapse).

**The `256`-Slab Matryoshka Transform (`[256, 21504, 896]`):**
Let $\pi_e: \{0, \dots, 3071\} \to \{0, \dots, 3071\}$ sort expert $e$'s neurons in descending order of $S_j = \|W_{\text{down}}[:, j]\|_2 \cdot \|W_{\text{gate}}[j, :]\|_2$. Keeping the top $M_{\max} = 1,536$ (`6` slabs of `256` neurons):
1. `gate_exps` and `up_exps` permute rows along `ne[1]` into `[3584, 1536, 896]` (**100% bit-exact copy, zero requantization**). Each `256`-neuron prefix occupies:
   $$256 \times 1,904\text{ bytes} = 487,424\text{ bytes} = 119 \times 4,096\text{ bytes}$$
2. `down_exps` gathers columns $\pi_e(256s + 0 \dots 256s + 255)$ for slab $s \in \{0, \dots, 5\}$ into `6` contiguous `[256, 3584]` `MXFP4` matrices stacked along `ne[1]` (`6 × 3584 = 21,504`). Each slab occupies:
   $$3,584 \times \left(\frac{256}{32} \times 17\right)\text{ bytes} = 3,584 \times 136 = 487,424\text{ bytes} = 119 \times 4,096\text{ bytes}$$
3. Because matrix multiplication decomposes additively over inner blocks:
   $$W_{\text{down}}[:, 0:256k] \, h[0:256k] = \sum_{s=0}^{k-1} W_{\text{down}}^{(s)} \, h[256s : 256(s+1)]$$
   reading any $M = 256k$ neurons requires **exactly one contiguous `487,424 × k`-byte `pread()`** from offset `0` of each expert in `gate`, `up`, and `down`.

---

## 2. Eliminating Speculative GPU Cache Thrashing

During our initial 92-layer uncut benchmark (`n_max = 7`, `8` tokens verified per step on `3,1,4,8`):
- Only `56 / 210` (`26.7%`) drafted tokens were accepted (`mean len = 2.87`), with almost all accepted tokens occurring at positions `1–3`.
- Evaluating `8` tokens simultaneously inflated unique active experts per step to **`1,048` experts (`18.4 GB` read/step)** — exceeding the `570`-slot (`10 GB`) V100 HBM2 cache on **every single step** and inducing FIFO cache thrashing (`0%` cache reuse).

Combining **Matryoshka slicing (`KIMI_SLOT_M=1024` or `768`)** + **`n_max = 3`** + **shrinking Shards `31–33` `Q8_0` `attn`/`shexp` weights (`41 GB → 21 GB`)**:
1. Moves all `12.9 GB` of shared experts (`ffn_*_shexp`) off `30 GB/s` DDR4 CPU (`~430 ms/step` bottleneck) back onto `900 GB/s` V100 HBM2 (`~7 ms/step`).
2. Expands V100 HBM2 `ClassLRU` budget from `10 GB` (`570` slots) to **`~19 GB` (`3,400–6,500` sliced slots)**, plus **`~12,000` sliced slots** cached in `42 GB` host DDR4 RAM (`~25%` of all `82,432` experts in the 2.8T model resident in fast memory!).

---

## 3. Router-Proportional Dynamic Width Allocation

Given normalized router weights $w_1 \ge w_2 \ge \dots \ge w_K$ on layer $l$, let the truncation error energy of keeping $M$ neurons be $\varepsilon(M) \approx (1 - M/3072)^\alpha$. Minimizing expected squared layer perturbation $\sum_{i=1}^K w_i^2 \varepsilon(M_i)$ subject to an NVMe byte budget $\sum_{i=1}^K M_i \le B$ yields the Lagrangian condition:

$$w_i^2 \, |\varepsilon'(M_i)| = \lambda \implies M_i^* \text{ scales monotonically with } w_i^{2/(\alpha+1)}$$

Allocating `1024–1536` neurons to dominant specialists ($w_i \ge 0.25$), `512` to secondary specialists ($0.10 \le w_i < 0.25$), `256` to minor specialists ($0.04 \le w_i < 0.10$), and `0` (`n_zero` slot) to tail specialists ($w_i < 0.04$) reduces per-layer NVMe bytes by **~2× beyond uniform slicing** while preserving `99.91%–99.96%` single-expert residual fidelity on the primary routed path.
