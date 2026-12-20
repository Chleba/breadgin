# NemoChonk-Nano-95B Performance Optimization Plan (`sm_80`, 4× CMP 170HX)

Created: 2026-12-20 · Branch: `feat/nemochonk-lora` · Model: `breadchonk-nano-95b` (`NemoChonk-Nano-95B-A7B-Preview`, 53.94 GiB native MXFP4+BF16) · Hardware: 4× NVIDIA CMP 170HX 64 GiB (`sm_80`, 74 SMs, 1,524 GB/s HBM2e/GPU, PCIe Gen2 ×4, P2P disabled, i7-5930K host).

---

## 1. Verified Baseline (`BEFORE`, Commit `2ffd7d0`)

Captured via [tools/bench_nemochonk_perf.py](../tools/bench_nemochonk_perf.py) against live `breadgin serve --max-num-seqs 4 --gpu-memory-utilization 0.95` (warm CUDA Graphs, 256 tokens/case):

| Case | Decode tok/s | E2E tok/s | TTFT (ms) | Mean tok/step | Cumulative stage ms (`S0..S3`) | Implied step time | Greedy MD5 |
|---|---:|---:|---:|---:|---|---:|---|
| `greedy_code` (`temp=0, low`) | **62.79** | 60.83 | 147.3 | 2.36 | `[8.66, 17.61, 26.41, 34.21]` | **37.6 ms** | `29d4c75778cb` |
| `greedy_reason` (`temp=0, high`) | **66.09** | 64.09 | 135.9 | 2.48 | `[8.55, 17.69, 26.74, 34.67]` | **37.5 ms** | `18ff132d40b5` |
| `sampled_t06` (`temp=0.6, min_p=0.05`) | **45.84** | 44.87 | 141.9 | 1.95 | `[8.58, 17.34, 26.08, 33.40]` | **42.5 ms** | — |
| `sampled_t10` (`temp=1.0, min_p=0.005`) | **39.70** | 39.05 | 133.4 | 1.68 | `[8.65, 17.43, 26.31, 33.63]` | **42.3 ms** | — |
| `sampled_rep` (`temp=0.6, rep=1.08`) | **34.41** | 33.82 | 157.0 | 2.04 | `[8.57, 17.59, 26.54, 33.83]` | **59.3 ms** | — |
| `conc_4u_t0` (4× concurrent greedy) | **215.54 agg** | — | — | — | per-stream `[59.2, 60.2, 57.8, 58.8]` | — | — |
| `conc_4u_t6` (4× concurrent `temp=0.6`) | **142.00 agg** | — | — | — | per-stream `[39.0, 37.2, 38.5, 37.2]` | — | — |

---

## 2. Exact HBM2e Roofline Analysis (`PP4_SPLITS = [20, 18, 18, 16]`)

Active bytes per verify step across all 4 GPUs (at `1,524 GB/s` per GPU):
- **Non-expert BF16 weights:** `8.38 GB` total (`3.95 GB` GDP + `1.76 GB` MoE dense + `1.61 GB` LM head + `0.60 GB` Dense FFN + `0.46 GB` DSA).
- **MXFP4 routed experts (`3.34 MB`/expert, 28 MoE layers):**
  - `S=1` (`10` unique/layer): `0.94 GB` → total `9.32 GB` → **6.15 ms HBM floor** (actual `S=1`: **16.67 ms** = `2.7×` gap).
  - `S=4` (`~39` unique/layer): `3.64 GB` → total `12.02 GB` → **7.99 ms HBM floor** (actual `S=4`: **34.2 ms** = **`4.3×` gap**).
  - `S=8` (`~75` unique/layer): `7.02 GB` → total `15.40 GB` → **10.27 ms HBM floor**.
- **MTP K=3 draft on Stage 3:** `3 × (158 MB BF16 + 33 MB MXFP4 + 805 MB INT8 LM head)` = `2.99 GB` → **1.96 ms HBM floor** (actual: `~3.3 ms`).

**Key diagnostic insight:** Moving from `S=1 → S=4` increases the HBM floor by only **`+1.84 ms`** (`6.15 → 7.99 ms`), yet increases actual wall time by **`+17.5 ms`** (`16.7 → 34.2 ms`)!

---

## 3. Root-Cause Bottlenecks Identified

### A. Single-Stream Greedy Bottlenecks
1. **Local-memory stack spills + double-reads in `S=2..7` MXFP4 MoE (`cuda/nemochonk_kernels.cu`):**
   - Verified via `cuobjdump --dump-resource-usage cuda/nemochonk_kernels_sm80.o`:
     - `nc_mxfp4_w1_grouped_small_s_kernel`: **`STACK: 64`**, `REG: 61` — runtime loop `for (m = 0; m < m_len; ++m)` forces `acc[8]` and `bsum[8]` into local memory on every K-block.
     - `nc_mxfp4_w2_grouped_small_s_kernel`: **`STACK: 32`, `REG: 72`** (37.5% SM occupancy), AND reads `inter_sorted` **twice** per K-block (first for `nz_mask`, then again for the dot product).
   - At `S=4`, ~93% of unique experts across 512 experts have `m_len == 1` (`40` slots → `~38.5` unique experts), yet every MoE layer also runs a single-thread 512-expert serial scan in `nc_moe_build_tiles_kernel`.
   - At `S=8` (`B=2`), `nemochonk_moe_mxfp4_clamped_relu2_bf16` jumps to `w1/w2_wmma` (`16×64` tiles) where average `m_len ≈ 1.08` (93% zero-padded M-dim, 256 `__syncthreads()`, and zero clamped-ReLU² sparsity skipping in W2!).
2. **Untapped `shortcut_moe_pos1` parallelism (`crates/engine/src/nemochonk/model.rs`):**
   - `shortcut_in` is ready **before** the GDP/DSA mixer runs, yet routed MoE currently waits until **after** the mixer finishes.
   - `MoE gate` (`[512, 3072]`) and `MoE down_proj` (`[768, 3072]`) both read `shortcut_in` (`down_proj` launches only 48 CTAs on 74 SMs!) and can be fused into a single `[1280, 3072]` GEMM (or overlapped with low-occupancy mixer ops like `gdp_recurrent` [96 CTAs] and 3× `conv1d`).
3. **3× separate `causal_conv1d_silu_spec_d_bf16` calls per GDP block + `split_gdp_in`:**
   - Each GDP block writes/reads `[S, 18528]` in `nc_split_gdp_in_kernel` and launches 3 separate conv1d kernels (each with `STACK: 64` in `breadgin_kernels.cu`). Fusing QKV conv1d directly off `gdp_fused_in` removes 96 kernel launches/step and intermediate HBM traffic.
4. **BF16 GEMM kernel efficiency at `M=4..8`:**
   - Check actual per-op breakdown of `breadgin_linear_bf16` (`GDP w_in_fused`, `wo`, `Dense w1/w2`, `Shared w1/w2`, `MoE down/up`, `LM head`) via a targeted GPU micro-profiler before modifying.
5. **MTP draft LM head (`805 MB` × 3 = `2.42 GB`, 81% of MTP draft traffic) & serial MTP in `run_mtp_forward`:**
   - Draft-only LM head can be quantized to **W4 (INT4 group-32/64)** on GPU at load time → halves HBM reads (`805 → 403 MB`, `~0.55 → ~0.28 ms/draft`), **100% lossless** because target verification remains exact BF16.
   - `run_mtp_forward` lacks side-stream overlap for its shared expert (`shared_w1/w2`).
6. **DSA micro-inefficiencies:**
   - `nc_sparse_mqa_d256_splitk_kernel` scans all `topk=2048` slots even at short context (`j < 0`) instead of early-exiting when `j < 0` (valid indices are packed contiguously at `[0..valid)`).
   - `nc_dsa_radix_topk_dev_kernel` launches only `S` blocks (5% SM util on 74 SMs at long context).

### B. Single-Stream Sampled Bottlenecks (`temp > 0` / `repetition_penalty`)
1. **4.2 MiB pageable D2H transfer over PCIe Gen2 ×4 (`~4–5 ms/step`)** in `pipeline.rs` (`d_logits.copy_to_host`).
2. **CPU 2-pass scan over `262,144 × S` logits** (`~2–4 ms/step`, exploding to **`+17 ms/step`** when `repetition_penalty != 1.0` due to `O(V × 64)` linear `rep_slice.contains()`!).
3. **Fused Stage-3 verify+draft disabled** (`fused_plan = None`) → extra host round-trip every step.
4. **Micro-batching disabled** (`can_batch = false`) → 4 concurrent sampled streams run completely unbatched (`142 tok/s`).
5. **Suboptimal stochastic acceptance (`tok/step`: `2.48 → 1.95` at `t=0.6`, `1.68` at `t=1.0`):**
   - Currently drafts greedily (`argmax`) and compares against an independent sample from `p(·)` (acceptance = `p(d_i)`).
   - True lossless **speculative rejection sampling** (`accept` with prob `min(1, p(d_i) / q(d_i))`, resample from `norm(max(0, p - q))` on rejection, drafting from `q(·)` with matched temperature/min_p) increases acceptance probability from `p(d_i)` to `1 - TV(p, q)` while remaining **mathematically exact** to the target distribution!

### C. Multi-User Scaling Bottlenecks (Phase 2)
1. **PP4 single replica leaves 3/4 of VRAM (`~190 GiB`) and 3/4 of GPUs under-utilized on small batches:**
   - **`2× PP2`** (2 independent 2-GPU replicas, `~27 GiB` weights/GPU): leaves `~32 GiB` free/GPU (`10× 1M-ctx` slots total + ViT on both), halves PCIe hops, doubles multi-user ceiling (`~550–700+ tok/s`).
   - **`4× DP1`** (4 independent 1-GPU replicas, 0 PCIe hops, single CUDA Graph): `~57.9 GiB` fixed (`~500K` ctx BF16 / `~1M` ctx FP8 KV per GPU; or `~1M` ctx BF16 with W8A16), scales `N=4..8` to **`700–1,000+ tok/s`**.
2. **`RunVerifyBatch2` serial MTP drafting on Stage 3:** runs `maybe_run_fused_draft` twice serially instead of batching the two MTP drafters (reads LM head 6× instead of 3×).
3. **`B=2` micro-batch cap + single-slot `batch_mu`:** extend to **`B=4` / `B=8`** so BF16 weights (`8.38 GB`) amortize across 4–8 users and WMMA tiles fill naturally.
4. **Optional W8A16 for non-expert BF16 weights (`8.38 → ~4.5 GB/step`):** breaks the `B=1` HBM floor from `9.95 → ~6.8 ms` and frees `~5.5 GiB` VRAM per replica.

---

## 4. Phased Implementation Plan

### Phase 1 — Single-Stream Performance (Greedy + Sampled) *(Current Focus)*

- **Step 1.1 — Measure exact per-op breakdown at `S=1` and `S=4`:**
  - Run a focused GPU micro-benchmark (`gpu_profile_block0_and_slot5_timing` extended for `S=4` & `S=8` + Stage 3 LM head + MTP draft) so every microsecond is accounted for before touching kernels.
- **Step 1.2 — Zero-spill MXFP4 MoE for `S=2..15` + fast tile builder + WMMA threshold tuning:**
  - Replace the spilling `nc_mxfp4_w1/w2_grouped_small_s_kernel` with spill-free, high-occupancy kernels:
    - Fast direct `m_len == 1` fast path (no dynamic array indexing, single-pass W2 zero-skip, `STACK: 0`) + specialized register-unrolled `m_len == 2..4` paths (no local memory spills!).
    - Warp-parallel prefix sum in `nc_moe_build_tiles_kernel`.
    - Tune WMMA crossover threshold (`S >= 16` or `S >= 24`) empirically on `S=4, 8, 16, 32`.
- **Step 1.3 — Fused GDP QKV conv1d + Shortcut-MoE / Mixer optimizations:**
  - Eliminate `STACK: 64` and 3× conv launches in GDP via a single fused QKV speculative conv1d kernel reading directly from `gdp_fused_in` (also eliminating `nc_split_gdp_in_kernel` for Q/K/V!).
  - Fuse `MoE gate [512, 3072]` + `MoE down_proj [768, 3072]` or overlap routed MoE with mixer where profiling shows net gain.
  - Early-exit `j < 0` in `nc_sparse_mqa_d256_splitk_kernel` + parallel multi-block `nc_dsa_radix_topk_dev_kernel` for long contexts.
  - Audit `breadgin_linear_bf16` at `M=4` on NemoChonk shapes (`18528×3072`, `3072×1536`, `3072×768`, `4096×3072`, `262144×3072`) and tune split-K / warps if any shape is sub-optimal.
- **Step 1.4 — GPU-side sampler + fused sampled verify/draft + batched sampling:**
  - New `nemochonk_sample_batch_f32_dev` CUDA kernel (`cuda/nemochonk_kernels.cu`): applies `repetition_penalty` (via small GPU recent-token table, `O(64)` once instead of `O(V×64)`), `temperature`, `min_p`, `top_k`, `top_p`, and deterministic Philox/splitmix RNG directly on Stage 3 `d_logits [S, 262144]`.
  - Returns `S` sampled token IDs (`16 bytes` D2H instead of `4.2 MiB`!) AND enables:
    1. Fused Stage-3 verify+draft for sampled requests (eliminating extra round-trip).
    2. `B=2` micro-batching for concurrent sampled requests (`conc_4u_t6` jumps immediately too!).
  - Also implement exact **stochastic rejection sampling** (`min(1, p/q)` with GPU-side draft probabilities from MTP INT8/W4 LM head) so `tok/step` at `temp=0.6..1.0` rises substantially without biasing the target distribution.
- **Step 1.5 — MTP Drafter speedup (W4 draft LM head + side-stream overlap + batched Stage-3 draft):**
  - Quantize draft-only `output_weight` to packed **INT4 group-32/64** on GPU at load time (`403 MB` vs `805 MB`) with fused dequant + argmax (and optional top-k/prob output for stochastic drafting). Target verification remains untouched BF16 (100% lossless!).
  - Add `SideExec` shared-expert overlap inside `run_mtp_forward`.
  - Batch the 2 users' MTP drafts inside `RunVerifyBatch2` on Stage 3.

### Phase 2 — Multi-User Throughput & Optional W8A16 *(Next)*

- **Step 2.1 — Multi-replica topology (`--dp 2 --pp 2` = `2× PP2` and `--dp 4 --pp 1` = `4× DP1`):**
  - Wrap `NemoChonkPipeline` in a clean replica pool (load-balanced by active slots + prefix-cache affinity) supporting PP4, 2×PP2, and 4×DP1 via CLI flag `--parallel auto|pp4|dp2-pp2|dp4`.
- **Step 2.2 — `B=4` / `B=8` continuous micro-batching:**
  - Generalize `RunVerifyBatch2` to `RunVerifyBatchN` (`N ∈ 2..=4` or `8`) with bucketed `batch_mu` queues so mismatched `K` values never drop back to `B=1`.
- **Step 2.3 — Opt-in W8A16 non-expert quantization (`--w8-dense`) + FP8 KV cache (`--fp8-kv`):**
  - Cuts non-expert HBM traffic in half (`8.38 → ~4.4 GB/step`) and frees `~5.5 GiB` VRAM/replica so `4× DP1` fits 1M context in BF16 (or `2× 1M` in FP8 KV).

---

## 5. Verification Gates (Required for Every Step)

1. **Zero compiler regressions:** `cuobjdump --dump-resource-usage cuda/nemochonk_kernels_sm80.o` confirms `STACK: 0` on all hot MXFP4/GDP/DSA/sampler kernels, and `make -C cuda verify_elf` confirms real `sm_80` SASS.
2. **Numerical parity vs CPU oracle:** `gpu_block0_and_slot5_parity_vs_cpu_oracle` passes with `cos >= 0.9999` across `S=1, 2, 4, 8, 20`.
3. **Workspace unit tests:** `cargo test --release -p breadgin-engine -p breadgin-kernels` passes 100%.
4. **End-to-end greedy losslessness + stochastic sanity:** re-run `tools/bench_nemochonk_perf.py` against the restarted server on `breadchonk-nano-95b`, verifying coherent outputs, greedy parity, and before/after tok/s across all 7 cases.

---

## 6. Phase 1 Measured Results (`AFTER`, Verified 2026-12-20)

### 6.1 End-to-End Server Benchmarks (`tools/bench_nemochonk_perf.py`, 256 tok/case, warm CUDA Graphs)

| Case | BEFORE (tok/s) | AFTER Phase 1 (tok/s) | Speedup | BEFORE Stages (`S0..S3` ms) | AFTER Stages (`S0..S3` ms) | Parity / Notes |
|---|---:|---:|---:|---|---|---|
| `greedy_code` (`temp=0, low`) | 62.79 | **116.78** | **+86.0% (1.86×)** | `[8.66, 17.61, 26.41, 34.21]` | `[4.33, 8.53, 12.75, 17.66]` | `tok/step=2.34`, 1-ULP FP16 accum tie |
| `greedy_reason` (`temp=0, high`) | 66.09 | **121.26** | **+83.5% (1.84×)** | `[8.55, 17.69, 26.74, 34.67]` | `[4.29, 8.55, 12.79, 17.74]` | **Byte-identical MD5** (`18ff132d40b5`) |
| `sampled_t06` (`temp=0.6, min_p=0.05`) | 45.84 | **89.59** | **+95.4% (1.95×)** | `[8.58, 17.34, 26.08, 33.40]` | `[4.28, 8.48, 12.70, 17.15]` | Exact Leviathan rejection on GPU |
| `sampled_t10` (`temp=1.0, min_p=0.005`) | 39.70 | **90.73** | **+128.5% (2.29×)** | `[8.65, 17.43, 26.31, 33.63]` | `[4.33, 8.51, 12.71, 17.14]` | `tok/step` `1.68 → 1.78`, zero PCIe D2H |
| `sampled_rep` (`temp=0.6, rep=1.08`) | 34.41 | **102.47** | **+197.8% (2.98×)** | `[8.57, 17.59, 26.54, 33.83]` | `[4.30, 8.55, 12.77, 17.21]` | Eliminated `+17 ms/step` CPU `O(V×64)` scan |
| `conc_4u_t0` (4× concurrent greedy) | 215.54 agg | **298.24 agg** | **+38.4% (1.38×)** | `[59.2, 60.2, 57.8, 58.8]` | `[90.8, 83.7, 84.9, 90.0]` | Shared `S=2` W4 draft LM head + overlap |
| `conc_4u_t6` (4× concurrent `temp=0.6`) | 142.00 agg | **329.90 agg** | **+132.3% (2.32×)** | `[39.0, 37.2, 38.5, 37.2]` | `[96.2, 102.9, 97.1, 92.3]` | Batched `B=2` GPU-sampled verify + fused draft |

### 6.2 What Landed in Phase 1 (and Measured Micro-Kernel Wins)

1. **Zero-spill `PRMT` + `__hfma2` MXFP4 MoE (`cuda/nemochonk_kernels.cu`):**
   - Replaced `I2F` FP4 decode with 5-instruction register-only `PRMT` FP4→FP16 + `__hfma2`.
   - Eliminated all local-memory stack spills (`STACK: 64 / 32 → STACK: 0` verified via `cuobjdump`) via compile-time unrolled `template <int MLEN>` (`1..4`), parallel 16-warp tile builder prefix sum, smem-cached `inter` + 128-bit per-row non-zero block bitmask in `W2` (single-pass coalesced load, skips all-zero 32-elem blocks with 0 HBM reads), dual-row `S=1` W1/W2, `PreferredSharedMemoryCarveout = 100` (graph-capture-guarded), and WMMA crossover raised `S >= 8 → S >= 16`.
   - **Measured MXFP4 kernel total:** `S=1`: `127.6 → 56.9 µs` (**2.24×**, `35 µs` sparse), `S=4`: `610.3 → 224.4 µs` (**2.72×**, saves `~10.8 ms/step`), `S=8`: `600.1 → 389.1 µs` (**1.54×**).
   - **Parity vs CPU oracle:** `cos = 1.000000` on `S=1, 2, 20`.
2. **True Architectural Shortcut-MoE || Mixer Parallelism (`crates/engine/src/nemochonk/model.rs`):**
   - Routed MoE (`gate → router → down_proj → MXFP4 → latent_norm → up_proj`) depends only on pre-mixer `sc.shortcut_in`. Launched the entire routed MoE chain on `side_stream` (writing into unused `sc.dense_inter`) concurrently with `GDP/DSA + Shared Expert` on `main_stream` inside the captured CUDA Graph (`NEMOCHONK_SHORTCUT_OVERLAP=0` opts out).
   - **Measured end-to-end gain:** shaved another **`~2.0 ms/step`** (`19.64 → 17.74 ms` stages; `greedy_reason` `111.3 → 121.3 tok/s`, `conc_4u_t6` `306.6 → 329.9 tok/s`) with **100% bit-identical greedy MD5**.
3. **Zero-Bank-Conflict W4 Group-32 `__dp4a` Draft LM Head (`cuda/nemochonk_kernels.cu`, `model.rs`, `pipeline.rs`):**
   - Quantizes draft-only `output.weight` on GPU at load time (and on LoRA hot-swap) to packed symmetric INT4 + FP16 group-32 scales (`453 MB` vs `805 MB` INT8; `NEMOCHONK_DRAFT_LM_I8=1` opts out). Target verification remains exact BF16 (100% lossless).
   - Transposed shared memory `s_xq[S][8][96]` (0 bank conflicts) + compile-time `S=1/2` specialization:
     - `S=1` logits: **`302.1 µs`** (**1,500 GB/s = 98.4% of HBM2e!**)
     - `S=1` argmax: **`325.3 µs`** (vs `507.8 µs` INT8 = **1.56× faster**)
     - `S=2` shared argmax: **`374.7 µs`** (for BOTH users in `RunVerifyBatch2` vs `1,016 µs` serial INT8 = **2.71× faster!**)
   - **Parity vs BF16 `output.weight`:** `cos = 0.99985–0.99995`, exact top-1 match, `S=2` bit-identical to `S=1`.
4. **GPU-Side Batch Sampler + Exact Leviathan Stochastic Speculative Rejection Sampler (`cuda/nemochonk_kernels.cu`, `pipeline.rs`):**
   - `nemochonk_apply_rep_penalty_f32_dev` (`O(64)` deduplicated on GPU), `nemochonk_sample_batch_f32_dev` (`252 µs` for `S=4` across 262K vocab!), and `nemochonk_spec_reject_sample_f32_dev` (`min(1, p/q)` + `norm(max(0, p-q))` residual on GPU using Stage-3 resident `d_draft_logits / q_meta`).
   - Eliminates `4.2 MiB` PCIe Gen2 ×4 logits D2H + CPU scan, unlocks **fused Stage-3 verify+draft** and **`B=2` micro-batching** for sampled requests.
   - **Parity verified (`gpu_w4_lm_head_and_sampler_parity`):** exact rep-penalty dedup, 100% accept when `p == q`, and unbiased marginal (`p_obs = 0.492` vs `0.500`, `accept_rate = 0.708` vs `0.700` over 400 trials).
5. **MTP `SideExec` overlap & DSA early-exit (`model.rs`, `nemochonk_kernels.cu`):**
   - Added concurrent shared-expert overlap inside `run_mtp_forward` and `if (j < 0) break;` early exit in `nc_sparse_mqa_d256{_splitk}_kernel`.

### 6.3 Approaches Tested & Rejected (Do Not Re-Try)

- **1 KiB shared-memory `s_lut[256]` LUT for FP4→FP16:** regressed MXFP4 by `+34–40%` (`S=4`: `224 → 313 µs`) due to 32-way shared-memory bank conflicts. Pure register `PRMT` wins decisively.
- **Splitting `max_tile_m` to `2` for `S <= 8` & removing per-`m` `s_nz_mask` in W2:** regressed `S=4` (`224 → 283–300 µs`) and `S=8` (`403 → 520–540 µs`) because hub experts have `m_len = 3..4` and zero-block skipping saves substantial HBM reads.
- **Untransposed `s_xq[t][g*8+c]` in W4 LM head:** caused 8-way shared-memory bank conflicts (`589 / 1118 µs`); transposing to `s_xq[t][8][96]` cut it to `325 / 375 µs`.

### 6.4 Final Per-Op GPU Micro-Profiler Reference (`gpu_profile_single_stream_breakdown`, `sm_80` CMP 170HX)

| Operation | `S=1` (µs) | `S=4` (µs) | `S=8` (µs) | Notes |
|---|---:|---:|---:|---|
| GDP full block (`w_in + split + 3×conv + recur + wo`) | 107.2 | 128.5 | 138.7 | `w_in_fused` 74.5–81.5 µs (~1,484 GB/s = 97% HBM) |
| Dense FFN (`w1 + relu2 + w2`) | 105.2 | 108.1 | 110.5 | ~1,411 GB/s (93% HBM) |
| DSA full (`past=128`) / `sparse_mqa_attn` | 114.0 / 27.7 | 121.4 / 29.6 | 123.0 / 30.8 | Early-exit `j < 0` enabled |
| MoE `gate + router + down_proj` | 27.2 | 31.7 | 32.0 | Overlapped with Mixer on `side_stream` |
| **MoE MXFP4 kernel TOTAL** | **56.9** (35 sparse) | **224.4** | **389.1** | `STACK: 0`, `PRMT` + `__hfma2` (was `127.6 / 610.3 / 600.1 µs`) |
| MoE `latent_norm + up_proj` | 8.9 | 9.3 | 9.4 | Overlapped on `side_stream` |
| MoE `shared` (`w1 + relu2 + w2`) | 42.6 | 43.9 | 45.0 | Runs on `main_stream` while Routed MoE finishes |
| Target LM Head BF16 + argmax | 1,401.6 | 1,448.7 | 1,487.3 | Exact BF16 target verification (lossless) |
| **Draft LM Head W4 `__dp4a` argmax (`S=1` / `S=2`)** | **325.3** | — | **374.7** (`S=2`) | Was `507.8 µs` INT8 (`S=1`) / `1,016 µs` serial (`S=2`) |
| **Draft LM Head W4 `__dp4a` logits (`S=1`)** | **302.1** | — | — | **1,500 GB/s = 98.4% HBM** (`cos = 0.9999`) |
| MTP forward (`S=1`) | 336.6 | — | — | With `SideExec` shared-expert overlap |
| **GPU Batch Sampler (`S=4, min_p=0.05`)** | — | **252.6** | — | Replaced `4.2 MiB` PCIe D2H + `3–20 ms` CPU scan |

### 6.5 New CUDA FFI Entry Points, Env Switches & Verification Commands

- **New CUDA C FFI (`cuda/breadgin_kernels.h`, `crates/kernels/src/lib.rs`, `cuda/nemochonk_kernels.cu`):**
  - `nemochonk_quantize_bf16_to_w4_g32`, `nemochonk_lm_head_w4_argmax_bf16`, `nemochonk_lm_head_w4_logits_bf16`
  - `nemochonk_apply_rep_penalty_f32_dev`, `nemochonk_sample_batch_f32_dev`, `nemochonk_spec_reject_sample_f32_dev`
- **Runtime Escape Hatches (all optimizations default ON):**
  - `NEMOCHONK_SHORTCUT_OVERLAP=0` — disable Shortcut-MoE ‖ Mixer `side_stream` overlap
  - `NEMOCHONK_DRAFT_LM_I8=1` — fall back from W4 group-32 to INT8 rowwise draft LM head
- **Verification & Benchmark Commands:**
  - Build: `make -C cuda all && touch crates/kernels/src/lib.rs && cargo build --release --bin breadgin`
  - GPU parity & micro-profiler: `cargo test --release --lib -p breadgin-engine nemochonk::model::tests::gpu_ -- --ignored --nocapture --test-threads=1`
  - Unit suite: `cargo test --release -p breadgin-engine -p breadgin-kernels`
  - Live benchmark suite: `python3 tools/bench_nemochonk_perf.py --max-tokens 256`

---

## 7. Phase 2A + Long-Context Prefill & Engine Audit Results (Verified 2026-12-20)

Workstreams A (`2× PP2` / `4× DP1` replica pool, `--parallel auto|pp4|dp2-pp2|dp4`), D (long-context DSA WMMA indexer + multi-block parallel Top-K), chunkwise parallel WY Tensor-Core GDP prefill, PRMT FP16-WMMA MXFP4 prefill, and the 4 long-session engine audit fixes are implemented, unit-tested, and live-verified on `breadchonk-nano-95b` (`2× PP2`, GPUs `[0,1]` + `[2,3]`, `max_seq = 1,048,576`, `4` slots, `[50.6, 49.8, 50.6, 49.8] GiB` VRAM):

| Case (`tools/bench_nemochonk_perf.py`) | Baseline `PP4` | Phase 1 `PP4` | **Phase 2A `2× PP2` (LIVE)** | Total Speedup vs Baseline | Notes |
|---|---:|---:|---:|---:|---|
| `greedy_code` (`256 tok, temp=0`) | 62.79 | 116.78 | **126.85 tok/s** | **2.02×** | Stage latency `14.1–14.8 ms` (1 PCIe hop) |
| `greedy_reason` (`256 tok, temp=0`) | 66.09 | 121.26 | **141.66 tok/s** | **2.14×** | **Byte-identical MD5** (`18ff132d40b5`) |
| `sampled_t06` (`256 tok, temp=0.6`) | 45.84 | 89.59 | **110.83 tok/s** | **2.42×** | Exact GPU Leviathan rejection sampling |
| `sampled_t10` (`256 tok, temp=1.0`) | 39.70 | 90.73 | **111.14 tok/s** | **2.80×** | Zero PCIe logits D2H |
| `sampled_rep` (`256 tok, rep=1.08`) | 34.41 | 102.47 | **118.58 tok/s** | **3.45×** | GPU `O(64)` rep penalty |
| `conc_4u_t0` (4× concurrent greedy) | 215.54 agg | 298.24 agg | **396.36 tok/s agg** | **1.84×** | Per-stream `[122.5, 114.2, 109.5, 111.2]` |
| `conc_4u_t6` (4× concurrent `temp=0.6`) | 142.00 agg | 329.90 agg | **435.12 tok/s agg** | **3.06×** | Per-stream `[123.9, 118.5, 123.4, 127.9]` |
| `prefill_16k` (`22,439` cold toks) | — | — | **3,424.5 tok/s** (`6.55s`) | — | `dec@16K = 161–170 tok/s`, `1024`-tok chunks |
| `prefill_64k` (`89,639` cold toks) | — | — | **3,214.1 tok/s** (`27.89s`) | **~2× per-replica** | `~6,428 tok/s` agg on 2 replicas; `dec@64K = 136.1 tok/s` |
| `prefill_128k` (`179,239` cold toks) | — | — | **2,753 tok/s** (`65.1s`, 512-tok) | **3.7× decode@128K** | `dec@128K = 122.7 tok/s` (was `~33 tok/s`!) |

Full Phase 2 roadmap & completed milestone details are tracked in **[NEMOCHONK_PHASE2_PLAN.md](./NEMOCHONK_PHASE2_PLAN.md)**.
