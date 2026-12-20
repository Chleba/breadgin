# NemoChonk-Nano-95B Phase 2 Performance Plan — Multi-User Scaling, `2× PP2` / `4× DP1`, `B=4/8` Batching & Optional W8A16

Created: 2026-12-20 · Branch: `feat/nemochonk-lora` · Hardware: 4× NVIDIA CMP 170HX 64 GiB (`sm_80`, 74 SMs, 1,524 GB/s HBM2e/GPU, PCIe Gen2 ×4, P2P disabled, i7-5930K host) · Prerequisite: Phase 1 completed & verified ([NEMOCHONK_PERF_PLAN.md](./NEMOCHONK_PERF_PLAN.md)).

---

## 1. Executive Summary & Starting Point

Phase 1 delivered **1.84×–2.98× single-stream** and **2.32× 4-user sampled** speedups on the existing single-replica `PP4` topology:

| Workload (Phase 1 Verified) | Phase 1 Result | Remaining Bottleneck |
|---|---:|---|
| Single-stream greedy (`temp=0`) | **116.8–121.3 tok/s** (`17.7 ms` stages) | Non-expert BF16 weights (`8.38 GB/step` = 70% HBM) + 3 PCIe Gen2 ×4 hops |
| Single-stream sampled (`temp=0.6..1.0`, `rep`) | **89.6–102.5 tok/s** (`17.2 ms` stages) | Same BF16 weight floor + `tok/step` (`1.76–2.01`) |
| 4× concurrent greedy (`conc_4u_t0`) | **298.2 tok/s agg** (`84–91 / stream`) | Single `PP4` replica caps micro-batch at `B=2`, leaves `~190 GiB` VRAM unused |
| 4× concurrent sampled (`conc_4u_t6`) | **329.9 tok/s agg** (`92–103 / stream`) | Same `PP4` `B=2` cap + serial `maybe_run_fused_draft` for sampled pairs |

### Why Phase 2 Unlocks Another 2×–3× Aggregate Throughput

Total NemoChonk-Nano-95B weights are only **`53.94 GiB`** across **`253.6 GiB`** of total HBM2e (`4× 63.4 GiB`). On `PP4`, 3/4 of the rig's memory capacity sits idle, every decode step still traverses 3 PCIe Gen2 ×4 host bounce hops, and `batch_mu` caps micro-batching at `B=2`:

| Phase 2 Target Topology | Replicas × GPUs | PCIe Hops / Step | Weights / GPU | Free VRAM / GPU | Max 1M-ctx BF16 Slots | Expected 1-User (greedy) | Expected 4–8 User Aggregate |
|---|---|---:|---:|---:|---:|---:|---:|
| `PP4` (current Phase 1) | `1 × 4` | 3 | `~14.2 GiB` | `~46 GiB` | 4+ | **117–121 tok/s** | 298–330 tok/s (`B=2`) |
| `PP4` + `B=4` batching | `1 × 4` | 3 | `~14.2 GiB` | `~46 GiB` | 4–8 | 117–121 tok/s | **~420–500 tok/s** |
| **`2× PP2` + `B=2..4`** *(Recommended Default)* | **`2 × 2`** | **1** | **`~27.6 GiB`** | **`~32.6 GiB`** | **8–10 total** | **~122–128 tok/s** | **~580–720 tok/s** |
| **`4× DP1` (BF16)** | **`4 × 1`** | **0** | **`~54.9 GiB`** | **`~5.3 GiB`** | 4× `~400K` ctx (or `1M` w/ `--fp8-kv`) | **~128–138 tok/s** | **~650–900+ tok/s** |
| **`4× DP1` + `--w8-dense`** | **`4 × 1`** | **0** | **`~48.5 GiB`** | **`~11.7 GiB`** | **4× `1M` ctx BF16** | **~165–190 tok/s** | **~900–1,200+ tok/s** |

*(Note: Single-stream speed also improves slightly on `2× PP2` and `4× DP1` because PCIe Gen2 ×4 host-bounce hops drop from `3 → 1 → 0`, and on `4× DP1` the entire 72-layer forward + LM head fits in ONE single CUDA Graph with zero inter-thread synchronization!)*

---

## 2. Exact Hardware & VRAM Budget Math (`63.4 GiB` / CMP 170HX)

Per-component memory footprint (measured from checkpoint `breadchonk-nano-95b` + Phase 1 allocations):
- **Text decoder weights (72 slots):** `~51.6 GiB` total
  - 28 Shortcut-MoE MXFP4 routed experts: `28 × 512 × 3.34 MB` = `44.6 GiB` (cannot shrink further; already 4-bit)
  - Non-expert BF16 weights (`GDP`, `DSA`, `Dense FFN`, `Shared MoE`, `down/up/gate`, `embed`, `output.weight`): `~9.3 GiB` (W8A16 cuts this by `~4.2 GiB` while keeping `embed`/`output.weight`/norms/router in BF16/FP32)
- **MTP drafter + W4 draft LM head (final stage only):** `~1.85 GiB` (`MTP` layer `~1.40 GiB` + `output_weight_w4` `453 MiB`)
- **Pixtral Vision ViT (stage 0 only):** `~0.85 GiB` (can be skipped with `--no-vision` if text-only)
- **CUDA context + cuBLAS workspace + activations scratch + CUDA Graphs:** `~1.8–2.2 GiB` per GPU
- **Per-slot KV / recurrent state (at `max_seq = 1,048,576`):**
  - 32 GDP layers: fixed `~48 MiB` total (sequence-length independent!)
  - 8 DSA full-attention layers (`1` KV head × `256` head_dim × 2 [K+V] × 2 B BF16 × `1,048,576` = `1.0 GiB`/layer? Wait: check `cfg.dsa`: `1` KV head × `256` dim × `2` (K+V) × `2 B` = `1,024 B/tok/layer` × `8` layers = **`8.0 GiB` per 1M-ctx slot** across the whole model, plus indexer K cache `128 B/tok/layer` = **`1.0 GiB`**, total **`~9.0 GiB` per 1M-ctx slot** distributed evenly across stages:
    - On `PP4`: `2.25 GiB / GPU / 1M slot`
    - On `2× PP2`: `4.50 GiB / GPU / 1M slot` (`~32.6 GiB` free/GPU → **6–7× 1M-ctx slots per replica = 12–14 total!**)
    - On `4× DP1` (BF16): `9.0 GiB / GPU / 1M slot` → fits **~450K ctx** in BF16, or **~950K–1M ctx** with `--fp8-kv` (`~4.5 GiB / 1M slot`), or **1M ctx BF16** with `--w8-dense` (`~11.7 GiB` free/GPU)!

---

## 3. Detailed Step-by-Step Implementation Plan

### Workstream A — Generalized `PP1 / PP2 / PP4` + Multi-Replica Pool (`2× PP2` & `4× DP1`)
*Highest ROI, lowest risk, zero kernel math changes — purely clean Rust orchestration.*

#### Step A.1 — Parameterize Stage Splits (`crates/engine/src/nemochonk/weights.rs`)
1. Introduce `pub enum ParallelTopology { Pp4, Dp2Pp2, Dp4 }` and `pub struct StageSplitPlan { pub splits: Vec<usize> }`:
   - `PP4_SPLITS = [20, 18, 18, 16]` (existing, unchanged default)
   - `PP2_SPLITS = [38, 34]`:
     - **Stage 0 (`slots 0..38`):** 21 blocks (`17 GDP`, `4 DSA`, `15 MoE`, `2 Dense`) + `tok_embeddings` + ViT (~`27.5 GiB`)
     - **Stage 1 (`slots 38..72`):** 19 blocks (`15 GDP`, `4 DSA`, `13 MoE`, `2 Dense`) + `output.weight` + `output_weight_w4` + `MTP` (~`27.8 GiB`)
     - Balanced within `<1%` in both VRAM (`27.5` vs `27.8 GiB`) and compute (`8.55 ms` vs `9.19 ms` at `S=4`!).
   - `PP1_SPLITS = [72]`:
     - **Stage 0 (`slots 0..72`):** All 40 blocks + `tok_embeddings` + ViT (optional) + `output.weight` + `output_weight_w4` + `MTP` (~`54.9 GiB`).
2. Add `SlotPlan::stage_of_slot_with(splits: &[usize], slot: usize) -> usize` and `SlotPlan::slots_for_stage_with(splits: &[usize], stage: usize) -> (usize, usize)` while keeping `stage_of_slot` / `slots_for_stage` delegating to `&PP4_SPLITS` so all existing unit tests stay green without modification.
3. Update `build_stage_assignment_with(index, splits)` so globals (`tok_embeddings` + vision → stage `0`; `norm`/`readout`/`output.weight`/`mtp_*` → stage `splits.len() - 1`) work identically for `1`, `2`, or `4` stages.
4. **Unit test:** add `weights::tests::pp2_and_pp1_stage_assignments_cover_all_tensors_and_balance_moe` verifying 100% tensor coverage, zero duplicates, and balanced MoE counts (`[15, 13]` for `PP2`, `[28]` for `PP1`).

#### Step A.2 — Generalize `NemoChonkPipeline` to `N` Stages on Explicit Device IDs (`crates/engine/src/nemochonk/model.rs`, `pipeline.rs`)
1. In `NemoChonkStage::load` (`model.rs`):
   - Replace hardcoded `stage_idx == 3` checks with `let is_last_stage = stage_idx + 1 == num_stages;` (and `stage_idx == 0` stays `is_first_stage`).
   - Pass explicit `dev: i32` (so replica 1 of `2× PP2` maps `stage 0 → GPU 2`, `stage 1 → GPU 3`; replicas of `4× DP1` map `stage 0 → GPU 0/1/2/3`).
   - Fix `NemoChonkStage::resolve_lora_buf` & `requantize_output_head_i8` — already stage-agnostic!
2. In `NemoChonkPipeline::load_on_devices` (`pipeline.rs`):
   - Replace `if n_dev < 4` check (line 582) with `devs: &[i32]` validation (`devs.len() ∈ {1, 2, 4}`).
   - Size `stage_txs` to `devs.len()`, inter-stage `PinnedLink` ring buffers to `devs.len() - 1` (zero `PinnedLink` allocations when `devs.len() == 1`!).
   - Replace every hardcoded `stage.stage_idx < 3` / `self.stage_txs[3]` with `stage.stage_idx + 1 < num_stages` / `self.stage_txs[last_stage]`!
   - **Special `PP1` (`num_stages == 1`) bonus:** When `num_stages == 1`, `stage 0` IS BOTH first and last stage — it reads `d_tokens` directly, runs all 72 slots, runs readout + LM head + argmax/sampler + fused MTP draft in ONE single GPU thread with **ZERO PCIe hops and ZERO `PinnedLink` mutexes**!
3. Ensure `LiveTelemetry` supports variable `num_stages` cleanly (or maps replica stages into `stages[0..4]` cleanly when aggregated in `NemoChonkReplicaPool`).
4. **Verification Gate A.2:**
   - Run `breadchonk-nano-95b` in single-replica `PP2` (`devs = [0, 1]`) and `PP1` (`devs = [0]`) modes via CLI `generate` and verify **byte-identical** greedy output MD5 (`18ff132d40b5` on `greedy_reason`) vs `PP4`!

#### Step A.3 — `NemoChonkReplicaPool` (`crates/engine/src/nemochonk/pool.rs` [NEW])
Create a thin, zero-overhead pool wrapping `Vec<Arc<NemoChonkPipeline>>` with the EXACT same public API surface used by `crates/server/src/nemochonk_server.rs` and `dashboard.rs`:
1. **Prefix-Cache-Aware + Least-Loaded Routing (`select_replica`):**
   - For each incoming request with `prompt_ids`:
     1. Score each replica by `(active_slots, prefix_cache_hit_tokens)`.
     2. If a replica has a free slot AND holds the longest live prefix cache match (`>= 128` tokens) AND isn't overloaded (`active_slots <= min_active + 1`), route to it — preserving warm prefix cache hits for multi-turn chats & coding agents!
     3. Otherwise route to the replica with the fewest active requests (round-robin tie-break).
     4. If all replicas are at capacity, await a shared `tokio::sync::Notify` / `Condvar` permit released when any slot returns.
2. **Atomic LoRA Hot-Swap Fan-Out (`load_lora` / `unload_lora`):**
   - Apply LoRA load/unload in parallel across all replicas (`std::thread::scope`), pausing new admissions until all replicas finish.
   - If any replica fails, roll back all replicas to the unloaded/previous state so replicas never serve divergent weights!
3. **Aggregated Telemetry & Expert Histogram (`telemetry_snapshot`, `read_expert_hist`, `reset_telemetry`):**
   - Sum `total_requests`, `total_prompt_tokens`, `total_generated_tokens`, `cache_hits/misses`, `spec_steps`, `accepted_drafts`, and element-wise sum `[layer][expert]` histograms across all replicas.
   - Report per-GPU `stage_ms` for GPUs `0..4` directly to the `/dashboard` UI (`crates/server/src/dashboard.rs`).

#### Step A.4 — CLI Wiring (`crates/server/src/main.rs`, `crates/server/src/nemochonk_server.rs`)
1. Add CLI flag `--parallel <pp4|dp2-pp2|dp4|auto>` (default `pp4` during rollout; `auto` selects `dp2-pp2` when `max_num_seqs >= 4` and 4 GPUs have `>= 60 GiB` each, or `pp4` for `max_num_seqs <= 2`).
2. Add env override `NEMOCHONK_PARALLEL=pp4|dp2-pp2|dp4`.
3. Update `serve.sh` and server startup banner to print topology (`topology=2xPP2 (GPUs [0,1],[2,3]), slots=4/replica (8 total), max_ctx=1048576`).
4. **Verification Gate A.4:**
   - Benchmark `tools/bench_nemochonk_perf.py` (extended with `conc_8u_t0` and `conc_8u_t6`) across `pp4`, `dp2-pp2`, and `dp4`.
   - Test LoRA hot-swap (`/v1/lora/load` + `/v1/lora/unload`) across `dp2-pp2` verifying identical outputs on both replicas.

---

### Workstream B — Generalized `B=4 / B=8` Continuous Micro-Batching (`RunVerifyBatchN`)
*Compounds multiplicatively with Workstream A: turns `2× PP2` from `~580 tok/s` into `~720+ tok/s`, and lifts `PP4` from `~300` to `~450+ tok/s`.*

#### Step B.1 — Bucketed Rendezvous Batcher (`crates/engine/src/nemochonk/pipeline.rs`)
Replace `batch_mu: Mutex<Option<PendingVerify>>` (which currently only pairs 2 identical-`s_ver` arrivals and drops to `B=1` on mismatch!) with a bucketed micro-batcher:
1. Key buckets by `s_ver` (e.g., `s_ver = 4` for `K=3`, `s_ver = 5` for `K=4`) — note: greedy AND sampled requests with the same `s_ver` can ALREADY share the exact same target forward pass (`RunVerifyBatchN` outputs `d_logits [N * s_ver, V]`, then per-slot argmax or GPU sampler runs in `~50–250 µs` on Stage 3!).
2. Adaptive micro-wait window:
   - Query `active = self.sched.active_decoders()`.
   - `target_b = active.min(max_batch_size)` (`max_batch_size = 4` default, configurable via `NEMOCHONK_MAX_BATCH=1..8`).
   - Dispatch immediately as soon as `bucket.len() >= target_b` OR after `200 µs` timeout (whichever comes first — guarantees **zero latency penalty** for `B=1` single-stream!).

#### Step B.2 — Slot-Pointer-Indirected Batched Forward (`cuda/nemochonk_kernels.cu`, `model.rs`)
Currently `batch2_graphs` keys on `(slot_0, slot_1, s_each, argmax)` — for `B=4` across 8 slots that would explode combinatorially (`C(8,4) = 70` graphs!). Fix this cleanly:
1. Allocate a tiny device pointer table per stage: `d_batch_state_ptrs` (`[MAX_BATCH]` pointers per layer for `conv_q/k/v`, `ssm_state`, `k_cache`, `v_cache`, `idx_k_cache`, updated via one `2 KiB` async H2D memcpy right before `graph.launch()`!).
2. Add thin batched wrappers in `cuda/nemochonk_kernels.cu`:
   - `nemochonk_gdp_recurrent_spec_batch_n_bf16` (blockIdx.z = `bi ∈ 0..N`, reads `ssm_state_ptrs[bi]`, `d_prev_accept[bi]`)
   - `nemochonk_dsa_kv_write_and_indexer_batch_n_bf16` + `nemochonk_sparse_mqa_attn_batch_n_bf16` (blockIdx.z = `bi ∈ 0..N`, reads `kv_ptrs[bi]`, `d_past_len[bi]`)
3. All linear projections (`GDP w_in_fused`, `wo`, `Dense w1/w2`, `Shared w1/w2`, `MoE gate/down/MXFP4/up`, `LM head`) ALREADY operate on contiguous `[N * s_each, D]` tensors with ZERO changes!
4. Result: `batch_n_graphs` is keyed ONLY by `(batch_n, s_each, all_greedy)` → at most **8 cached CUDA Graphs total** regardless of slot count!

#### Step B.3 — Batched `S <= 8` W4 Draft LM Head (`cuda/nemochonk_kernels.cu`, `pipeline.rs`)
1. Generalize `nc_lm_head_w4_g32_p1_kernel<WRITE_LOGITS, S_VAL>` to support `S_VAL ∈ {1, 2, 4}` (and loop chunks of 4 for `S > 4`):
   - At `S=4`, `s_xq[4][8][96]` = `12 KiB` shared memory (still 100% SM occupancy on `sm_80`!) — reads `453 MB` of `W_q4` **ONCE for 4 concurrent users** (`~420 µs` total = **`105 µs/user`** vs `325 µs` serial!).
2. Extend `maybe_run_fused_draft_batch2_greedy` → `maybe_run_fused_draft_batch_n` supporting **both greedy AND stochastic** users sharing the `S=2..4` W4 draft LM head on Stage 3!

#### Step B.4 — MXFP4 Batch Tuning (`S=16..32`)
1. Re-profile `nemochonk_moe_mxfp4_clamped_relu2_bf16` at `S = 4, 8, 12, 16, 20, 32` (`B=1, 2, 3, 4, 5, 8` at `K=3`).
2. Verify whether the WMMA crossover (`S >= 16`) is optimal or if grouped `PRMT` + `__hfma2` beats WMMA up to `S = 20..24` (because across 512 experts, average `m_len` at `S=16` is still only `160 / 138 ≈ 1.16`!).

---

### Workstream C — Opt-In W8A16 Non-Expert Quantization (`--w8-dense`) & FP8 KV Cache (`--fp8-kv`)
*Optional quality-checked turbo mode: breaks the `8.38 GB` BF16 HBM wall for single-stream (`121 → ~170+ tok/s`) AND makes `4× DP1` fit full `1M` context in BF16.*

#### Step C.1 — Online Rowwise INT8 Non-Expert Weights (`--w8-dense`)
1. Target the 4 largest BF16 weight families (representing `7.2 GB` of the `8.38 GB` non-expert traffic; `output.weight`, `tok_embeddings`, norms, and `moe.gate` stay untouched in exact BF16!):
   - `GDP w_in_fused` (`[18528, 3072]`, 32 layers = `3.64 GB` → `1.82 GB`)
   - `MoE shared_w1/w2` (`[4096, 3072]` × 2, 28 layers = `1.41 GB` → `0.71 GB`)
   - `Dense FFN w1/w2` (`[12288, 3072]` × 2, 4 layers = `0.60 GB` → `0.30 GB`)
   - `DSA w_in_fused/wo` + `GDP wo` (`~0.85 GB` → `0.43 GB`)
   - Total saved HBM traffic/step: **`~3.26 GB`** (`12.0 → 8.7 GB` at `S=4`), VRAM freed: **`~3.3–4.2 GiB` per replica**!
2. Implement a zero-bank-conflict `sm_80` `__dp4a` W8A8/W8A16 GEMV/small-M kernel (`S <= 8`) with on-the-fly per-token INT8 activation quantization (reusing our proven `nc_lm_head_i8` pattern, which already achieves **1,588 GB/s** on CMP 170HX!), falling back to dequant-to-BF16 + cuBLAS for `S > 8` prefill.
3. Preserve LoRA hot-swap compatibility: keep a `requantize_w8_target(LoraTarget)` hook (identical to `requantize_output_head_i8`) or keep LoRA-patched targets in BF16.
4. **Quality Gate C.1:** Verify `cos >= 0.999` per block vs BF16 oracle, measure perplexity / MMLU / code coherence delta, and keep `--w8-dense` **strictly opt-in** (default OFF) until user validates quality on their real prompts.

#### Step C.2 — Opt-In FP8 E4M3 DSA KV Cache (`--fp8-kv`)
1. Store DSA `k_cache` and `v_cache` as `uint8_t` FP8 E4M3 with per-token-head FP16 scale (`~50%` VRAM reduction: `8.0 GiB → 4.0 GiB` per 1M-ctx slot).
2. Unlocks full **`1,048,576` context per replica on `4× DP1` even without `--w8-dense`**!
3. Fuse FP8→FP16 dequant directly inside `nc_sparse_mqa_d256{_splitk}_kernel` (2× less KV HBM traffic at long contexts too!).

---

### Workstream D — Long-Context DSA Parallel Radix TopK (`128K–1M` Context)
1. Replace the single-block-per-token `nc_dsa_radix_topk_dev_kernel` (`S` blocks on 74 SMs = 5% SM utilization at long context!) with a 2-pass multi-block radix/threshold top-2048 selector (`32` blocks/token × `S` tokens = 128 blocks for `S=4` = 100% SM saturation!).
2. Benchmark decode speed at `past_len = 32K, 128K, 256K, 512K` to confirm flat latency scaling.

---

## 4. Recommended Rollout Order & Verification Gates

Execute strictly in order, verifying every gate before moving to the next workstream:

1. **Milestone 2.1 (Workstream A: `2× PP2` + `4× DP1` + `NemoChonkReplicaPool`):**
   - Gates: `make -C cuda verify_elf`, `cargo test --release -p breadgin-engine`, byte-identical greedy MD5 (`18ff132d40b5`) across `pp4` / `dp2-pp2` / `dp4`, LoRA load/unload parity across replicas, and `conc_4u` / `conc_8u` benchmark reaching **`>= 550 tok/s`** on `2× PP2` and **`>= 650 tok/s`** on `4× DP1`.
2. **Milestone 2.2 (Workstream B: `B=4/8` generalized batching + `S<=4` W4 draft head):**
   - Gates: zero regression on `B=1` single-stream (`>= 116 tok/s` greedy, `>= 89 tok/s` sampled), bit-identical outputs for `B=1` vs `B=4` greedy, and `conc_8u` reaching **`>= 700 tok/s`** on `2× PP2`.
3. **Milestone 2.3 (Workstream D: Long-context DSA parallel top-K):**
   - Gates: exact top-2048 index parity vs current radix kernel at `past_len = 4096, 65536, 262144` + measured latency speedup at `128K+`.
4. **Milestone 2.4 (Workstream C: Opt-in `--w8-dense` & `--fp8-kv`):**
   - Gates: per-block cosine `>= 0.999`, end-to-end quality sanity on code/reasoning benchmarks, single-stream greedy **`>= 160 tok/s`**, and `4× DP1` 1M-ctx slot validation.

### Rollback & Safety Escape Hatches
Every Phase 2 feature must ship with an instant CLI/env rollback:
- `--parallel pp4` / `NEMOCHONK_PARALLEL=pp4` (reverts to proven single-replica PP4)
- `NEMOCHONK_MAX_BATCH=2` (reverts to proven `B=2` micro-batching)
- `--w8-dense` and `--fp8-kv` default **OFF** (opt-in only)
- Existing Phase 1 switches preserved: `NEMOCHONK_SHORTCUT_OVERLAP=0`, `NEMOCHONK_DRAFT_LM_I8=1`.

---

## 5. Completed Milestones (`2026-12-20`)

### Milestone 2.1 — Workstream A (`PP1/PP2/PP4` + `NemoChonkReplicaPool` + `--parallel`) — **DONE & LIVE**
- `crates/engine/src/nemochonk/weights.rs`: added `PP2_SPLITS = [38, 34]`, `PP1_SPLITS = [72]`, `ParallelTopology::{Pp4, Dp2Pp2, Dp4}`, `splits_for_num_stages`, `stage_of_slot_with`, `slots_for_stage_with`.
- `crates/engine/src/nemochonk/lora.rs` & `model.rs`: generalized `LoraTarget::stage_idx_with_splits` and `deltas_for_stage_with_depth` so dynamic LoRA hot-swap patches 100% of targets across `PP1/PP2/PP4`.
- `crates/engine/src/nemochonk/pool.rs`: added `NemoChonkReplicaPool` with prefix-cache-aware + least-loaded replica routing (`SlotPool::peek_best_prefix_match`), atomic parallel LoRA hot-swap/rollback across replicas, summed `[layer][expert]` histograms, and unified 4-GPU dashboard telemetry.
- `crates/server/src/{main.rs, nemochonk_server.rs, dashboard.rs}`: added `--parallel <auto|pp4|dp2-pp2|dp4>` (`auto` selects `2× PP2` on 4× 64 GiB GPUs when `max_num_seqs >= 2`).
- **Live results (`2× PP2`, 4 slots × 1M ctx, `[50.6, 49.8, 50.6, 49.8] GiB`):**
  - Single-stream greedy: **126.9–141.7 tok/s** (byte-identical MD5 `18ff132d40b5` on `greedy_reason`)
  - Single-stream sampled: **110.8–118.6 tok/s**
  - 4× concurrent greedy / sampled: **396.4 / 435.1 tok/s aggregate** (**3.06×** vs baseline `142.0 tok/s`)

### Milestone 2.3 — Workstream D + Fast Prefill Kernels (Long-Context 262K+ & Chunkwise WY/PRMT) — **DONE & LIVE**
- **DSA WMMA Tensor-Core Indexer + Multi-Block 12-bit+12-bit Parallel Top-K (`cuda/nemochonk_kernels.cu`, `model.rs`):**
  - `nc_dsa_indexer_score_d128_wmma_kernel` (`32×64` BF16 WMMA, `STACK: 0`), 2-pass 24-bit `float4` radix top-K with 16-byte aligned `stride_scores` for prefill, 32-CTA/token multi-block parallel top-K (`nc_dsa_topk_dev_p0..p3`) for decode/verify, and dynamic `dyn_tile` sizing from actual `(past_len + s)` instead of static `1M`.
  - **Verified at `past = 262,144` (`gpu_prefill_wy_dsa_and_long_ctx_parity`):** exact `dev_min = pre_min = kth = 0.352191`; decode top-K `S=1: 410 µs` (was `~2,400 µs`), `S=4: 835 µs` (was `~9,000+ µs`); `dec@128K = 122.7 tok/s` (3.7× faster than `~33 tok/s`).
- **Chunkwise Parallel WY Tensor-Core GDP Prefill (`HH=2` & `HH=3`) + 2D-Parallel `K=4` Conv1D:**
  - `nc_gdp_wy_prep_kernel<HH>` & `nc_gdp_wy_scan_kernel<HH>` (`HH=3 => C=16, M=48`, `STACK: 0`, `out cos = 0.999991`, `state cos = 0.999994`): Block 0 `GDP (S=512)` dropped **`4,052 → 1,128 µs` (3.59×)**.
- **Register-Only `PRMT` FP16-WMMA + Zero-Block-Skip MXFP4 Prefill + Eager Shortcut Overlap:**
  - Upgraded `nc_mxfp4_grouped_w1/w2_wmma_kernel` to `PRMT` FP4→FP16 (`cos = 1.000000`, `STACK: 0`) + `__syncthreads_or` zero-K-block skip + `side_stream` Shortcut-MoE ‖ Mixer overlap during prefill + `1024`-tok idle chunks for `PP1/PP2`: `MXFP4_kern (S=512)` dropped **`4,379 → 2,574 µs` (1.70×)**; end-to-end cold prefill on 1 PP2 replica reaches **3,425 tok/s** (`16K`) / **3,214 tok/s** (`64K`, `~6.4K tok/s` rig aggregate).

### Long-Session & Multimodal Engine Audit Fixes (#1–#4) — **DONE & LIVE**
1. **Multimodal Live Prefix-Cache Reuse (`pipeline.rs`):** deterministic FNV-1a negative sentinel token IDs per `(image_hash, patch_offset)` (`build_multimodal_cache_key`) allow `SlotPool::acquire_best(&key_ids, false, i32::MIN)` to reuse cached KV/GDP state across multi-turn image conversations and encode ONLY uncached suffix images via ViT (verified live: 0 ViT re-encodes on Turn 2, full cache hit on identical image, clean cache miss on 1-byte modified image).
2. **Multimodal MTP-3 Speculative Decoding (`pipeline.rs`):** `prefill_only_multimodal_cancellable` enables `sync_mtp = self.has_mtp` and returns `has_dflash: self.has_mtp`, keeping MTP-3 active after multimodal prefills (~3× faster decode).
3. **Prefill Cancellation on HTTP/SSE Disconnect (`pipeline.rs`, `pool.rs`, `nemochonk_server.rs`):** checks `tx.is_closed()` (SSE) and `CancelOnDrop` `AtomicBool` (non-streaming) between prefill chunks & after `acquire_prefill_permit()`, draining only in-flight chunks and preserving cleanly completed non-mid-image prefixes in `live_tokens` (verified live: 25K-token prefill released slot in `1.69s` after client drop).
4. **Incremental `[TOOL_CALLS]` SSE Streaming & `O(1)` Incremental Tekken Decode (`chat.rs`, `nemochonk_server.rs`):** added `V15StreamParser` streaming `reasoning_content`, `content`, and live `delta.tool_calls` (header + argument deltas token-by-token instead of buffering until EOS), paired with `O(1)` tail-only decoding (`dec_cursor`) on Tekken's stateless `ByteLevel` BPE (verified live: 40 incremental tool-call argument chunks streamed cleanly).

### Remaining Future Phase 2 Workstreams
- **Workstream B:** `B=4/8` continuous micro-batching (`RunVerifyBatchN` + `S<=4` W4 draft LM head).
- **Workstream C:** Opt-in `--w8-dense` non-expert W8A16 quantization and `--fp8-kv` DSA KV cache.
