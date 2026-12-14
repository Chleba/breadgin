# qwen4 decode-step per-phase profile (DP2, 2026-12-13)

Question: where do the 14.3 ms/step of qwen4 plain decode (67.5 tok/s) go?
Method: `GLM5_DECODE_PROFILE=3` — CUDA event pairs around named kernel groups
in the qwen4 stage body (eager mode; level >= 2 disables graph capture since
event-record nodes cannot be captured). Events are read after the body-final
sync. 127 decode steps, real Qwen4-35B-A3B checkpoint, temp 0, ~215-token
sequence (87-token prompt + 128 generated). Eager total 14.9 ms vs 14.3 ms
graph-mode step time — event overhead ~0.6 ms; relative shares are valid.

## Per-segment means (ms per decode step, 40 layers = 30 GDN + 10 QSA)

| segment                | ms/step | % of step | per-layer µs |
|------------------------|---------|-----------|--------------|
| qsa_attn (attn+gate+o) | 2.730   | 18.3%     | 273 (QSA)    |
| qsa_topk (indexer)     | 2.360   | 15.8%     | 236 (QSA)    |
| moe_routed (marlin)    | 2.067   | 13.9%     | 52           |
| gdn_proj (4 in_proj)   | 1.213   | 8.1%      | 40 (GDN)     |
| head_lmhead + argmax   | 0.904   | 6.1%      | —           |
| hc_attn (mix chain)    | 0.891   | 6.0%      | 22           |
| hc_ffn (mix chain)     | 0.889   | 6.0%      | 22           |
| qsa_proj (q/k/v+norms) | 0.670   | 4.5%      | 67 (QSA)     |
| moe_shared (BF16 MLP)  | 0.547   | 3.7%      | 14           |
| gdn_out (out_proj)     | 0.421   | 2.8%      | 14 (GDN)     |
| moe_router (logits+topk)| 0.375  | 2.5%      | 9            |
| gdn_core (conv+recurrent) | 0.356 | 2.4%     | 12 (GDN)    |
| qsa_idxproj            | 0.159   | 1.1%      | 16 (QSA)     |
| inj_ffn / inj_attn     | 0.127 / 0.124 | 1.7% | 3 each     |
| ple (layer 1)          | 0.082   | 0.6%      | —           |
| qsa_pool + qsa_append  | 0.114   | 0.8%      | —           |
| head_mixer + embed     | 0.027   | 0.2%      | —           |

Grouped:
- **QSA attention internals: 6.07 ms (41%)** — topk 2.36 + attn 2.73 + proj 0.83 + pool/append 0.11
- **MoE: 3.08 ms (21%)** — routed marlin 2.07 + shared 0.55 + router 0.37
- **GDN: 2.07 ms (14%)** — proj 1.21 + out 0.42 + core 0.36
- **lm_head: 0.90 ms (6%)**
- **HC mixes: 1.78 ms (12%)**
- other: ~0.5 ms

## Verdict on the int8-dense hypothesis (REPORTED — NOT IMPLEMENTED)

The hypothesis (halving dense-projection weight bytes → big win) is NOT
confirmed as the dominant lever:

- All int8-targetable segments (gdn_proj 1.21 + gdn_out 0.42 + qsa_proj 0.67 +
  qsa_idxproj 0.16 + lm_head 0.90 + moe_shared 0.55) sum to **3.91 ms**; at
  best int8 recovers ~half of the bandwidth-bound fraction → **~1.5 ms
  (~10%)**, and part of these small GEMMs is launch/occupancy-bound, not
  bandwidth-bound, so the real win is smaller.
- The actual dominators are NOT weight reads:
  1. **QSA indexer topk + sparse attention = 5.09 ms (34%)** — compute/
     latency-bound kernels over the KV cache and the block-score table (the
     indexer's serial block scan), not projection GEMMs. Cost also GROWS with
     sequence length.
  2. **MoE routed marlin = 2.07 ms** — already W4A16 int4; ~12 MB/token of
     expert weights should stream in ~10 µs at peak BW, so the kernel is ~50x
     off the bandwidth floor at M=1 (tile/occupancy fixed overheads).
  3. **HC mix chains = 1.78 ms** for tiny per-token streams — occupancy-bound
     elementwise work, not weight bandwidth.

Per the DP2 plan gate ("if the distribution says something else is dominant,
REPORT and STOP"), int8 dense projections are SHELVED. The highest-leverage
follow-ups, in order:
1. QSA indexer topk kernel (236 µs/layer at ~215 ctx; serial scan) — algorithmic
   work, grows with context.
2. QSA sparse attention kernel (273 µs/layer).
3. MoE marlin M=1 path (52 µs/layer vs ~0.3 µs bandwidth floor).
4. HC mix chain fusion (22 µs/layer × 2/layer).
5. int8 dense projections + lm_head (~1.5 ms ceiling) — only after 1-4.

## Tooling notes

- `GLM5_DECODE_PROFILE=3` (new): nesting-safe named-segment event profiler in
  `run_qwen4_stage_body_raw` / `run_qwen4_moe_forward` / `run_gdn_forward` /
  `run_qsa_forward`; prints one `[decodeprof3]` line per step (name=ms(count),
  sorted desc). Level 2 (pre-existing) has a pairing bug: its mod-4 pair
  classification assumes 4 marks/layer but the body emits 5 (loop-start mark
  included), so its attn/moe/other split is cyclically shifted — superseded by
  level 3; left in place untouched.
- Default path unchanged (env-gated); 62/62 engine+kernels tests pass; plain
  decode output byte-identical to baseline (md5 305a77d4…) after the
  instrumentation.

## DP2a: MoE M=1 GEMV + QSA indexer topk-par (2026-12-13, decode defaults ON)

Same recipe as the DP2 baseline above (127 decode steps, real Qwen4-35B-A3B
checkpoint, temp 0, ~215-token sequence, `GLM5_DECODE_PROFILE=3`, eager).
Two segment targets from DP2 were addressed:

- `qsa_topk`: serial 512-iteration block argmax → parallel stable rank-count
  (`glm5_qsa_indexer_topk_par`, bitwise-identical selection), decode S==1 only.
- `moe_routed`: Marlin W4A16 mma path → dequant-in-register GEMV
  (`glm5_qwen4_moe_gemv`) for all decode/verify batch sizes S <= 8; Marlin
  stays for prefill (S > 8).

| segment     | DP2 before | DP2a after | delta    |
|-------------|-----------|------------|----------|
| qsa_topk   | 2.360 ms  | 0.206 ms  | **-2.15 ms** |
| moe_routed | 2.067 ms  | 1.638 ms  | **-0.43 ms** |
| attn_qsa (group) | 6.30 ms | 3.92 ms | -2.38 ms |

Full per-segment means (ms/step): attn_qsa 3.922 (group) · qsa_attn 2.726 ·
moe 2.656 (group) · attn_gdn 2.049 · moe_routed 1.638 · gdn_proj 1.200 ·
head_lmhead 0.905 · hc_ffn 0.889 · hc_attn 0.888 · qsa_proj 0.672 ·
moe_shared 0.533 · gdn_out 0.422 · moe_router 0.367 · gdn_core 0.354 ·
qsa_topk 0.206 · qsa_idxproj 0.158 · inj_ffn 0.123 · inj_attn 0.117 ·
ple 0.081 · qsa_pool 0.077 · qsa_append 0.036 · head_mixer 0.018 · embed 0.010.

Server-path plain decode: mean fwd_ms 14.32 → 11.98 (`GLM5_SPEC_PROFILE`,
700-token completions); wall throughput 67.5 → 83.2 tok/s (k_sweep, r3).

Honest accounting vs the DP2 targets: qsa_topk beat its 0.3–0.5 ms target
(0.206); moe_routed did NOT reach 0.3–0.5 ms — the GEMV lands at 1.64 ms,
still ~30x off the ~50 µs bandwidth floor for ~12 MB of expert weights per
token. The remaining moe_routed cost is per-assignment kernel-launch /
occupancy overhead across 40 layers × 8 experts (320 tiny GEMV launches per
step), not weight streaming. Next lever would be batching the per-expert GEMVs
or a persistent-kernel formulation. Remaining step dominators after DP2a:
qsa_attn 2.73, moe_routed 1.64, gdn_proj 1.20, lm_head 0.90, hc chains 1.78.

## DP2b after-profile (2026-12-13, grouped MoE GEMV + QSA decode attention restructure)

Same method as DP2a (`GLM5_DECODE_PROFILE=3`, CLI generate, eager, 127 decode
steps, ~87-token prompt + 128 generated, temp 0, real checkpoint). DP2b
changes measured here:

- `qsa_attn`: decode call site swapped to the warp-per-index kernel the MTP
  drafter already used (`glm5_qsa_attn_mtp`): pass-1 scores + softmax with a
  per-index warp reduction, pass-2 accumulates 8-dim lane slices with one
  cross-warp partial sum. Parity <= 1e-2 vs the legacy serial kernel (bf16
  output rounding dominates) — output text re-baselined by design.
  `GLM5_QSA_ATTN_FAST=0` opts out.
- `moe_routed`: the DP2a GEMV regrouped into tight per-(expert, tile) grids
  with unrolled K-group loops (bitwise-identical outputs).

| segment          | DP2a after | DP2b after | delta        |
|------------------|-----------|------------|--------------|
| qsa_attn         | 2.726 ms  | 1.073 ms   | **-1.65 ms** |
| moe_routed       | 1.638 ms  | 1.140 ms   | **-0.50 ms** |
| attn_qsa (group) | 3.922 ms  | 2.264 ms   | -1.66 ms     |
| moe (group)      | 2.656 ms  | 2.166 ms   | -0.49 ms     |

Full per-segment means (ms/step): attn_qsa 2.264 (group) · attn_gdn 2.048
(group) · moe 2.166 (group) · qsa_attn 1.073 · moe_routed 1.140 · gdn_proj
1.200 · head_lmhead 0.904 · hc_attn 0.891 · hc_ffn 0.890 · qsa_proj 0.669 ·
moe_shared 0.542 · gdn_out 0.421 · moe_router 0.367 · gdn_core 0.354 ·
qsa_topk 0.201 · qsa_idxproj 0.159 · inj_ffn 0.124 · inj_attn 0.117 ·
ple 0.081 · qsa_pool 0.080 · qsa_append 0.036 · head_mixer 0.018 · embed
0.009. Leaf sum ~9.28 ms vs ~11.42 ms after DP2a (**-2.14 ms**); untouched
segments (gdn_*, hc_*, head_lmhead, qsa_proj/topk) reproduce DP2a values to
within noise, confirming the two fixes are the only movers.

Server-path plain decode: mean fwd_ms 11.98 → 8.55 (`GLM5_SPEC_PROFILE`,
700-token completions); wall throughput 83.2 → 116.7 tok/s (k_sweep, r3;
mean 115.2) — **the >= 110 tok/s DP2b target is MET**.

Honest accounting vs the DP2b targets: qsa_attn target was 0.7–1.0 ms —
landed at 1.073 ms (2.5x win, just above the band). moe_routed target was
0.4–0.7 ms — landed at 1.140 ms (1.44x win, target missed; still ~15x off the
bandwidth floor). Remaining step dominators after DP2b: attn_gdn group 2.05
(gdn_proj 1.20 + gdn_out 0.42 + gdn_core 0.35), moe group 2.17 (routed 1.14 +
shared 0.54 + router 0.37), hc chains 1.78, lm_head 0.90, qsa_attn 1.07.
Next levers: gdn_proj, hc mix chains, lm_head; moe_routed would need a
persistent/batched-expert formulation to reach its floor.

Known issue (out of scope, flagged): the SERVER pipeline path still captures
its S=1 CUDA graph when `GLM5_DECODE_PROFILE=3` is set (`use_graph_s1` in
`pipeline.rs` lacks the `dprof_level < 2` / `GLM5_NO_GRAPH` guards that
`model.rs` has), so server-side prof3 aborts after step 0 with "operation not
permitted when stream is capturing". The profile above uses the CLI path,
which gates correctly — same methodology as the DP2/DP2a before-values.

## DP2c after-profile (2026-12-13, gdn proj grouping + hc-fused/lm-head-fast candidates)

Same method (GLM5_DECODE_PROFILE=3, CLI generate, eager, 127 steps, ~70-token
RoPE prompt + 128 generated, temp 0, real checkpoint). Three DP2c candidates
were built as env-gated kernel variants (all with CPU-reference parity tests
in `crates/engine/tests/qwen4_dp2c_kernels.rs`):

- `glm5_qgdn_proj_grouped` (GLM5_GDN_PROJ_GROUP): the four GDN in-projection
  GEMMs (qkv/a/b/z, all K=D) in ONE launch; per-row math BIT-IDENTICAL to the
  4-launch cuBLAS dispatch (body copies of exactly the same mma kernels).
  **Default ON** (GLM5_GDN_PROJ_GROUP=0 opts out).
- `glm5_qhc_fused_down` + `glm5_qhc_fused_up` (GLM5_HC_FUSED=1): the 7-launch
  HC mix chain fused into 2 kernels (norm+down+silu / up+sigmoid+mix+inject).
  `normed` bitwise vs qhc_norm; low/mixw/mixed re-baselined by design.
- `glm5_lm_head_fast` (GLM5_HEAD_FAST=1): warp-per-row uint4-vectorized GEMV
  for the lm_head instead of the sinv mma split-K dispatch.

| segment    | DP2b before | DP2c after (all on) | delta        |
|------------|-------------|---------------------|--------------|
| gdn_proj  | 1.200 ms    | 1.056 ms            | **-0.144 ms** |
| hc_attn   | 0.889 ms    | 1.864 ms            | **+0.975 ms** |
| hc_ffn    | 0.888 ms    | 1.868 ms            | **+0.980 ms** |
| head_lmhead | 0.905 ms  | 0.911 ms            | +0.006 ms    |

Verdicts:

- **gdn_proj grouping: LANDED (default ON).** -0.144 ms/step, byte-identical
  CLI output vs the 4-launch path (512-token temp-0 cmp) and byte-identical
  sweep text (md5 aff369072f29, unchanged from DP2b). Target 0.5-0.7 ms
  missed (the four GEMMs are launch-latency-bound; one launch of the same
  bodies saves ~0.14 ms, not ~0.6), but it is a free, lossless win.
- **HC fused chain: PERF GATE FAILED — stays env-gated OFF.** The fused
  two-kernel chain is ~2x SLOWER than the unfused cuBLAS dispatch (1.86 vs
  0.89 ms per chain, +1.95 ms/step total): at D=2048/HC=4 the custom GEMV
  loses to cuBLAS's tiled kernels on the 8192x2048 down-projection. The
  parity/determinism properties are fine (normed bitwise, run-to-run
  deterministic); it is purely a speed loss. Opt-in for experimentation only.
- **lm_head fast GEMV: PERF GATE FAILED — stays env-gated OFF.** 0.905 ->
  0.911 ms/step (no win): the sinv mma split-K dispatch is already at the
  bandwidth floor for the 248320x2048 bf16 weight read.

With only the landed fix (gdn grouping), plain decode fwd is 8.55 -> 8.40
ms/step (server specprof, 700-token completions); k_sweep r3: plain 118.5,
dfk3 141.6, mtp1 133.2, mtp2 141.4, mtp3 130.5 tok/s (DP2b: 116.7 / 140.0 /
131.4 / 139.4 / 128.9). The >= 150 tok/s DP2c target was NOT met — the two
failed candidates would have needed to deliver ~-1.9 ms (hc) and ~-0.4 ms
(lm_head) and delivered +1.95 and +0.006 instead. Honest remaining gap vs the
basalt reference (plain 313 tok/s): step is ~8.4 ms; dominators unchanged
(attn_gdn 1.92, moe 2.14, hc chains 1.78, qsa_attn 1.03, lm_head 0.90).
Next levers: the hc chains need a different formulation (the mix chain is
cuBLAS-bound, not fusion-bound), and moe_routed (1.14) still has the biggest
absolute headroom via a persistent/batched-expert kernel.

## DP3 after-profile (2026-12-13, persistent fused MoE decode kernel — GLM5_MOE_PERSIST=1)

Landed as commit 95c9541 "feat(qwen4): persistent fused MoE decode kernel
(GLM5_MOE_PERSIST=1, S==1 decode)". `qwen4_moe_gemv_persist_kernel<4>`
(cuda/glm5_kernels.cu ~5057) replaces the GEMV path's three launches per MoE
layer (gate_up, down, reduce) with ONE launch: counter handout (ctr[0] gate_up
items, ctr[1] down items), a device-wide phase barrier between gate/up and
down (threadfence + atomicAdd, last block flips the flag), warp-granular
8-row down items covering all K=2048 rows, block-wide fixed-order topk fold
(s_fold[WARPS] + post-fold __syncthreads), and device-side counter self-reset
at kernel end (CUDA-graph-replay safe). Opt-in via `GLM5_MOE_PERSIST=1`,
gated to S==1 decode steps ONLY (rationale below).

A/B (GLM5_DECODE_PROFILE=3, CLI generate, eager, 128 generated tokens, mean
over the last 100 steps):

| segment    | GEMV baseline | persist  | delta                  |
|------------|---------------|----------|------------------------|
| moe_routed | 1.133 ms      | 0.797 ms | **-0.336 ms (1.42x)**  |
| total step | 15.340 ms     | 14.692 ms | -0.648 ms             |

(An earlier 0.736 ms moe_routed number was INVALID — measured on a kernel
covering only half the down rows; superseded by the fixed kernel.)

Why S==1 only: with persist enabled for ALL S<=8 (including verify batches
S=3..4), drafter modes regressed — dfk3 ~131.1 tok/s (-7.4% vs 141.6), mtp2
~137.7 (-2.6% vs 141.4) — while plain still won (~122.4). The GEMV path
already fills the GPU at S>=2 and the persist kernel's grid barrier/handout
overhead does not pay there; hence the `s == 1` gate in `qwen4_forward.rs`.

Validator-caught bugs (lessons learned — the first parity run PASSED while
the kernel was wrong):

1. **CRITICAL — down-row coverage**: `dn_tiles = K >> 4` with 8-row down
   items wrote only rows 0..1023 of 2048; the fold read stale scratch for the
   upper half (production partials are non-zeroed). Fixed to `K >> 3` with
   verified row mapping.
2. **CRITICAL — test masking**: the parity test shared the partials buffer
   with the GEMV path, which ran first and pre-filled the unwritten half —
   masking bug (1) so parity/determinism/S-invariance all "passed". Fixed
   with NaN-sentinel poisoning before every invocation + a NaN-free assert.
3. **MAJOR — SMEM cross-round race**: s_fold/s_dn next-round tid0 overwrites
   were unordered vs the previous round's fold reads; fixed with
   __syncthreads after the fold loop.
4. minor: hidden_size/128 > 16 entry guard added.

Post-fix test `qwen4_moe_persist`: parity max_rel 9.814e-6 (<= 2e-2), argmax
8/8, bitwise run-to-run determinism, bitwise S-invariance (S=1 vs S=8),
sentinel clean. Full suite 68/68 (67 banked + 1 new).

Gates (flag ON): `tools/spec_losslessness_server.sh mtp2 k3` **FAILS** with
the landed S==1 gate (reproducible at HEAD 2ea9114, 2026-12-13, with the
default flip attempted AND with explicit `GLM5_MOE_PERSIST=1` — identical
FAIL both ways; `GLM5_MOE_PERSIST=0` PASSES): the drafter leg's committed
tokens are GEMV-verify-determined (1348 bytes on the gate prompt) while the
no-drafter leg is persist-decode (1298 bytes) — an argmax flip between the
two numerics baselines. The earlier "PASS" was measured BEFORE the S==1 gate
was added (persist active for ALL S<=8, so both gate legs then used persist
numerics and matched). What DOES hold flag-ON: k_sweep drafter responses
byte-identical to the banked GEMV md5 `4c532a39f3d9` (the drafter path never
touches the target MoE at S==1 — the MTP draft head is separate and verify
runs S>=2 GEMV); plain persist responses self-consistent at md5
`1ca93c160351`; CLI determinism 3x (512-tok, temp 0) `fbfd101d174604f8`;
kernel parity vs GEMV max_rel 9.8e-6 with argmax agreement. Default-flip
blocker: notes/qwen4/PERF_ROADMAP.md §4. Sweep table:
evidence/mtp/sweep/SUMMARY.md (DP3 re-sweep).

Remaining headroom: the down phase runs ~400 GB/s effective on real weights
(latency-bound, 2 MB/layer) plus ~2.5 µs grid barrier; candidates: larger
per-warp down tiles/ILP, cp.async inter reads, cheaper barrier. TEMP
ctr[200..203] phase instrumentation remains in the kernel (harmless,
graph-safe; remove when the campaign concludes). Persist numerics differ from
GEMV (different accumulation grouping) — M4 transformers parity (<= 2e-2,
`tools/convert_m4.py` recipe) is still required before flipping the default;
default stays GEMV.

## DP3b: 16-row down items + production-shape bench L2-artifact lesson (2026-12-13, commit 9ab5785)

Two follow-ups to DP3, both landed in 9ab5785 (docs recorded here; code/tests in that commit).

**16-row down items.** The persist kernel's down phase reworked so one warp computes BOTH
row-halves of its 16-row tile — each tile's weight words are read once (the 8-row variant
read every tile twice). Per-row k-order unchanged → bitwise identical. Production-shape bench
(`crates/engine/tests/qwen4_moe_persist_bench.rs`): cold S=1 15.38 µs (was 16.27, -5.5%),
warm 11.45 µs (-14.5%). In-server: NEUTRAL — moe_routed 0.792 vs 0.797 ms/step (real-pipeline
memory state dominates; the ~3.5-4 µs/layer in-server-vs-bench overhead band swallows the
gain). Default path unchanged (1.133 ms GEMV). Kept as strictly-better code, honestly
recorded as in-server-neutral.

**Bench L2-artifact lesson (directionally misleading, not just optimistic).** The
production-shape bench (D=2048 / NINTER=512 / 256 experts / topk 8, CUDA-event timing) uses
cold-rotated expert ids — iteration i base offset `(i*8)%256`, so consecutive calls touch
disjoint 8-expert sets (12 MB DRAM streaming/call, 384 MB pool >> L2) — vs L2-warm (fixed
ids). Result: the artifact is DECISIVE and flips the sign.

| S   | cold: persist vs GEMV        | warm: winner          |
|-----|------------------------------|-----------------------|
| 1   | 16.19 vs 24.46 µs (-33.8%)   | persist               |
| 3   | 23.03 vs 27.10 µs (-15.0%)   | GEMV by 5-7%          |
| 4   | -2.6%                        | GEMV by 5-7%          |
| 8   | 52.80 vs 56.47 µs (-6.5%)    | GEMV by 5-7%          |

The earlier 16-expert L2-resident probe was directionally WRONG. CAVEAT: the bench's
cold-rotation win does NOT transfer in-server — back-to-back same-kernel calls keep memory
state warmer than the real interleaved pipeline — proven by the `GLM5_MOE_PERSIST=2`
in-server sweep (dfk3 -6.7%, mtp2 -1.3% despite the bench's cold win at every S;
evidence/mtp/sweep/SUMMARY.md, =2 section). Bench parity: max_rel <= 1.2e-5, argmax S/S,
NaN-sentinel clean, S=8 bitwise determinism.

**Tooling note.** `GLM5_DECODE_PROFILE=3` (decodeprof3) is hard-gated to
`s == 1 && !speculative_mode` (`qwen4_forward.rs` ~391/588/880/1194) — it emits NOTHING in
speculative mode. Verify-shape attribution (e.g. the =2 verify_ms A/B) must use
`GLM5_SPEC_PROFILE` instead.

## DP4 after-profile (2026-12-14, fused GDN decode core — commit 53b13eb)

Landed as commit 53b13eb "feat(qwen4): fused GDN decode core (DP4) — 6->2
launches per layer, bitwise". `qgdn_recurrent_fused_kernel` (1024 threads,
grid dim3(HV, 1, B)) replaces the five-kernel decode sequence
{`glm5_split_2d_bf16` ×2, `qgdn_gating`, `qgdn_recurrent_reg128`,
`qgdn_norm_gate`} on the decode paths — **6 → 2 launches per GDN layer**
(conv + fused recurrent). The fused kernel reads q/k/v directly from the
fused conv output (per-token [q|k|v] layout), does gating in-kernel
(identical formula and expression order), and applies RMSNormGated + sigmoid
z gate in the epilogue with the identical reduction order — including the
bf16 round of the recurrent output before RMS. Prefill (non-spec S >= 2)
keeps the original kernel sequence; the spec variants
(`qgdn_recurrent_spec_d`) were refactored to the same fused layout (replay
rows read stored f32 gates).

Perf (GLM5_DECODE_PROFILE=3, CLI generate, eager, temp 0, real checkpoint):

| segment   | DP2c before | DP4 after | delta        |
|-----------|-------------|-----------|--------------|
| gdn_core  | 0.350 ms    | 0.297 ms  | **-15%**     |
| gdn_proj  | 1.046 ms    | 1.046 ms  | unchanged    |
| gdn_out   | 0.420 ms    | 0.420 ms  | unchanged    |
| moe_routed| 1.130 ms    | 1.130 ms  | unchanged    |

Eager step ~15.27 ms (was 15.32).

**Bitwise proof:** pre-fusion vs post-fusion CLI output identical (md5
`126fa567843a`, git-stash A/B on the same command). Gates: 69 tests pass,
GDN parity suite 10/10, losslessness mtp2+k3 PASS (1348 bytes), determinism
3x identical.

**Corrected bandwidth arithmetic** (fixes an error in the earlier inspection
notes): per-SEGMENT times are per-STEP totals over the 30 GDN layers, not
per-layer. gdn_proj 1.046 ms / 30 = 34.9 µs/layer for ~50.6 MB of weights =
**~1.45 TB/s (~85% of the ~1.7 TB/s peak) — NEAR FLOOR**, little
bitwise-safe headroom. gdn_out 0.420/30 = 14 µs for 16.8 MB = ~1.2 TB/s.
gdn_core 0.297/30 = 9.9 µs for ~4.3 MB (state 2.1 r + 2.1 w + conv +
activations) = ~435 GB/s — latency/launch-bound; after the fusion the
remaining cost is the recurrent kernel's serial structure (register state
tile, syncthreads per token), and deeper restructuring (basalt-style:
persistent mid-chain kernel fusing proj+recurrence+out with TMA state
staging, PDL, int8 weights) would break the bitwise contract or require the
int8 campaign.

**Strategic conclusion for lever 3:** the GDN bitwise-safe pool is now
mostly exhausted (proj near floor, core fused). The REAL remaining GDN lever
is int8 projections — basalt uses int8 rows + fp32 scales for qkv/z/out:
~32.8 MiB/layer vs our ~67.4 MB BF16, half the bytes; our GDN proj+out =
1.47 ms/step at ~1.35 TB/s avg → int8 floor ~0.73 ms, **save ~0.7 ms/step**
— that is PERF_ROADMAP lever 4, parity-gated (M4 prefill <= 2e-2 +
re-baseline; the M4 decode-step gate is unusable, see
[M4_TRANSFORMERS_PARITY.md](../notes/qwen4/M4_TRANSFORMERS_PARITY.md)).

## DP5 after-profile (2026-12-14, int8 W8A16 GDN decode projections — commit a7fb25d)

Landed as commit a7fb25d "feat(qwen4): int8 W8A16 group-128 GDN decode
projections (GLM5_GDN_INT8=1, default OFF)". Opt-in via `GLM5_GDN_INT8=1`;
decode-only (S<=8) — prefill keeps BF16 weights (dual format, +1 GB VRAM when
flagged). VRAM/KV check: auto-sizing is IDENTICAL with the flag ON and OFF
(16384 x 4 slots = 65536 KV tokens) — the +1 GB is absorbed by the
16384-token family cap, no KV capacity loss.

Design:

- **Format**: int8 W8A16 group-128 — weights int8 [N,K] + bf16 scales
  [N,K/128], symmetric max-abs per 128-group (~4x finer than basalt's per-row
  scales).
- **Load-time quantization**: `glm5_qgdn_quant_i8` (BF16 -> int8+scales, on
  GPU, at model load when the flag is set).
- **Decode mma path**: `q4_mma_splitk_rows_i8` dequantizes int8->bf16
  IN-REGISTER at smem-store (coalesced uint4 int8 loads: one uint4 = 16 int8
  = a full 16-element chunk), same mma.sync + fp32 accumulation as the BF16
  kernel. a/b activations stay BF16 (128 KB).
- **out_proj split-K**: `q4_gdn_out_i8_splitk_kernel` (4 K-chunks x 128
  row-tiles = 512 blocks, f32 partials [4,S,N], fixed-order chunk reduce)
  replacing the occupancy-bound cuBLAS dispatch (128 blocks, 640 GB/s). The
  first int8 attempt was 0.395 ms — occupancy-bound; split-K fixed it.
- **WHY mma not GEMV**: the scalar GEMV form only reaches ~600-740 GB/s (MoE
  persist measured), the mma grouped form 1.45 TB/s — int8 must ride the mma
  path to convert halved bytes into halved time.

Perf (GLM5_DECODE_PROFILE=3, CLI generate, eager, 128 generated tokens, mean
over the last 100 steps):

| segment    | BF16 (banked) | int8     | delta                    |
|------------|---------------|----------|--------------------------|
| gdn_proj  | 1.048 ms      | 0.605 ms | **-42%**                 |
| gdn_out   | 0.424 ms      | 0.300 ms | **-29%** (split-K)       |
| gdn_core  | 0.292 ms      | 0.292 ms | unchanged                |
| moe_routed| ~1.14 ms      | ~1.14 ms | unchanged                |

Combined **-0.57 ms/step**. Default (flag unset) path exactly banked
(1.048/0.424/0.298/1.131).

k_sweep (flag ON, r2/r3, vs banked — full table:
evidence/mtp/sweep/SUMMARY.md, DP5 section):

| mode          | int8 r2/r3 | banked      | delta                |
|---------------|-----------:|-------------|----------------------|
| plain         | 127.5/127.7| 118.8/118.7 | **+7.4%**            |
| dflash2 K=3   | 143.5/143.5| 142.1        | +1.0%                |
| mtp K=1       | 138.0/138.0| 133.1/133.4 | +3.6%                |
| mtp K=2       | 145.0/145.3| 141.7/141.5 | **+2.5% — new best** |
| mtp K=3       | 135.5/135.6| 129.7/130.3 | +4.4%                |

All 15 responses byte-identical, md5 `21feff5ebf56` — the losslessness
arbiter HOLDS (whole-path change like DP2a/b/c: plain decode and drafter
verify share the int8 numerics).

Gates: 74 tests pass (5 new in `crates/engine/tests/qwen4_gdn_int8.rs`:
`quant_error_bound`, `grouped_proj_int8_parity`, `out_proj_int8_parity`,
`out_proj_int8_splitk_parity` — CPU-ref exact-match max_rel 0.0 —,
`determinism_and_s_invariance`). Losslessness mtp2+k3 PASS (1330 bytes).
Determinism: int8-path CLI md5 `ced691621090` x3 (new flag-gated reference;
default-path `126fa567843a` unchanged). Coherent output.

Numerics note: weight-only quantization error (~0.1-0.3% relative per
projection output; activations stay BF16, no activation quant) — deliberately
chosen over basalt's int8-activations s8-mma format to keep the M4-prefill
gate meaningful (prefill stays BF16 in phase 1) and the numerics drift
minimal.

Phase-2 options: (a) unify formats (drop BF16 copies, prefill dequant-scratch
or int8 prefill kernels) to reclaim the +1 GB; (b) extend the same machinery
to the HC chains (hc_ffn/hc_attn, 1.78 ms/step BF16 GEMV pool at 8192x2048 —
same int8 mma primitives, estimated ~+0.8-0.9 ms/step additional); (c)
default-flip decision after a soak period.

## DP5 phase 2 after-profile (2026-12-14, int8 W8A16 HC mix chains — commit bf7fb5b)

Landed as commit bf7fb5b "feat(qwen4): int8 W8A16 group-128 HC mix chains
(GLM5_HC_INT8=1, default OFF)". Opt-in via `GLM5_HC_INT8=1`; decode/verify
S<=8 only — prefill stays BF16.

Design:

- **Format**: int8 W8A16 group-128 (bf16 scales), load-time quantization of
  mix_down [256,8192], mix_up [8192,256], padded block_inject [16,8192];
  hc_norm stays BF16; dual format ~+330 MiB.
- **Decode chain: 4 launches vs BF16's 7**:
  1. `glm5_qhc_down_inj_i8_splitk` — down+inj in ONE split-K launch
     (KSPLIT<=8, 17 row-tiles), branch RMS norm fused into the x-load,
     silu_div/sigmoid2_div fused into the fixed-order reduce epilogues;
  2. `glm5_qhc_up_i8` — int8 mma with fused sigmoid epilogue;
  3. `glm5_qhc_mix_mean_norm` — inline branch norm on a wide grid.
- `q4_mma_splitk_rows_i8` extended additively (EPI/NORMFUSE template args,
  `if constexpr` defaults — existing instantiations compile unchanged).
- Fixed scratch `q4.hc_part` (69,632 B, graph-safe).

Eager A/B (GLM5_DECODE_PROFILE=3, 63-step means):

| segment  | BF16     | int8     | delta              |
|----------|----------|----------|--------------------|
| hc_attn  | 0.888 ms | 0.623 ms | -29.8%             |
| hc_ffn   | 0.882 ms | 0.624 ms | -29.3%             |
| combined | 1.770 ms | 1.247 ms | **-29.5%**         |

All other segments within noise; eager end-to-end 108.10 → 114.75 tok/s
(+6.2%).

Validation: row-invariance bitwise-enforced by tests; independent validator
review 10/10 checklist PASS, 0 blockers. Tests:
`crates/engine/tests/qwen4_hc_int8.rs` — 4 tests (`quant_error_bound`;
`down_inj_int8_splitk_parity` gated on beyond-one-ulp max_rel <= 5e-3 with raw
max_rel informational — 0/2176 outputs exceed one bf16 ulp of the pre-rounding
CPU f32 value, inj bitwise exact; `up_int8_parity`;
`up_determinism_and_s_invariance`). Full suite: 79 passed / 0 failed /
1 ignored.

Server gates (700-token server completions, temp 0, sm_120 RTX 5090):

- **Config (a) `GLM5_HC_INT8=1`**: losslessness mtp2+k3 PASS (byte-identical
  vs `--drafter none`, 1314 bytes); k_sweep 5 modes x 3 reps ALL 15 responses
  one md5 `2d20d4651eb064c1eeada40d7676827d`; plain 125.5 tok/s / 7.97 ms
  (+5.9% vs banked 118.5). Full table:
  evidence/mtp/sweep/SUMMARY.md (HC int8 section).
- **Config (b) `GLM5_GDN_INT8=1 GLM5_HC_INT8=1`**: losslessness mtp2+k3 PASS
  (1217 bytes); sweep unified md5 `98880f57b673ce4682582a33f320ccb0`; plain
  **135.4 tok/s / 7.39 ms (+14.3% vs banked 118.5)**; mtp2 **146.9 / 6.81 —
  NEW CAMPAIGN BEST** (prev 145.2). Full table:
  evidence/mtp/sweep/SUMMARY.md (GDN+HC section).

Determinism: default path `126fa567843a` unchanged (verified post-edit);
HC-int8 path `0abbd308918e6f43693afd77b041c881` (3x, re-verified post-edit);
GDN+HC path `796c2918821cb1f971d59516f9187c1c` (new; recipe: both flags
exported, archived RoPE prompt — see notes/qwen4/PERF_ROADMAP.md §1,
`--max-tokens 512 --temperature 0`).

Notes: one-time transient test hang attributed to desktop GPU contention
(0/6 repro, compute-sanitizer synccheck+racecheck clean, fixed-seed data) —
environmental protocol: check nvidia-smi, re-run 3x with `timeout` before
suspecting code. VRAM: config (b) +0.96 GiB fixed vs (a) (int8 GDN copies);
no OOM at 0.95 util. Status: gate-clean opt-in banked win; DEFAULT FLIP
PENDING soak period + separate commit (campaign rule), same status as
`GLM5_GDN_INT8`.
