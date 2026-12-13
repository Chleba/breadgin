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
