# qwen4 server K-sweep: MTP vs DFlash2 vs plain (2026-12-13, post QSA-variant optimization)

Setup: 1× GPU (RTX 5090, sm_120), qwen4-35b-a3b W4A16, `--no-vision`, port 8932, temp 0,
non-streaming `/v1/completions`, max_tokens 700 (all runs hit the 700 cap,
finish_reason=length), 3 completions per server start (r1 = warmup; table
reports r3, r2 agreed within ~0.3%). `GLM5_SPEC_PROFILE=1` for per-step stats.
Harness: `tools/k_sweep.sh`. Raw responses: `resp_<mode>_r{1,2,3}.json`,
wall times: `wall_<mode>_r{1,2,3}.txt` (serve logs with raw `[specprof]`
lines are gitignored — stats below are aggregated from them).

This sweep was re-run in full after the MTP-only QSA kernel variants
(`glm5_qsa_indexer_topk_mtp`, `glm5_qsa_attn_mtp` — drafter path only, shared
kernels untouched) landed. Baseline table (pre-optimization) in the previous
revision of this file: plain 67.7 | dfk3 110.9 | mtp1 99.1 | mtp2 105.2 | mtp3 101.7.

## Throughput (700-token completions)

| mode          | tok/s  | vs plain | mean tok/step | mean step ms | mean verify ms |
|---------------|--------|----------|---------------|--------------|----------------|
| plain         |  67.5  | 1.00x    | 1.000         | 14.78 (fwd)  | —              |
| dflash2 K=3   | 110.9  | 1.64x    | 1.891         | 17.00         | 17.00          |
| mtp K=1       | 102.5  | 1.52x    | 1.684         | 16.33         | 16.33          |
| mtp K=2       | 112.4  | 1.66x    | 2.026         | 17.92         | 17.92          |
| mtp K=3       | 111.5  | 1.65x    | 2.179         | 19.43         | 19.43          |

## Acceptance per position (fraction of steps with acc >= j)

| mode        | P(acc>=1) | P(acc>=2) | P(acc>=3) | mean acc |
|-------------|-----------|-----------|-----------|----------|
| dflash2 K=3 | 0.533     | 0.245     | 0.114     | 0.891    |
| mtp K=1     | 0.684     | —         | —         | 0.684    |
| mtp K=2     | 0.689     | 0.337     | —         | 1.026    |
| mtp K=3     | 0.680     | 0.345     | 0.154     | 1.179    |

## QSA drafter-phase profile (GLM5_MTP_PROFILE=1, mtp K=2, per draft step)

| phase | before (shared kernels) | after (MTP-only variants) |
|-------|-------------------------|---------------------------|
| qsa proj   | —        | 0.088 ms |
| qsa rope   | —        | 0.019 ms |
| qsa pool   | —        | 0.024 ms |
| qsa attn  | 0.694 ms | 0.088 ms |
| qsa total | 0.869 ms | 0.220 ms |

The MTP-only variants restructure the drafter's tiny-batch (S=1..2, B=1) QSA
path: topk replaces the shared kernel's 512-iteration serial block-wide argmax
with a parallel stable rank-count (bitwise-identical selection); attn processes
indices in chunks of 8 with one cross-warp barrier per chunk instead of two per
index (bitwise-identical scores/weights; output parity at <=1e-2, bf16 rounding
dominates). Shared `glm5_qsa_indexer_topk` / `glm5_qsa_attn` call sites and
bodies are untouched (diff is purely additive), so the main-model and dflash2
paths are unchanged.

## Verdict

- **MTP K=2 is now the fastest mode (1.66x) and beats DFlash2 K=3 (1.64x)** —
  it is the recommended default drafter. MTP K=3 (1.65x) also edges out DFlash2.
- The win comes from the drafter's QSA phase dropping 0.87 → 0.22 ms per draft
  step; MTP K=2's step cost (17.92 ms) is now only ~0.9 ms above DFlash2 K=3
  (17.00 ms) while accepting more per step (2.026 vs 1.891 tok/step).
- MTP K=2 needs no separate drafter checkpoint (loads the MTP layer from the
  main checkpoint), so it also removes the DFlash2 drafter-dir dependency.
- Drafter MoE state: per-assignment accumulation D2H removed (GPU-side
  scatter-add); one s*8*4-byte topk-index download remains per MoE call for
  pointer dispatch (`topk_w` stays on device).
- CLI (engine path, 512-token RoPE prompt): base 70.0 tok/s, mtp K=2 124.9
  (1.78x), mtp K=3 131.9 (1.88x).

## Losslessness (same run, same prompt, temp 0)

`choices[0].text` byte-identical across plain / dfk3 / mtp1 / mtp2 / mtp3
(3402 chars each; full JSON differs only in id/created/timing fields).
CLI losslessness (current binary): `cli_base` md5 `305a77d4…` identical to
mtp K=2 and K=3 (512-token RoPE-prompt generations). Server-path gate
(`tools/spec_losslessness_server.sh mtp2 mtp3`): PASS, byte-identical (1258
bytes each). Reject path (`GLM5_SPEC_REJECT_ALL=1`, CLI K=2): rc=0, no
drift/abort, byte-identical output, all 512 steps rejected
(mean_tok_per_step=1.00).

## Post-doorbell re-sweep (2026-12-13, sync-free decode loop)

The pinned-doorbell decode loop (qwen4 DP1: mapped pinned {seq,token,eos}
publish instead of cudaStreamSynchronize + per-step D2H; self-fed input token)
was re-swept in full — same harness, same prompt, 3 reps per mode:

| mode          | tok/s (doorbell) | tok/s (before) | delta |
|---------------|------------------|----------------|-------|
| plain         |  67.6            | 67.5           | ~0    |
| dflash2 K=3   | 110.9            | 110.9          | ~0    |
| mtp K=1       | 102.5            | 102.5          | ~0    |
| mtp K=2       | 112.5            | 112.4          | ~0    |
| mtp K=3       | 111.6            | 111.5          | ~0    |

Throughput is UNCHANGED across all modes: the decode step is GPU-bound, not
sync-bound. `GLM5_DECODE_PROFILE=1` on the CLI plain path (511 steps, doorbell
active on every step, db=1): host staging 0.009 ms + launch 0.017 ms +
stream sync 0.000 ms per step — the remaining ~14.2 ms is pure GPU forward
time (`GLM5_SPEC_PROFILE` mean fwd_ms 14.31 vs 13.6 ms fixed pre-doorbell).
The doorbell win is structural (no per-step sync/D2H/H2D in the host loop,
~0.03 ms/step host overhead) and matters for concurrency, not for single-
stream batch-1 latency, which is now exactly the GPU kernel time.

Determinism gate (CLI, 512-token RoPE prompt, temp 0, post-doorbell binary):
3x plain + 3x mtp K=2 all byte-identical to the pre-doorbell baseline
(md5 305a77d4…). Server losslessness (mtp2 + k3): PASS byte-identical.

## DP2a re-sweep (2026-12-13, MoE GEMV S<=8 + QSA indexer topk-par decode defaults)

Full re-run after DP2a landed (qwen4-only, GLM untouched): routed-expert MoE
switches to the dequant-in-register GEMV for every decode/verify batch size
S <= 8 (Marlin stays for prefill), and the main-model QSA indexer topk uses the
parallel stable rank-count at decode S==1 (bitwise-identical selection). Same
harness, same prompt, 3 reps per mode, r3 reported:

| mode          | tok/s (DP2a) | tok/s (DP1) | delta  |
|---------------|--------------|-------------|--------|
| plain         |  83.2         | 67.5         | 1.23x  |
| dflash2 K=3   | 115.2         | 110.9         | 1.04x  |
| mtp K=1       | 107.2         | 102.5         | 1.05x  |
| mtp K=2       | 118.6         | 112.4         | 1.06x  |
| mtp K=3       | 116.5         | 111.5         | 1.04x  |

Acceptance per position (fresh run; text differs from DP1 because GEMV
re-baselines MoE numerics): plain 1.000 tok/step at 12.00 ms; dfk3 1.918
tok/step (P1 0.555 / P2 0.253) at 16.51 ms; mtp1 1.708 (P1 0.708) at 15.83 ms;
mtp2 2.077 (P1 0.696 / P2 0.381) at 17.35 ms; mtp3 2.216 (P1 0.670 / P2 0.359 /
P3 0.187) at 18.83 ms.

Segment wins (GLM5_DECODE_PROFILE=3, see evidence/qwen4_decode_profile.md):
qsa_topk 2.360 → 0.206 ms/step; moe_routed 2.067 → 1.638 ms/step; plain mean
fwd 14.32 → 11.98 ms.

## DP2a gates (all PASS, current binary)

- **Losslessness (server)**: `tools/spec_losslessness_server.sh mtp2 k3` —
  PASS, byte-identical vs `--drafter none` (1173 bytes each).
- **Losslessness (sweep)**: all 15 sweep responses (5 modes × 3 reps)
  byte-identical text, md5 `88c9e96a…` (3265 chars).
- **Determinism (CLI)**: 3× 512-token RoPE-prompt generations byte-identical,
  md5 `7c104e94…` (new baseline; the old `305a77d4…` baseline is superseded by
  design — GEMV FP32 products differ from Marlin FP16 mma).
- **M4 transformers parity** (synth-qwen4, GEMV path): max abs 0.019131 @ N=5 /
  0.016154 @ N=8, both ≤ 2e-2 gate, argmax token 4715 on engine and HF sides.
- **Test suite**: `cargo test --release -p glm5-engine -p glm5-kernels` —
  64/64 pass (62 prior + `qwen4_moe_gemv` + `qwen4_qsa_topk_par`).
- **GLM**: no GLM code paths in the diff (qwen4-only files); GLM golden recipe
  not re-runnable on this single-GPU sm_120 host (no GLM checkpoint present) —
  covered by diff inspection + the untouched shared kernels.

## Verdict (DP2a)

- MTP K=2 remains the fastest mode (118.6 tok/s, 1.43x vs plain) and the
  recommended default drafter.
- Plain decode gained 1.23x (67.5 → 83.2) from the two segment fixes.
- **Honest remaining gap: plain 83.2 tok/s is short of the ≥100 tok/s target.**
  After DP2a the step is ~12.0 ms; dominators are now qsa_attn 2.73 ms,
  moe_routed 1.64 ms (still ~30x off the bandwidth floor — per-assignment
  launch/occupancy overhead, not weight streaming), gdn_proj 1.20 ms, lm_head
  0.90 ms, HC mix chains 1.78 ms. The basalt reference (plain 313 tok/s) would
  require roughly a 2.6x further step-time reduction — not reachable with the
  two DP2a levers alone; needs qsa_attn and moe_routed follow-ups (persistent/
  batched expert GEMV, QSA attention restructure).

## DP2b re-sweep (2026-12-13, grouped MoE GEMV + QSA decode attention restructure)

Full re-run after DP2b landed (23e670e grouped MoE GEMV + afd5a23 QSA decode
attention restructure; qwen4-only, GLM untouched): (1) the routed-expert GEMV
regrouped into tight per-(expert, tile) grids with unrolled K-group loops
(bitwise-identical outputs), and (2) the main-model QSA decode attention
switched to the warp-per-index kernel the MTP drafter already uses
(`glm5_qsa_attn_mtp`; parity <= 1e-2, bf16 rounding — output text
re-baselined by design). Same harness, same prompt, 3 reps per mode, r3
reported. Note: the first DP2b sweep attempt was interrupted during the mtp3
leg (stale pre-restructure files); mtp3 was re-run to completion with
`GLM5_SPEC_PROFILE=1` — its resp/wall/log files are from that completed run.

| mode          | tok/s (DP2b) | tok/s (DP2a) | delta  |
|---------------|--------------|--------------|--------|
| plain         | 116.7         | 83.2         | 1.40x  |
| dflash2 K=3   | 140.0         | 115.2         | 1.22x  |
| mtp K=1       | 131.4         | 107.2         | 1.23x  |
| mtp K=2       | 139.4         | 118.6         | 1.18x  |
| mtp K=3       | 128.9         | 116.5         | 1.11x  |

(r2 agreed with r3 within ~1%; means: plain 115.2, dfk3 138.6, mtp1 129.7,
mtp2 137.8, mtp3 127.4.)

Acceptance per position (fresh run; text re-baselined by the QSA attn
restructure): plain 1.000 tok/step at 8.55 ms; dfk3 1.966 tok/step
(P1 0.577 / P2 0.273 / P3 0.115) at 13.95 ms; mtp1 1.715 (P1 0.715) at
12.95 ms; mtp2 2.077 (P1 0.717 / P2 0.360) at 14.76 ms; mtp3 2.135
(P1 0.688 / P2 0.339 / P3 0.107) at 16.43 ms.

Segment wins (GLM5_DECODE_PROFILE=3, CLI, 127 steps — see
evidence/qwen4_decode_profile.md): qsa_attn 2.726 → 1.073 ms/step;
moe_routed 1.638 → 1.140 ms/step; plain mean fwd 11.98 → 8.55 ms.

## DP2b gates (all PASS, current binary afd5a23)

- **Losslessness (server)**: `tools/spec_losslessness_server.sh mtp2 k3` —
  PASS, byte-identical vs `--drafter none` (1348 bytes each).
- **Losslessness (sweep)**: all 15 sweep responses (5 modes × 3 reps)
  byte-identical text, md5 `aff369072f29` (3696 chars; re-baselined from
  `88c9e96a…`/3265 chars by the QSA attn restructure, by design).
- **Determinism (CLI)**: 3× 512-token RoPE-prompt generations byte-identical,
  md5 `e62d0498ca43` (new baseline; superseded by design — the restructured
  QSA attn kernel is not bitwise vs the legacy serial kernel).
- **Test suite**: 64/64 pass (`cargo test --release -p glm5-engine -p
  glm5-kernels`), reported by the DP2b implementer on this exact tree
  (afd5a23); not re-run in the closeout pass.
- **M4 transformers parity**: not re-run — the gate exercises a single-token
  forward (prefill/forward math), which afd5a23 does not touch (decode
  call-site-only swap), and torch/transformers are not available in this
  env. The DP2a result (max abs 0.019131 @ N=5 / 0.016154 @ N=8, both ≤ 2e-2)
  stands for the forward math.
- **GLM**: no GLM code paths in the diff (qwen4-only files); GLM golden
  recipe not re-runnable on this single-GPU sm_120 host (no GLM checkpoint
  present) — covered by diff inspection + the untouched shared kernels.

## Verdict (DP2b)

- **Target MET: plain 116.7 tok/s (r3; mean 115.2) ≥ the ≥110 tok/s target**
  — 1.40x over DP2a, 1.73x over DP1 (67.5).
- DFlash2 K=3 (140.0) and MTP K=2 (139.4) are now statistically tied for
  fastest; **MTP K=2 remains the recommended default drafter** (no separate
  drafter checkpoint dependency, same throughput within noise).
- **Honest remaining gap vs the basalt reference (plain 313 tok/s):** the
  step is now ~8.6 ms; dominators are attn_gdn group 2.05 ms (gdn_proj 1.20 +
  gdn_out 0.42 + gdn_core 0.35), moe group 2.17 ms (routed 1.14 + shared
  0.54 + router 0.37), HC mix chains 1.78 ms, lm_head 0.90 ms, qsa_attn
  1.07 ms. Reaching 313 tok/s (~3.2 ms/step) needs roughly another 2.6x
  step-time reduction — next levers: gdn_proj (1.20), HC chains (1.78),
  lm_head (0.90); moe_routed (1.14, still ~15x off its bandwidth floor)
  needs a persistent/batched-expert formulation.

## DP2c re-sweep (2026-12-13, gdn in-projection grouping default-ON)

DP2c built three env-gated kernel candidates (parity tests in
`crates/engine/tests/qwen4_dp2c_kernels.rs`): grouped GDN in-projections
(`glm5_qgdn_proj_grouped`, bit-identical per-row math), a fused HC mix chain
(`glm5_qhc_fused_down/up`), and a fast lm_head GEMV (`glm5_lm_head_fast`).
Gate outcomes: **gdn grouping LANDED (default ON, GLM5_GDN_PROJ_GROUP=0 opts
out); hc-fused and lm-head-fast FAILED their perf gates and stay opt-in OFF**
(hc fused is ~2x slower than the cuBLAS chain: 1.86 vs 0.89 ms/chain;
lm_head fast 0.911 vs 0.905 ms — see evidence/qwen4_decode_profile.md).

Sweep re-run with the landed default (gdn grouping ON, hc/head OFF), same
harness. All 15 responses byte-identical, md5 `aff369072f29` (3696 chars) —
UNCHANGED from DP2b, confirming end-to-end bitwise preservation.

| mode          | DP2b tok/s | DP2c tok/s (r3) | vs plain |
|---------------|-----------|-----------------|----------|
| plain         |  116.7    | 118.5           | 1.00x    |
| dflash2 K=3   |  140.0    | 141.6           | 1.19x    |
| mtp K=1       |  131.4    | 133.2           | 1.12x    |
| mtp K=2       |  139.4    | 141.4           | 1.19x    |
| mtp K=3       |  128.9    | 130.5           | 1.10x    |

(r2 agreed within ~1%: plain 118.5, dfk3 141.6, mtp1 133.2, mtp2 141.1,
mtp3 130.4. Plain mean fwd 8.55 -> 8.40 ms/step.)

Acceptance per position (all reps aggregated): dfk3 1.966 tok/step
(P1 0.577 / P2 0.273 / P3 0.115) at 13.78 ms; mtp1 1.715 (P1 0.715) at
12.76 ms; mtp2 2.077 (P1 0.717 / P2 0.360) at 14.55 ms; mtp3 2.135
(P1 0.688 / P2 0.339 / P3 0.107) at 16.22 ms — all within noise of DP2b,
as expected for a bitwise-identical change.

## DP2c gates (all PASS for the landed fix)

- **Byte-identity (CLI)**: 512-token temp-0 generate, new default (gdn
  grouping ON) vs all-fixes-off: BYTE-IDENTICAL (md5 `e1b674f9f500`). Note:
  the historical `e62d0498ca43` baseline prompt was not archived (only model
  output was kept), so a fresh fixed RoPE prompt establishes `e1b674f9f500`
  as the new CLI determinism reference; the grouped kernel is bitwise vs the
  4-launch path, so the old baseline remains valid for the old prompt.
- **Determinism (CLI, all fixes ON)**: 3x byte-identical,
  md5 `239a8a19ff1e` (differs from `e1b674f9f500` only because the opt-in
  hc-fused/lm-head paths re-baseline accumulation by design).
- **Losslessness (server)**: `tools/spec_losslessness_server.sh mtp2 k3` —
  PASS, byte-identical vs `--drafter none` (1348 bytes each).
- **Losslessness (sweep)**: all 15 responses byte-identical, md5
  `aff369072f29` — identical to DP2b.
- **Test suite**: 67/67 pass (`cargo test --release -p glm5-engine -p
  glm5-kernels`, all binaries; includes the 3 new qwen4_dp2c_kernels parity
  tests).
- **M4 transformers parity**: not re-run — the landed change is bitwise
  (same mma kernel bodies, one launch instead of four), so forward-math
  parity is unaffected; the DP2a result (max abs 0.019131 / 0.016154 <= 2e-2)
  stands.
- **GLM**: .cu diff purely additive (0 removed lines), qwen4-only kernels;
  no GLM call sites touched.

## Verdict (DP2c)

- **Target NOT met: plain 118.5 tok/s vs the >= 150 target.** The gdn
  grouping win is real but small (+1.5%); the two candidates aimed at the
  bigger segments (hc chains 1.78, lm_head 0.90) both LOST time vs cuBLAS
  and stay env-gated OFF. Honest accounting: hc-fused delivered +1.95 ms/step
  (target was -0.9..-1.2), lm-head-fast delivered +0.006 (target -0.3..-0.4).
- MTP K=2 (141.4) and DFlash2 K=3 (141.6) remain statistically tied;
  **MTP K=2 remains the recommended default drafter**.
- **Honest remaining gap vs the basalt reference (plain 313 tok/s):** step
  ~8.4 ms. The hc mix chain is cuBLAS-bound at this shape, not fusion-bound —
  beating it needs a fundamentally different formulation (e.g. fusing the
  chain into neighboring ops), and moe_routed (1.14 ms, ~15x off its
  bandwidth floor) remains the largest absolute headroom via a
  persistent/batched-expert kernel.

## DP3 re-sweep (2026-12-13, persistent fused MoE decode — GLM5_MOE_PERSIST=1, S==1 gate)

Commit 95c9541 lands the persistent fused MoE decode kernel
(`qwen4_moe_gemv_persist_kernel<4>`): ONE launch per MoE layer replacing the
GEMV path's three (gate_up, down, reduce), with a device-wide phase barrier
between gate/up and down and device-side counter self-reset (CUDA-graph-replay
safe). Opt-in `GLM5_MOE_PERSIST=1`, gated to S==1 decode steps only. Eager A/B
(GLM5_DECODE_PROFILE=3): moe_routed 1.133 → 0.797 ms/step (1.42x), total step
15.340 → 14.692 ms — see evidence/qwen4_decode_profile.md (DP3 section).

Sweep re-run with `GLM5_MOE_PERSIST=1` (S==1 gate active), same harness, 700-
token server completions, stable r2/r3 reps (r1 runs slow in every sweep —
warm-up):

| mode          | persist r2 | persist r3 | banked r2 | banked r3 |
|---------------|-----------:|-----------:|----------:|----------:|
| plain         | 122.6      | 123.5      | 118.8     | 118.7     |
| dflash2 K=3   | 141.6      | 141.6      | 142.1     | 142.1     |
| mtp K=1       | 132.7      | 132.7      | 133.1     | 133.4     |
| mtp K=2       | 141.3      | 141.4      | 141.7     | 141.5     |
| mtp K=3       | 130.3      | 130.2      | 129.7     | 130.3     |

Plain mean 122.2 vs banked 118.5 tok/s = **+3.1%**; drafter modes at banked
within noise (the win is plain-only because the gate restricts the kernel to
S==1 decode steps; verify batches S=3..4 keep the GEMV path).

### All-S<=8 regression measurement (motivated the S==1 gate)

With persist enabled for ALL S<=8 (including verify batches S=3..4), drafter
modes regressed: dfk3 ~131.1 tok/s (-7.4% vs 141.6), mtp2 ~137.7 (-2.6% vs
141.4), while plain still won (~122.4). The GEMV path already fills the GPU
at S>=2 and the persist kernel's grid barrier/handout overhead does not pay
there — hence the `s == 1` gate in `qwen4_forward.rs`. Do not re-try
persist-for-all-S.

### DP3 gates (flag ON)

- **Losslessness (server)**: `tools/spec_losslessness_server.sh mtp2 k3` —
  **FAILS flag-ON with the landed S==1 gate** (reproducible; re-verified at
  HEAD 2ea9114, 2026-12-13, with the default flip attempted AND with explicit
  `GLM5_MOE_PERSIST=1` — identical FAIL both ways; `GLM5_MOE_PERSIST=0`
  PASSES). The drafter leg's committed tokens are GEMV-verify-determined
  (1348 bytes on the gate prompt) while the no-drafter leg is persist-decode
  (1298 bytes) — an argmax flip between the two numerics baselines. The
  original PASS was measured BEFORE the S==1 gate was added (persist active
  for ALL S<=8, so both gate legs then used persist numerics and matched).
  What DOES hold flag-ON: CLI determinism 3x (`fbfd101d174604f8`), drafter
  responses byte-identical to the banked GEMV md5 `4c532a39f3d9` (the drafter
  path never touches the target MoE at S==1 — the MTP draft head is separate
  and verify runs S>=2 GEMV), plain-persist self-consistency
  (`1ca93c160351`), coherent output, kernel parity vs GEMV max_rel 9.8e-6
  with argmax agreement. Default-flip blocker: notes/qwen4/PERF_ROADMAP.md §4.
- **Losslessness (sweep)**: drafter responses byte-identical to the BANKED
  GEMV md5 `4c532a39f3d9` (committed tokens come from the target's GEMV
  verify pass); plain persist responses self-consistent at md5
  `1ca93c160351` (persist re-baselines MoE accumulation grouping by design).
- **Determinism (CLI)**: 3x 512-token temp-0 generations byte-identical,
  md5 `fbfd101d174604f8`.
- **Test suite**: 68/68 pass (67 banked + new `qwen4_moe_persist`: parity
  max_rel 9.814e-6, argmax 8/8, bitwise determinism, bitwise S-invariance
  S=1 vs S=8, NaN-sentinel clean).
- **M4 transformers parity**: NOT yet run for the persist path (numerics
  differ from GEMV) — required before flipping the default; default stays
  GEMV.

## =2 diagnostic sweep (2026-12-13, GLM5_MOE_PERSIST=2 — persist at ALL S<=8, in-server)

Diagnostic extension of the persist kernel: `GLM5_MOE_PERSIST=2` removes the S==1 gate and
runs the persistent fused MoE for every decode/verify batch S<=8, in-server (code state
commit 9ab5785). Same harness (`tools/k_sweep.sh`), 700-token server completions, r3:

| mode          | =2 tok/s | banked r3 | delta   |
|---------------|---------:|----------:|---------|
| plain         |  123.6   | 118.7     | +4.1%   |
| dflash2 K=3   |  132.6   | 142.1     | -6.7%   |
| mtp K=1       |  133.0   | 133.4     | flat    |
| mtp K=2       |  139.7   | 141.5     | -1.3%   |
| mtp K=3       |  131.4   | 130.3     | flat    |

- **Graph replay ruled out as the drafter-regression cause**: `GLM5_NO_GRAPH=1` eager sweep
  reproduces it (dfk3 132.3, mtp2 139.9) — the regression is the persist kernel itself at
  verify shapes S=3..4, not CUDA-graph capture.
- **verify_ms A/B** (`GLM5_SPEC_PROFILE=1`, mtp2, 256-token completion): persist=2
  verify_ms 11.36 vs GEMV 11.24 (+0.12 ms/step slower at S=3); draft_ms identical
  (2.66 vs 2.65) — the MTP draft head has no MoE, so the attribution is unambiguous.
- **KEY DISCOVERY — the losslessness arbiter HOLDS at =2**: all 15 sweep responses collapse
  to ONE md5 (`561d8404…`, 3492 chars). With persist active at all S<=8, plain decode and
  drafter verify share persist numerics, so the drafter-vs-plain byte-identity arbiter is
  satisfied naturally — unlike =1 (S==1 gate), where mixed persist/GEMV numerics break it
  (see DP3 gates above).
- **VERDICT: persist-everywhere is NO-GO in-server; the S==1 gate stays.** =2 is diagnostic
  only. Design space: =0 banked (arbiter green, plain +3-4% opt-in), =1 plain +3-4% but
  arbiter broken, =2 arbiter green but drafters slower (dfk3 -6.7%, mtp2 -1.3%).
- Tooling note: `GLM5_DECODE_PROFILE=3` (decodeprof3) is hard-gated to
  `s == 1 && !speculative_mode` (`qwen4_forward.rs` ~391/588/880/1194) — it emits NOTHING in
  speculative mode, so verify-shape attribution used `GLM5_SPEC_PROFILE` instead.

## DP5 int8 re-sweep (2026-12-14, int8 W8A16 GDN decode projections — GLM5_GDN_INT8=1)

Commit a7fb25d lands opt-in int8 W8A16 group-128 GDN decode projections
(`GLM5_GDN_INT8=1`, decode-only S<=8; prefill stays BF16 — dual format, +1 GB
VRAM when flagged, KV auto-sizing unaffected). Same harness, flag ON, r2/r3
(r1 warm-up):

| mode          | int8 r2 | int8 r3 | banked r2 | banked r3 |
|---------------|--------:|--------:|----------:|----------:|
| plain         | 127.5   | 127.7   | 118.8     | 118.7     |
| dflash2 K=3   | 143.5   | 143.5   | 142.1     | 142.1     |
| mtp K=1       | 138.0   | 138.0   | 133.1     | 133.4     |
| mtp K=2       | 145.0   | 145.3   | 141.7     | 141.5     |
| mtp K=3       | 135.5   | 135.6   | 129.7     | 130.3     |

Plain **+7.4%**; mtp2 145.3 is a **new best**. All 15 responses byte-identical,
single md5 `21feff5ebf56` — the losslessness arbiter HOLDS (whole-path change
like DP2a/b/c: plain decode and drafter verify share the int8 numerics).
Segment A/B, design, and gates: evidence/qwen4_decode_profile.md (DP5
section).

## HC int8 re-sweep (2026-12-14, int8 W8A16 HC mix chains — GLM5_HC_INT8=1)

Commit bf7fb5b lands opt-in int8 W8A16 group-128 HC mix chains
(`GLM5_HC_INT8=1`, decode/verify S<=8 only; prefill stays BF16 — dual format,
~+330 MiB). Same harness, flag ON, 3 reps (r1 warm-up):

| mode          | r1    | r2    | r3    | mean tok/s | mean step ms |
|---------------|------:|------:|------:|-----------:|-------------:|
| plain          | 122.2 | 127.2 | 127.2 | **125.5**  | 7.97         |
| dflash2 K=3   | 145.4 | 152.1 | 152.3 | 149.9       | 6.67         |
| mtp K=1       | 133.5 | 139.5 | 139.9 | 137.6       | 7.27         |
| mtp K=2       | 137.7 | 143.4 | 143.3 | 141.4       | 7.07         |
| mtp K=3       | 131.5 | 137.6 | 137.7 | 135.6       | 7.38         |

Plain **+5.9%** vs banked 118.5. Numerics changed by design (int8 HC chains
apply at ALL S<=8 — plain decode AND drafter verify share the int8 path), so
the arbiter check is byte-identity ACROSS modes/reps: all 15 responses collapse
to one md5 `2d20d4651eb064c1eeada40d7676827d`. Losslessness mtp2+k3 PASS
(byte-identical vs `--drafter none`, 1314 bytes). Raw artifacts:
evidence/mtp/sweep/hc_int8/. Segment A/B, design, and gates:
evidence/qwen4_decode_profile.md (DP5 phase 2 section).

## GDN+HC int8 re-sweep (2026-12-14, GLM5_GDN_INT8=1 GLM5_HC_INT8=1 — full DP5 stack)

Both int8 flags ON (the likely future default stack — DP5 int8 GDN projections
+ HC chains). Same harness, 3 reps (r1 warm-up):

| mode          | r1    | r2    | r3    | mean tok/s | mean step ms |
|---------------|------:|------:|------:|-----------:|-------------:|
| plain          | 132.6 | 136.7 | 137.0 | **135.4**  | 7.39         |
| dflash2 K=3   | 144.1 | 151.0 | 151.2 | 148.8       | 6.72         |
| mtp K=1       | 139.0 | 145.1 | 144.7 | 142.9       | 7.00         |
| mtp K=2       | 144.1 | 148.3 | 148.3 | **146.9**   | 6.81         |
| mtp K=3       | 135.8 | 139.8 | 140.2 | 138.6       | 7.22         |

Plain **+14.3%** vs banked 118.5; mtp2 **146.9 is a NEW CAMPAIGN BEST** (prev
145.2, GDN-int8 only). All 15 responses collapse to one md5
`98880f57b673ce4682582a33f320ccb0`. Losslessness mtp2+k3 PASS (1217 bytes).
VRAM: +0.96 GiB fixed vs HC-only (int8 GDN copies); no OOM at 0.95 util. Raw
artifacts: evidence/mtp/sweep/hc_gdn_int8/. Status: gate-clean opt-in banked
win; default flip for both flags pending soak period + separate commit.
