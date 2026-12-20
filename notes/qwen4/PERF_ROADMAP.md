# qwen4 decode-perf roadmap — next-session brief

Self-contained handoff for the next decode-perf session on qwen4-35b-a3b (RTX 5090, `sm_120`).
Everything here is measured on this host; no re-derivation needed. Companion docs:
[evidence/mtp/sweep/SUMMARY.md](../../evidence/mtp/sweep/SUMMARY.md) (per-stage sweep history),
[evidence/qwen4_decode_profile.md](../../evidence/qwen4_decode_profile.md) (segment profiles),
[evidence/STATUS.md](../../evidence/STATUS.md) (banked state).

## 1. Current banked state (DP2c final, 2026-12-13)

Decode-perf campaign result (700-token server completions, temp 0, `tools/k_sweep.sh`, r3):

| mode | tok/s | vs plain | mean step ms |
|---|---:|---:|---:|
| plain (`--drafter none`) | 118.5 | 1.00x | 8.40 (fwd) |
| dflash2 K=3 | 141.6 | 1.19x | 13.78 |
| mtp K=1 | 133.2 | 1.12x | 12.76 |
| **mtp K=2 — recommended default** | **141.4** | **1.19x** | 14.55 |
| mtp K=3 | 130.5 | 1.10x | 16.22 |

Campaign trajectory: plain **67.5 → 83.2 (DP2a) → 116.7 (DP2b) → 118.5 (DP2c) = 1.76x**;
step time **14.3 → 8.40 ms**. MTP K=2 and DFlash2 K=3 are statistically tied; MTP K=2 stays
the recommended default (no separate drafter checkpoint dependency).

Determinism / byte-identity md5 baselines (temp 0):

- `126fa567843a` — **CLI determinism reference (DP4 era, 2026-12-14), fully archived**:
  `./target/release/breadgin generate --model-dir ./models/Qwen4-35B-A3B-GPTQ-Int4
  --no-vision --prompt "In rotary position embeddings (RoPE), the rotation applied to
  head-dimension pair (2i, 2i+1) at position m uses angle theta_i = base^(-2i/d). Explain
  precisely why the attention score between positions m and n depends only on m - n, deriving
  it from the complex-exponential form of the query and key rotations. Then explain one
  practical consequence for position interpolation when extending context length."
  --max-tokens 512 --temperature 0`, md5 over stdout. Verified 3x identical, and proven
  unchanged by the DP4 GDN fusion (git-stash A/B). (Historical: the DP2c-era reference
  `e1b674f9f500` is NOT reproducible — its exact recipe was not archived, like
  `e62d0498ca43` before it.) Cross-check: the GEMV default path shows no drift between DP2c
  and DP4 — the `BREADGIN_MOE_GEMV=1` persist spot-check's mtp2 response md5 `aff369072f29`
  equals the banked GEMV sweep md5.
- `ced691621090` — CLI determinism reference on the **int8 GDN path** (`BREADGIN_GDN_INT8=1`,
  DP5 era, 2026-12-14), verified 3x identical. Flag-gated: the default path (flag unset)
  reference remains `126fa567843a` — unchanged by the int8 kernels (decode-only, opt-in).
- `0abbd308918e` — CLI determinism on the **HC-int8 path** (`BREADGIN_HC_INT8=1`, DP5 phase 2
  era, 2026-12-14), full md5 `0abbd308918e6f43693afd77b041c881`, verified 3x and re-verified
  after the comment-only/header-dedup edits (clean rebuild check). Flag-gated: the default
  path (flag unset) reference remains `126fa567843a` — unchanged, verified post-edit.
- `796c2918821c` — CLI determinism on the **GDN+HC int8 stack** (`BREADGIN_GDN_INT8=1
  BREADGIN_HC_INT8=1`, DP5 phase 2, 2026-12-14), full md5 `796c2918821cb1f971d59516f9187c1c`
  (new baseline). Recipe: same archived RoPE prompt as above, both flags exported,
  `--max-tokens 512 --temperature 0`.
- `239a8a19ff1e` — CLI determinism with ALL fixes ON (incl. opt-in hc-fused/lm-head; differs
  from `e1b674f9f500` only because those opt-in paths re-baseline accumulation by design).
- `aff369072f29` — server sweep byte-identity: all 15 responses (5 modes × 3 reps)
  byte-identical, unchanged from DP2b (gdn grouping is bitwise end-to-end).

Honest gap: the DP2c session target (plain ≥ 150 tok/s) was NOT met; the basalt reference
(plain 313 tok/s, same model + GPU — see `/home/chleba/Documents/basalt-git/docs/models/qwen4-35b-a3b.md`,
Speed section) needs roughly another 2.6x step-time reduction (~3.2 ms/step).

## 2. Measured step segments (plain, 8.40 ms/step, `BREADGIN_DECODE_PROFILE=3`)

| segment | ms/step | note |
|---|---:|---|
| attn_gdn group | 1.92 | gdn_proj 1.06 + gdn_out ~0.42 + gdn_core ~0.35; recurrence itself unexamined |
| moe total | ~2.14 | routed 1.14 + shared ~0.54 + router ~0.37 |
| HC mix chains | 1.78 | cuBLAS-bound at 8192×2048; standalone fusion FAILED (below) |
| qsa_attn | 1.03 | warp-per-index kernel (DP2b win) |
| lm_head | 0.90 | sinv mma; already at bandwidth floor |

## 3. What worked (banked kernel wins)

| kernel | before | after | how | numerics |
|---|---:|---:|---|---|
| qsa_topk | 2.360 ms | 0.206 ms | parallel stable rank-count at decode S==1 (DP2a) | bitwise selection |
| qsa_attn | 2.726 ms | 1.073 ms | warp-per-index kernel, chunks of 8, one barrier/chunk (DP2b) | parity ≤ 1e-2 (bf16 rounding), re-baselined |
| moe_routed | 2.067 ms | 1.140 ms | dequant-in-register GEMV for S≤8, then tight per-(expert,tile) grouped grids (DP2a/b) | accumulation order changed, re-baselined |
| gdn_proj | 1.200 ms | 1.056 ms | four GDN in-projection GEMMs as ONE grouped launch for S≤8 (DP2c) | bitwise per-row |
| doorbell decode loop | — | — | mapped pinned {seq,token,eos} publish instead of per-step sync/D2H (DP1) | structural; throughput-neutral at batch 1, wins at concurrency |

## 4. What FAILED (do not retry standalone — measured evidence)

- **HC mix chain standalone fusion** (`BREADGIN_HC_FUSED=1`, `breadgin_qhc_fused_down/up`):
  custom GEMV **1.86 ms vs the cuBLAS chain 0.89 ms** at 8192×2048 (~2x SLOWER). The chain is
  cuBLAS-bound at this shape, not fusion-bound. Any future attempt must fuse into
  NEIGHBORING projection epilogues/prologues, not replace the chain with a standalone kernel.
- **Fast lm_head GEMV** (`BREADGIN_HEAD_FAST=1`, `breadgin_lm_head_fast`): **0.911 vs 0.905 ms** —
  no win; the existing sinv-mma lm_head is already at the bandwidth floor. Dead end unless
  the surrounding sampling/epilogue changes.
- **Persistent MoE for ALL S<=8** (i.e. `BREADGIN_MOE_PERSIST` without its S==1 gate): drafter
  modes REGRESSED — dfk3 ~131.1 tok/s (-7.4% vs 141.6), mtp2 ~137.7 (-2.6% vs 141.4) —
  while plain still won (~122.4). The GEMV path already fills the GPU at S>=2 (verify
  batches S=3..4 included) and the persist kernel's grid barrier/handout overhead does not
  pay there. The landed kernel is therefore gated to S==1 decode steps only
  (`qwen4_forward.rs`). Do NOT re-try persist-for-all-S.
- **Persist-MoE for ALL S<=8, in-server (=2 diagnostic sweep, 2026-12-13, commit 9ab5785)**:
  `BREADGIN_MOE_PERSIST=2` (persist at every S<=8, in-server) is **NO-GO** — dfk3 132.6 tok/s
  (-6.7% vs banked 142.1), mtp2 139.7 (-1.3% vs 141.5), despite the production-shape bench's
  cold-rotation win at every S (see evidence/qwen4_decode_profile.md DP3b — harness artifact:
  back-to-back same-kernel calls keep memory warmer than the real interleaved pipeline).
  Graph replay ruled out (`BREADGIN_NO_GRAPH=1` eager sweep reproduces: dfk3 132.3, mtp2 139.9);
  verify_ms A/B attributes +0.12 ms/step at S=3 to the persist kernel itself (draft_ms
  identical — the MTP draft head has no MoE). NOTE: at =2 the losslessness arbiter HOLDS
  (all 15 sweep responses collapse to one md5, `561d8404…` — plain and verify share persist
  numerics), unlike =1 where mixed persist/GEMV numerics break it — relevant to any future
  default-flip discussion: =2 restores the arbiter naturally but costs drafter perf.
  Sweep table: evidence/mtp/sweep/SUMMARY.md (=2 section). Do NOT re-try persist-for-all-S
  in-server.
- **Persist-MoE DEFAULT flip (S==1-only)** (`BREADGIN_MOE_PERSIST=1` as default):
  attempted 2026-12-13, reverted before commit — nothing landed. Breaks the
  campaign's losslessness arbiter STRUCTURALLY: an S==1-only persist default
  permanently splits plain-decode numerics (persist) from verify numerics
  (GEMV at S=3..4), so the arbiter "with-drafter vs no-drafter byte-identical
  at temp 0" cannot hold under the default — unlike prior whole-path
  re-baselines (GEMV, QSA-attn) which changed plain and verify together. The
  mtp2+k3 gate FAILS reproducibly with the default or explicit
  `BREADGIN_MOE_PERSIST=1` (drafter leg GEMV-verify 1348 bytes vs no-drafter
  persist-decode 1298 bytes on the gate prompt — argmax flip between the two
  numerics baselines); `BREADGIN_MOE_PERSIST=0` passes. Options for a future
  session: (a) keep the GEMV default (current state: arbiter green, +3.1%
  plain available opt-in only); (b) persist for ALL S<=8 (measured drafter
  regression — entry above; rejected); (c) accept split numerics + redefine
  the losslessness gate (e.g. compare the drafter leg against a GEMV-pinned
  plain reference, or pin `BREADGIN_MOE_PERSIST=0` in the gate's baseline leg) —
  a design-level decision, not a re-baseline; requires gate rework + pinning
  `BREADGIN_MOE_PERSIST=0` inside `crates/engine/tests/qwen4_layer_trace.rs`'s
  `chain_vs_block` test (it asserts bitwise chain S==1 vs block S==2
  row-exactness, broken by design by an S==1-only persist default; verified:
  passes with the pin, fails without) + docs rework. Evidence corrections:
  evidence/qwen4_decode_profile.md and evidence/mtp/sweep/SUMMARY.md (DP3
  sections).

Both stay in the tree as opt-in env-gated paths with parity tests
(`crates/engine/tests/qwen4_dp2c_kernels.rs`); they are OFF by default.

## 5. Ranked next-stage levers

1. **moe_routed persistent/batched-expert kernel** — 1.14 ms, **~15x off its bandwidth
   floor**, the largest absolute headroom. **IMPLEMENTED (DP3, 2026-12-13) — banked as an
   opt-in**: commit 95c9541 lands `qwen4_moe_gemv_persist_kernel<4>`
   (`BREADGIN_MOE_PERSIST=1`, S==1 decode only) — ONE launch per MoE layer replacing the GEMV
   path's three (gate_up, down, reduce). Eager A/B: moe_routed 1.133 → 0.797 ms/step
   (1.42x), total step 15.340 → 14.692 ms; graph-mode sweep plain mean 118.5 → 122.2 tok/s
   (+3.1%). Default stays GEMV pending M4 transformers parity (persist re-baselines
   accumulation grouping). Full A/B + lessons: [evidence/qwen4_decode_profile.md](../../evidence/qwen4_decode_profile.md)
   (DP3 section); sweep table: [evidence/mtp/sweep/SUMMARY.md](../../evidence/mtp/sweep/SUMMARY.md)
   (DP3 re-sweep). Remaining headroom in the landed kernel: down phase ~400 GB/s effective
   (latency-bound, 2 MB/layer) + ~2.5 µs grid barrier — larger per-warp down tiles/ILP,
   cp.async inter reads, cheaper barrier. 16-row down items landed 2026-12-13 (9ab5785):
   strictly-better code, bitwise-identical, but in-server NEUTRAL (moe_routed 0.792 vs
   0.797 ms — real-pipeline memory state dominates; bench-only win). Persist S==1 banked at
   0.79 ms; remaining down-phase headroom requires real-pipeline-faithful tuning (the
   production-shape bench alone is no longer sufficient — its cold-rotation L2 artifact
   flips the sign vs in-server, see evidence/qwen4_decode_profile.md DP3b). Reference
   implementation (basalt):
   `/home/chleba/Documents/basalt-git/src/models/qwen4exp/kernels/dec_moe_kernels.cuh` —
   `dm_route` plans ALL groups up front + grouped MMA streaming weights through shared
   memory, with fixed-order deterministic tree reductions (deterministic, unlike GLM's
   atomic MoE kernel).
2. **HC chains (1.78 ms)** — fuse into NEIGHBORING projection epilogues/prologues.
   Standalone fusion FAILED (section 4) — do not repeat it.
3. **attn_gdn (~1.76 ms after DP4)** — **bitwise-safe pool mostly EXHAUSTED (DP4,
   2026-12-14, commit 53b13eb)**: the fused GDN decode core landed (6 → 2 launches/layer,
   gdn_core 0.35 → 0.297 ms/step, -15%, bitwise — md5 `126fa567843a` unchanged via stash
   A/B), and corrected bandwidth arithmetic shows gdn_proj at ~1.45 TB/s (~85% of peak) —
   NEAR FLOOR, little bitwise-safe headroom; gdn_core is latency/launch-bound (~435 GB/s on
   ~4.3 MB) with the remainder in the recurrent kernel's serial structure. Deeper
   restructuring (basalt-style persistent mid-chain kernel fusing proj+recurrence+out with
   TMA state staging, PDL) breaks the bitwise contract. **The REAL remaining GDN lever is
   int8 projections (lever 4)**: basalt uses int8 rows + fp32 scales for qkv/z/out
   (~32.8 MiB/layer vs our ~67.4 MB BF16 — half the bytes); our GDN proj+out = 1.47 ms/step
   at ~1.35 TB/s avg → int8 floor ~0.73 ms, **save ~0.7 ms/step**. Full evidence:
   [evidence/qwen4_decode_profile.md](../../evidence/qwen4_decode_profile.md) (DP4 section).
4. **int8 dense projections** — **GDN phase 1 LANDED (DP5, 2026-12-14, commit a7fb25d)**:
   `BREADGIN_GDN_INT8=1` (opt-in, decode-only S<=8; prefill stays BF16) — int8 W8A16 group-128
   weights (bf16 scales, ~4x finer than basalt's per-row), load-time GPU quantization
   (`breadgin_qgdn_quant_i8`), in-register int8->bf16 dequant on the mma path
   (`q4_mma_splitk_rows_i8`), split-K out_proj (`q4_gdn_out_i8_splitk_kernel`). Eager A/B:
   gdn_proj 1.048 → 0.605 ms (-42%), gdn_out 0.424 → 0.300 ms (-29%), combined **-0.57
   ms/step**; sweep plain +7.4% (127.7 vs 118.7 tok/s), mtp2 145.3 (**new best**). Gates:
   74 tests pass (5 new in `crates/engine/tests/qwen4_gdn_int8.rs`, CPU-ref max_rel 0.0);
   losslessness mtp2+k3 PASS; int8-path determinism md5 `ced691621090` (default
   `126fa567843a` unchanged). Remaining: (a) **HC chains** (hc_ffn/hc_attn, 1.78 ms/step
   BF16 GEMV pool at 8192×2048 — same int8 mma primitives, estimated ~+0.8-0.9 ms/step
   additional); (b) **format unification** (drop BF16 copies / int8 prefill to reclaim the
   +1 GB dual-format VRAM; KV auto-sizing unaffected — absorbed by the 16384-token cap);
   (c) **default-flip decision** after a soak period. Full evidence:
   [evidence/qwen4_decode_profile.md](../../evidence/qwen4_decode_profile.md) (DP5
   section); sweep table: [evidence/mtp/sweep/SUMMARY.md](../../evidence/mtp/sweep/SUMMARY.md)
   (DP5 section).

   **Phase 2 — HC chains LANDED (DP5 phase 2, 2026-12-14, commit bf7fb5b)**:
   `BREADGIN_HC_INT8=1` (opt-in, decode/verify S<=8 only, prefill BF16) — int8 W8A16 group-128
   mix_down [256,8192] / mix_up [8192,256] / padded block_inject [16,8192] (bf16 scales,
   dual format ~+330 MiB; hc_norm stays BF16). Decode chain 4 launches vs BF16's 7
   (down+inj fused split-K with branch RMS norm + silu/sigmoid2 epilogues, int8-mma up with
   fused sigmoid, wide-grid mix_mean_norm). Eager A/B: hc_attn 0.888 → 0.623, hc_ffn 0.882
   → 0.624, combined **1.770 → 1.247 ms/step (-29.5%)**; eager end-to-end 108.10 → 114.75
   tok/s (+6.2%). Server gates: losslessness mtp2+k3 PASS; sweep plain 125.5 tok/s (+5.9%
   vs banked 118.5). **Config (b) stack** (`BREADGIN_GDN_INT8=1 BREADGIN_HC_INT8=1`): plain
   **135.4 tok/s (+14.3% vs banked 118.5)**, mtp2 **146.9 — NEW CAMPAIGN BEST** (prev
   145.2); losslessness mtp2+k3 PASS. Full evidence:
   [evidence/qwen4_decode_profile.md](../../evidence/qwen4_decode_profile.md) (DP5 phase 2
   section); sweep tables: [evidence/mtp/sweep/SUMMARY.md](../../evidence/mtp/sweep/SUMMARY.md)
   (HC int8 + GDN+HC sections). Remaining: (a) **format unification** (drop BF16 copies /
   int8 prefill to reclaim the dual-format VRAM; KV auto-sizing unaffected — absorbed by
   the 16384-token cap); (b) **default-flip decision** after a soak period (both int8
   flags).
5. **NVFP4 experts** — basalt's actual expert format (E2M1 + UE4M3/16,
   `/home/chleba/Documents/basalt-git/...nvfp4_grouped_mma.cuh`); a quant-format campaign of
   its own, not a kernel tweak.
6. **int8 KV cache** — halves QSA/GDN KV bandwidth; parity-gated.

Basalt reference point: plain **313 tok/s** on the same model + GPU
(`/home/chleba/Documents/basalt-git/docs/models/qwen4-35b-a3b.md`, Speed section).

## 6. Gates recipe (any perf change)

1. `cargo test --release -p breadgin-engine -p breadgin-kernels` — 68 tests (incl. 3 DP2c kernel
   parity tests + `qwen4_moe_persist`; the two `qwen4_layer_trace` full-checkpoint tests
   are VRAM-mutex-serialized).
2. `tools/spec_losslessness_server.sh mtp2 k3` — server-path byte-identity vs `--drafter none`.
3. `tools/k_sweep.sh` — 5 modes × 3 reps; all 15 responses must be byte-identical unless
   numerics changed by design (then re-baseline + record the new md5).
4. `BREADGIN_DECODE_PROFILE=3` segment profile — confirm the targeted segment moved and nothing
   else regressed (see `evidence/qwen4_decode_profile.md`).
5. Determinism 3× (CLI 512-token RoPE prompt, temp 0) — compare against `126fa567843a`
   (recipe archived in §1; the pre-DP4 reference `e1b674f9f500` is not reproducible)
   (default flags) or re-baseline if numerics changed.
6. M4 transformers parity ≤ 2e-2 if numerics change — `tools/convert_m4.py` +
   `/tmp/m4venv` recipe in [M4_TRANSFORMERS_PARITY.md](M4_TRANSFORMERS_PARITY.md).
7. GLM isolation: qwen4-only diffs (grep the .cu diff for GLM call sites; GLM golden recipe
   is not re-runnable on this single-GPU sm_120 host).

## 7. Env-flag inventory (qwen4 decode)

Default-ON (opt OUT with `=0`):

- `BREADGIN_MOE_GEMV` — routed-expert dequant-in-register GEMV for decode/verify S≤8 (Marlin
  stays for prefill).
- `BREADGIN_QSA_TOPK_PAR` — parallel stable rank-count QSA indexer topk at decode S==1.
- `BREADGIN_QSA_ATTN_FAST` — warp-per-index QSA decode attention.
- `BREADGIN_GDN_PROJ_GROUP` — four GDN in-projection GEMMs as one grouped launch (S≤8, bitwise).

Opt-in (default OFF — FAILED perf gates, do not enable for perf):

- `BREADGIN_HC_FUSED=1` — fused HC mix chain (1.86 vs 0.89 ms cuBLAS at 8192×2048).
- `BREADGIN_HEAD_FAST=1` — fast lm_head GEMV (0.911 vs 0.905 ms).

Opt-in (default OFF — banked win, pending default-flip):

- `BREADGIN_MOE_PERSIST=1` — persistent fused MoE decode kernel
  (`qwen4_moe_gemv_persist_kernel<4>`, one launch per MoE layer), gated to S==1 decode
  steps ONLY. moe_routed 1.133 → 0.797 ms/step eager (1.42x); plain sweep mean 118.5 →
  122.2 tok/s (+3.1%). Do NOT enable for S>=2 (drafter modes regress — see section 4).
  Default stays GEMV pending M4 transformers parity (persist re-baselines accumulation
  grouping by design).
- `BREADGIN_HC_INT8=1` — int8 W8A16 group-128 HC mix chains (mix_down/mix_up/block_inject
  quantized at load, dual format ~+330 MiB; hc_norm stays BF16); decode chain 4 launches
  vs BF16's 7. hc_attn+hc_ffn 1.770 → 1.247 ms/step eager (-29.5%); sweep plain 125.5
  tok/s (+5.9%); with `BREADGIN_GDN_INT8=1` the stack plain 135.4 (+14.3%), mtp2 146.9 (new
  best). Decode/verify S<=8 only, prefill BF16. Default OFF pending soak period +
  separate default-flip commit (same status as `BREADGIN_GDN_INT8`).

Diagnostics: `BREADGIN_DECODE_PROFILE` (=2 CUDA events, =3 fine-grained phase accumulator),
`BREADGIN_SPEC_PROFILE`, `BREADGIN_MTP_PROFILE`, `BREADGIN_NO_GRAPH`, `BREADGIN_SPEC_REJECT_ALL` (debug
forced-reject), `BREADGIN_DFLASH2_K` (force draft K).
