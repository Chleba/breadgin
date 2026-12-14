# NEXT SESSION — handoff prompt

> Point a new session at this file (say: "read NEXT_SESSION.md and continue").
> Companion doc: `notes/qwen4/PERF_ROADMAP.md` (the self-contained technical brief —
> md5 baselines, segment tables, ranked levers, gates recipe). This file is the mission briefing.

---

Work in /home/chleba/Documents/glm5.3-flash-sm80 — a native Rust+CUDA LLM inference engine
(zero Python). Active workstream: the qwen4-35b-a3b decode-perf campaign on an RTX 5090
(sm_120, single GPU). Read AGENTS.md first, then notes/qwen4/PERF_ROADMAP.md.

CONTEXT (HEAD 7c4fab1, tree clean):
- Banked default: plain 118.5 tok/s (8.40 ms/step graph-mode). Campaign trajectory:
  67.5 -> 118.5 (DP2a-c kernel campaign) -> opt-in stack below.
- Opt-in wins (env-gated, default OFF — default-path md5s untouched):
  - `GLM5_MOE_PERSIST=1` — persistent fused MoE decode, S==1 only: moe_routed 1.13 -> 0.79 ms,
    plain +3.1% (122.2). CAUTION: at =1 the losslessness arbiter BREAKS (split numerics:
    plain=persist, verify=GEMV); at =2 (all S<=8, diagnostic) the arbiter HOLDS (all 15 sweep
    responses one md5) but drafters regress (dfk3 -6.7%). Default flip BLOCKED — full analysis
    in PERF_ROADMAP §4; option (c) = redefine the gate, a USER decision, do not take it
    unilaterally.
  - `GLM5_GDN_INT8=1` — int8 W8A16 group-128 GDN decode projections (DP5): gdn_proj -42%,
    gdn_out -29% (-0.57 ms/step), plain +7.4% (127.6), mtp2 145.2 (best). Arbiter HOLDS
    (whole-path change, like DP2a/b/c). Default flip is GATE-CLEAN when a soak period passes.
- Banked bitwise milestones: DP4 fused GDN decode core (6->2 launches, gdn_core -15%,
  bitwise-proven via stash A/B).

THIS SESSION'S KEY FINDINGS (do not re-derive — all documented):
- The M4 decode-step parity gate is UNUSABLE for ANY path: the HF reference is
  self-inconsistent on 4715-terminated/length-1 synth sequences (full-vs-cached 1.051 apart,
  position-0 causality violation 1.418). Prefill parity (N=5/8, <=2e-2) remains valid.
  See notes/qwen4/M4_TRANSFORMERS_PARITY.md.
- Determinism references (recipes ARCHIVED in PERF_ROADMAP §1): default path `126fa567843a`,
  int8 path `ced691621090`. The pre-DP4 reference e1b674f9f500 is NOT reproducible (recipe
  was never archived — the lesson: always archive the full prompt+command with a new md5).
- Standalone benches MUST cold-rotate expert ids AND be confirmed in-server: the L2 artifact
  once INVERTED a ranking (persist looked like a win at S>=3 cold, lost in-server). See
  evidence/qwen4_decode_profile.md DP3b.
- `GLM5_DECODE_PROFILE=3` is hard-gated s==1 && !speculative_mode — verify-shape attribution
  uses `GLM5_SPEC_PROFILE=1` verify_ms instead (draft head has no MoE -> unambiguous).
- gdn_proj is at ~1.45 TB/s (near the DRAM floor) — the bitwise-safe GDN pool is exhausted.
  The mma path (1.45 TB/s) is 2x more bandwidth-efficient than scalar GEMV forms (~600-740
  GB/s) — int8 weights must ride the mma path with in-register dequant, NOT a GEMV.

THIS SESSION'S GOAL: continue down PERF_ROADMAP §5. Start with lever 4 phase 2:
**int8 for the HC chains** (hc_ffn ~0.89 + hc_attn ~0.88 ms/step, BF16 GEMVs at 8192x2048,
cuBLAS-bound near floor) — the DP5 machinery (glm5_qgdn_quant_i8 quant kernel + int8 mma
variant + split-K pattern) applies directly; estimated ~+0.8-0.9 ms/step. Standalone HC
fusion is a MEASURED FAILURE (PERF_ROADMAP §4) — do not retry it; int8-weight conversion is
the play. Then:
1. Flag-composition check: `GLM5_MOE_PERSIST=1` + `GLM5_GDN_INT8=1` together (different
   segments — moe_routed vs gdn proj/out; expect plain ~130-133). k_sweep + losslessness
   with both flags; document the combined md5.
2. Default-flip decisions: GDN_INT8 flip is gate-clean (soak, then flip in a SEPARATE commit
   per the campaign rule); persist flip stays blocked unless the user picks option (c).
3. Then lever 5 (NVFP4 experts — basalt's format, a quant campaign of its own) and
   lever 6 (int8 KV) — scope before implementing.

HARD RULES:
- Build: CUDA_ARCH=sm_120 CUDA_HOME=/opt/cuda cargo build --release -j 6 (ALWAYS both vars).
  After any git checkout: touch cuda/glm5_kernels.cu crates/kernels/src/lib.rs (stale-binary
  trap — it cost a full day once). NOTE: `cargo test` does NOT rebuild the server bin — run
  `cargo build --release -j 6 --bin glm53f-sm80` before any in-server check.
- No GLM behavior change: kernels/paths are qwen4-only (additive diffs); GLM golden intact.
- Losslessness is the arbiter: with-drafter vs no-drafter byte-identical at temp 0. A PASS is
  only valid in the configuration measured — re-run after ANY gate-semantics change (the DP3
  lesson: an evidence claim had to be corrected in 3511e98 because of exactly this).
- Gates per change: cargo test --release -p glm5-engine -p glm5-kernels (74 tests);
  tools/spec_losslessness_server.sh mtp2 k3; tools/k_sweep.sh (5 modes x 3 reps, 15 responses
  byte-identical unless numerics changed by design -> re-baseline + archive the recipe);
  GLM5_DECODE_PROFILE=3 segment profile; determinism 3x; M4 prefill parity <=2e-2 if prefill
  numerics change (recipe in notes/qwen4/M4_TRANSFORMERS_PARITY.md; /tmp/m4venv exists).
- Numerics changes allowed but must be re-baselined + documented; env-gate new kernels until
  gates pass, then flip default in a separate commit.
- Commit per green milestone; keep evidence docs updated (evidence/qwen4_decode_profile.md,
  evidence/mtp/sweep/SUMMARY.md, notes/qwen4/PERF_ROADMAP.md).
- Models: ./models/Qwen4-35B-A3B-GPTQ-Int4; drafter ./models/Qwen4-35B-A3B-Dflash2.
  Serve/generate with --no-vision.
- Working pattern that works: delegate implementation to workers, validate independently
  (validators caught a half-coverage bug + a test-masking bug this campaign); when a pass
  stalls/loops/hits its ceiling, RESUME from on-disk state — never restart (worked 3x).

GOTCHAS LEARNED THIS SESSION (new):
- NEVER run two GPU-heavy commands in parallel: each model load takes ~22 GiB on a 32 GB
  card — concurrent loads OOM-contend (empty-output md5 d41d8cd98f00 = silent failure;
  false gate failures). Sequential GPU work only.
- tools/k_sweep.sh hardcodes OUT=evidence/mtp/sweep — for diagnostic sweeps, copy it with
  OUT redirected to /tmp (don't churn evidence artifacts).
- The int8 quantization is at MODEL LOAD time (GLM5_GDN_INT8 must be set before load) and
  stores DUAL format (+1 GB VRAM) — verified free in practice (KV auto-size is cap-bound at
  16384x4 slots with and without the flag).
- TEMP diagnostics left in the tree on purpose: ctr[200..203] phase instrumentation in
  qwen4_moe_gemv_persist_kernel (remove when the MoE campaign concludes);
  GLM5_MOE_PERSIST=2 diagnostic mode (all-S<=8; keep, it's the arbiter-holding configuration).

FIRST STEPS: (1) read AGENTS.md + notes/qwen4/PERF_ROADMAP.md (§1 md5s, §4 failed list,
§5 ranked levers, §6 gates recipe); (2) verify build + banked state (k_sweep default: plain
~118.5; GLM5_GDN_INT8=1: plain ~127.6, mtp2 ~145.2); (3) HC-chain segment baseline
(GLM5_DECODE_PROFILE=3: hc_ffn ~0.89, hc_attn ~0.88 ms/step); (4) implement HC int8
(quantize hc mix weights at load, int8 mma GEMV behind GLM5_HC_INT8=1, gates, A/B).
