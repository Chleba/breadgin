# NEXT SESSION — handoff prompt

> Paste-read this file at the start of a new session (say: "read NEXT_SESSION.md and continue").
> Companion doc: `notes/qwen4/PERF_ROADMAP.md` (the self-contained technical brief — segment
> tables, md5 baselines, ranked levers, gates recipe). This file is the mission briefing.

---

Work in /home/chleba/Documents/glm5.3-flash-sm80 — a native Rust+CUDA LLM inference engine
(zero Python). Two model families: GLM-5.3-Flash (sm_80, 4×CMP 170HX rig) and Qwen4-35B-A3B
(sm_120, RTX 5090 — the active workstream). Read AGENTS.md first, then
notes/qwen4/PERF_ROADMAP.md — it is the self-contained brief for this session.

CONTEXT: The qwen4 integration is complete and banked (HEAD b31dbc3, tree clean): lossless
speculative decoding with two drafters (MTP K=2 recommended: 141.4 tok/s; DFlash2 K=3: 141.6),
plain decode 118.5 tok/s after a kernel-perf campaign (was 67.5; step 14.3→8.40 ms).
Reference engine basalt (/home/chleba/Documents/basalt-git) does 313 tok/s plain on the same
model+GPU — remaining gap 2.64×.

THIS SESSION'S GOAL: continue the decode-perf campaign. Start with PERF_ROADMAP.md §5 lever 1:
the moe_routed persistent/batched-expert kernel (currently 1.14 ms/step, ~15× off the bandwidth
floor; 320 tiny per-expert GEMV launches per step = 40 layers × 8 experts). Basalt's reference:
src/models/qwen4exp/kernels/dec_moe_kernels.cuh (dm_route plans all groups + grouped MMA
streaming weights through shared memory, fixed-order deterministic tree reductions). Then
continue down the roadmap's ranked levers. DO NOT retry the measured failures: standalone
HC-chain fusion and lm_head-fast GEMV (both env-gated OFF with failure evidence in the roadmap).

HARD RULES:
- Build: CUDA_ARCH=sm_120 CUDA_HOME=/opt/cuda cargo build --release -j 6 (ALWAYS both vars).
  After any git checkout: touch cuda/glm5_kernels.cu crates/kernels/src/lib.rs (stale-binary
  trap — it cost a full day once).
- No GLM behavior change: kernels/paths are qwen4-only (additive diffs); GLM golden intact.
- Losslessness is the arbiter: with-drafter vs no-drafter byte-identical at temp 0. Gates per
  change: cargo test --release -p glm5-engine -p glm5-kernels (67 tests);
  tools/spec_losslessness_server.sh mtp2 k3; tools/k_sweep.sh (5 modes × 3 reps);
  GLM5_DECODE_PROFILE=3 segment profile; determinism 3×; M4 transformers parity ≤2e-2 if
  numerics change (recipe in notes/qwen4/M4_TRANSFORMERS_PARITY.md; /tmp/m4venv may need rebuild).
- Numerics changes allowed but must be re-baselined + documented (current md5s in roadmap §1);
  env-gate new kernels until gates pass, then flip default in a separate commit.
- Commit per green milestone; keep evidence docs updated (evidence/qwen4_decode_profile.md,
  evidence/mtp/sweep/SUMMARY.md).
- Models: ./models/Qwen4-35B-A3B-GPTQ-Int4 (HF: asf0/Qwen4-35B-A3B-GPTQ-Int4); drafter
  ./models/Qwen4-35B-A3B-Dflash2 (HF: RadixArk/Qwen4-35B-A3B-Dflash2). Serve with --no-vision
  (qwen4 vision path not implemented — scoped follow-up, see notes/qwen4/).
- Working pattern that worked: delegate implementation to workers, validate independently
  (two critical bugs were caught by validators); when a pass stalls, resume from on-disk
  state — never restart; checkpoint-commit each green milestone.

FIRST STEPS: (1) read AGENTS.md + notes/qwen4/PERF_ROADMAP.md; (2) verify build + run the gate
suite to confirm the banked state (plain ~118.5, mtp2 ~141.4); (3) confirm the moe_routed
1.14 ms baseline with GLM5_DECODE_PROFILE=3; (4) implement the persistent/batched-expert kernel.
