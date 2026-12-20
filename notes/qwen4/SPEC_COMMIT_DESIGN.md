# Qwen4 spec-decode: commit-only-accepted-prefix (repair elimination)

## Problem
`step_dflash2_greedy` (qwen4) fires a FULL body re-run (the "repair", ~13.3 ms — the
fixed weight-streaming cost of a forward pass) on 311/311 steps because partial
acceptance leaves the sequential state (GDN conv+recurrent, QSA pool tails, PLE
conv+host mirror) advanced past the committed prefix. The verify pass already
computes argmax at EVERY drafted row (`d_logits` is `[MAX_SPEC_BLOCK, vocab]`,
`include_head_argmax=Some(b)`), so the bonus token needs NO extra forward — the
repair exists only for state rollback.

## Design: GLM-style lazy commit (the proven `pending_accept` machinery)
GLM's KDA path already solves this exactly (`d_step_params[1]` = pending_accept;
spec kernels roll state from per-row histories at the START of the next pass;
`flush_pending_kda` runs the spec kernels with S=0 to commit before non-spec
passes). We mirror it for qwen4's four stateful components. GLM paths are untouched.

### State advance map (verify pass on b rows at past=p0, commit accept_len=m+1 rows)
| State | Today | New (deferred) |
|---|---|---|
| GDN conv `[C,3]` bf16/layer | in-place advance; snapshot+repair | spec conv kernel writes per-row `hist[s]` (window after row s); next pass/flush rolls `st = hist[prev_accept-1]` |
| GDN recurrent `[32,128,128]` f32/layer | in-place advance; snapshot+repair | spec recurrent kernel: replay `pend[0..prev_accept)` into committed state, process S rows WITHOUT committing, save q/k/v/g/beta rows to `pend` |
| QSA tail_k/tail_cs `[3,128]` | in-place advance; snapshot+repair | per-row tail histories `QsaLayerState.tail_hist_k`/`tail_hist_cs` ([S,3] each): the spec pass first rolls the tail from the hist via `breadgin_qsa_tail_roll_d` (d_prev_accept), then `breadgin_qsa_tail_update_spec_d` writes per-row hist entries (the eager pool-append tail update is discarded — the next roll overwrites it) |
| QSA KV cache + pool | position-indexed, idempotent | UNCHANGED — abandoned rows overwritten; garbage pool groups are incomplete at the new past and are recomputed by pool_append before topk can read them |
| PLE conv `[hcd,9]` bf16 | in-place advance; snapshot+repair | spec PLE conv kernel with per-row `hist` + d_prev_accept roll (same pattern as GLM conv) |
| PLE host mirror | snapshot restore | host-side: save pre-verify (prev_host, toks_since_eos); after commit replay `update_ple_host` over the committed prefix |
| Aux taps | repair re-run recaptures | verify pass already captured rows 0..b-1; `pack_and_ingest_context_kv(accept_len)` uses the FIRST accept_len rows — row-exact, no recapture needed |
| Bonus token | repair argmax | verify argmax at row m (`target_preds[m]`) — already D2H'd |

### New CUDA kernels (cuda/breadgin_kernels.cu, qwen4-only)
1. `breadgin_qgdn_conv1d_silu_spec_d(x, w, st, hist, d_prev_accept, y, S, C, K)` —
   roll st from `hist[pa-1]` if pa>0; y math IDENTICAL to `qgdn_conv1d_silu_decode_kernel`
   (same fmaf chain + fast_silu); write `hist[s]` = window after row s; do not commit st.
2. `breadgin_qgdn_recurrent_spec_d` — device-pointer flavor of the (unused) host-int
   `breadgin_qgdn_recurrent_spec`: template the existing `qgdn_recurrent_reg128_kernel`
   on `USE_DPREV` so graph-captured passes read prev_accept from `d_step_params[1]`.
3. `breadgin_qgdn_save_pending(q,k,v,g,beta, pq,pk,pv,pg,pbeta, S, qk_dim, v_dim, hv)` —
   stash the chunk's rows for the next replay (qwen4 widths: q/k=HK*128, v=HV*128).
4. `breadgin_qsa_tail_roll_d(hist_k, hist_cs, d_prev_accept, tail_k, tail_cs)` — roll the
   committed tail from the per-row tail histories at index `pending_accept-1`
   (no-op when pending_accept = 0). Paired with:
   `breadgin_qsa_tail_update_spec_d(kraw, cos, sin, d_past, tail_k, tail_cs, hist_k, hist_cs, S, B)` —
   same rank math as `qsa_tail_update_kernel`, but writes per-row tail hist
   entries instead of committing the tail (the next pass's roll / a flush
   commits exactly the accepted prefix).
5. `breadgin_qple_conv1d_silu_spec_d(x, w, st, hist, d_prev_accept, residual, y, S, C, K, DIL)` —
   spec variant of the PLE conv with per-row hist + roll; y math identical to
   `qple_conv1d_silu_kernel`.

### Rust changes
- `GdnLayerState`: add `pend_q/pend_k/pend_v/pend_g/pend_beta` + `conv_hist`.
- `QsaLayerState`: add `tail_hist_k`/`tail_hist_cs` (per-row tail histories, consumed by
  `breadgin_qsa_tail_roll_d` / written by `breadgin_qsa_tail_update_spec_d`).
- `Qwen4PleState`: add `conv_hist` ([8, hcd, 9] bf16) + host pre-verify mirror saved by the caller.
- `Qwen4Scratch`: no change (hist/pend live in layer states; d_step_params[1] already carries pending_accept for spec passes).
- `run_gdn_forward` / `run_qsa_forward` / `run_ple_forward`: take `speculative: bool`;
  spec passes use the spec kernels + save_pending / idx_kraw stash; non-spec unchanged.
- `run_qwen4_stage_body_raw`: thread `speculative_mode` through (already a param of
  `run_stage_body_raw` — just pass it down).
- `step_dflash2_greedy`: delete the repair branch for qwen4; set
  `cache.pending_accept = accept_len` (like GLM); keep a host-side pre-verify PLE
  mirror snapshot; drop the device snapshot capture for qwen4 (keep machinery for
  the ROWTEST debug path, which forces pending_accept=0 after each restore).
- `flush_pending_qwen4` (new, mirroring `flush_pending_kda`): run spec conv/recurrent
  with S=0 + tail roll + PLE conv roll with S=0 whenever a non-spec pass runs with
  pending_accept > 0 (plain decode, prefill, rowtest s=1 chain).
- `forward_chunk_pipeline`: call the qwen4 flush next to the GLM one.

### Server path (HTTP pipeline) — same deferred protocol
The server decode loop (`pipeline.rs`) uses the SAME protocol as the engine path
(no repair, no snapshots):
- After each verify step the loop sets `lease.meta.pending_accept = accept_len`
  for BOTH families (GLM and qwen4); the next verify job carries it and the
  worker uploads it as `d_step_params[1]`, so the deferred kernels roll the
  accepted rows at the start of the next pass.
- The worker folds the qwen4 PLE host mirror over the accepted prefix
  (`job.tokens[..accept_len]`) at acceptance time in the verify reply path —
  spec staging never advances the mirror (mirrors `step_dflash2_greedy`).
- `StageMsg::FlushPendingKda` handles qwen4 slots: it runs the spec kernels
  with S=0 (GDN conv+recurrent, QSA tail roll, PLE conv roll) to commit the
  pending rows before any non-spec pass (prefill, think-bridge, request end).
- The qwen4 snapshot capture/restore and the `qwen4_repair` ForwardJob flag
  are DELETED from the server path. The ROWTEST debug path in `model.rs`
  legitimately keeps snapshots + forces pending_accept=0.

### Server-path losslessness gate
`tools/spec_losslessness_server.sh`: starts the HTTP server on a test port with
the real qwen4 model + drafter, generates via `/v1/completions` (temp 0), then
repeats with `--no-dflash2`, and requires byte-identical output. Run it for a
fixed K (`BREADGIN_DFLASH2_K=3`) and for the adaptive heuristic.

### Losslessness argument
- Verify-pass outputs (acceptance + emitted tokens): the spec kernels compute y/out
  from (rolled state, current rows) with bitwise-identical math to the kernels the
  repair-based flow used — the rolled state equals the pre-verify sequential state
  (hist/pend rows are raw bf16/f32 intermediates of row-exact passes).
- Committed state after partial acceptance: conv hist[m] / recurrent replay of
  pend[0..m] / tail advance from the same rank math / PLE hist[m] — each is exactly
  what sequential s=1 decode would have produced (causal per-row state updates).
- QSA pool/KV: position-indexed; groups beyond the committed prefix are incomplete
  at the new past and pool_append recomputes them before topk reads them.
- Hard gate: temp-0 with-drafter output byte-identical to no-drafter (512 tokens).

### Anomaly note (repair s=1 7.4 ms vs s=2 13.3 ms)
Any body pass costs the fixed ~13.6 ms weight-streaming time; the s=1 repair figure
was measured with `BREADGIN_SPEC_REJECT_ALL` where the repair runs with
`include_head_argmax=Some(1)` — that path skips nothing material, but the 7.4 ms
vs 13.3 ms split is consistent with the s=1 repair hitting different Marlin tile
dispatch (deterministic prefill16 partials path vs the M=2 shape) and clock/ramp
effects; not investigated further (out of scope, repair is deleted anyway).
