# Qwen4 Native MTP Draft Head — Design (M2a)

Status: M2a (loader + forward + CPU-reference parity). NO spec-loop wiring —
M2b wires the drafter behind a flag. Ground truth: checkpoint tensor shapes
(`tools/mtp_shapes.py`) + vLLM `qwen3_next_mtp.py` mechanism (closest
authoritative; transformers itself DROPS `mtp.*` at load — verified upstream,
`_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]` in the committed snapshot).

## 1. Tensor map (real checkpoint, all BF16, 31 tensors)

Source: `tools/mtp_shapes.py` over `models/Qwen4-35B-A3B-GPTQ-Int4/model-w4a16-0000{4,5,6}-of-00006.safetensors`.
All `mtp.*` tensors are in the quantization ignore list (`re:.*mtp\..*`) — BF16 unquantized.

| tensor | shape | role |
|---|---|---|
| `mtp.pre_fc_norm_hidden.weight` | [8192] | branch-wise RMSNorm over the incoming 4-branch hyper stream |
| `mtp.pre_fc_norm_embedding.weight` | [2048] | plain RMSNorm over the next-token embedding |
| `mtp.fc_hidden.weight` | [2048, 2048] | per-branch projection of the normed hidden stream |
| `mtp.fc_embedding.weight` | [2048, 2048] | projection of the normed embedding |
| `mtp.hyper_connection_mixer.hc_norm.weight` | [8192] | head mixer (branch-wise norm) |
| `mtp.hyper_connection_mixer.input_mix_weight_down.weight` | [256, 8192] | head mixer down |
| `mtp.hyper_connection_mixer.input_mix_weight_up.weight` | [8192, 256] | head mixer up |
| `mtp.layers.0.attn_hyper_connection.{block_inject_weight, hc_norm, input_mix_weight_down, input_mix_weight_up}` | [4,8192] / [8192] / [256,8192] / [8192,256] | attn HC block (same as a main-model layer) |
| `mtp.layers.0.mlp_hyper_connection.{...}` | same | ffn HC block |
| `mtp.layers.0.self_attn.q_proj.weight` | [8192, 2048] | QSA q (+gate interleave, `qsa_split_qgate`) |
| `mtp.layers.0.self_attn.k_proj.weight` | [512, 2048] | QSA k (2 KV heads × 256) |
| `mtp.layers.0.self_attn.v_proj.weight` | [512, 2048] | QSA v |
| `mtp.layers.0.self_attn.o_proj.weight` | [2048, 4096] | QSA o |
| `mtp.layers.0.self_attn.{q,k}_norm.weight` | [256] | per-head RMSNorm |
| `mtp.layers.0.self_attn.indexer.index_qk_proj.weight` | [640, 2048] | indexer (4 q heads + 1 shared k) × 128 |
| `mtp.layers.0.self_attn.indexer.{q,k}_layernorm.weight` | [128] | indexer norms |
| `mtp.layers.0.mlp.gate.weight` | [256, 2048] | router (softmax → top-8 on probs → renorm) |
| `mtp.layers.0.mlp.experts.gate_up_proj` | [256, 1024, 2048] | FUSED BF16 experts, per-expert [1024, 2048] = [gate 512; up 512] |
| `mtp.layers.0.mlp.experts.down_proj` | [256, 2048, 512] | FUSED BF16 experts down |
| `mtp.layers.0.mlp.shared_expert.{gate_proj, up_proj}` | [512, 2048] | shared expert |
| `mtp.layers.0.mlp.shared_expert.down_proj.weight` | [2048, 512] | shared expert |
| `mtp.layers.0.mlp.shared_expert_gate.weight` | [1, 2048] | per-token sigmoid gate on shared expert |

NOT present: `mtp.embed_tokens`, `mtp.lm_head` (`mtp_use_dedicated_embeddings:
false`, `tie_word_embeddings: false`) — embedding and lm_head are SHARED with
the target model.

Config (`text_config.mtp`): `{"hybrid": true, "layer_types": ["full_attention"],
"mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1,
"rope_theta": 10000000}` + top-level `mtp_num_hidden_layers: 1`.
`layer_types: ["full_attention"]` maps to `indexed_attention` (QSA) per the
configuration BC mapping (`configuration_qwen4_moe.py:180-183`).

## 2. Resolved input formula (from shapes)

The MTP layer is structurally a MAIN-MODEL layer operating on the 4-branch
hyper-connection stream [S, 4, 2048]: every HC block (attn/mlp/mixer) carries
[8192] norms and [256, 8192]/[8192, 256] mixers exactly like the main model,
and the attention/MoE projections consume the MIXED [2048] (q_proj input 2048)
and write back [2048] via `block_inject` (o_proj output 2048).

Input construction per step (batch S ≤ 2):

```
h_prev   : [S, 4, 2048]  hyper stream (see §4 for the source)
emb      = embed_tokens[token]                                  # [S, 2048] (shared target embedding)
normed_h = branch_rmsnorm(h_prev, pre_fc_norm_hidden)           # [S, 4, 2048]  (qhc_norm, c=8192 g=2048)
normed_e = rmsnorm(emb, pre_fc_norm_embedding)                  # [S, 2048]
h_proj   = fc_hidden applied PER BRANCH                         # [S, 4, 2048]
           (normed_h viewed [S*4, 2048] @ fc_hidden^T — nn.Linear broadcasts over leading dims)
e_proj   = fc_embedding(normed_e)                               # [S, 2048]
x_stream = h_proj + expand4(e_proj)                             # [S, 4, 2048] (embedding broadcast to all 4 branches)
```

Evidence:
- `pre_fc_norm_hidden` [8192] = 4×2048 → the incoming hidden IS the 4-branch
  stream (a [2048] hidden could not be normed by an [8192] weight).
- `fc_hidden`/`fc_embedding` are BOTH [2048, 2048]. Rejected readings:
  concat→one fc needs [2048, 4096] (vLLM qwen3_next has exactly that — this
  checkpoint deviates); stream-wide fc needs [2048, 8192]. The only
  dimensionally consistent reading is per-branch application of both fcs with
  a broadcast combine.
- The per-branch GEMM is a plain `nn.Linear(2048, 2048)` over a [S, 4, 2048]
  tensor — natural PyTorch; the broadcast-add of `e_proj` over branches mirrors
  the main model's embedding→stream expand (`breadgin_mhc_expand_bf16`).

Layer body (identical kernel composition to a main-model layer, MTP's own weights):

```
attn HC mix chain (block_inject) -> QSA attention (OWN KV state) -> inject
ffn  HC mix chain (block_inject) -> BF16 MoE                    -> inject
head mixer chain (no block_inject) -> mixed [S, 2048] -> shared lm_head -> logits [S, 248320]
```

## 3. BF16 fused-MoE path

Router: `mlp.gate.weight` [256, 2048], FP32 logits (`linear_bf16_to_f32_sinv`)
→ `breadgin_qwen4_router_topk` (softmax → top-8 ON PROBABILITIES → renorm; NO
correction bias, NO scaling factor — same as the main model).

Routed experts (batch ≤ 2, ≤ 16 assignments): per assignment, a BF16 GEMV
chain on the fused expert slices —
`gate_up[e]` rows [e*1024, (e+1)*1024) of the fused [256*1024, 2048] buffer
(gate = first 512 rows, up = last 512 — ASSUMPTION A3, matches the shared
expert / main-model fused `gate_up_proj` convention) → `swiglu_fused` →
`down[e]` rows [e*2048, (e+1)*2048) of [256*2048, 512] via
`linear_bf16_to_f32` (f32 out). The routed sum ∑ w_k · expert_k(x) is
accumulated ON GPU (per-assignment accumulation D2H removed — GPU-side
`breadgin_qwen4_moe_scatter_add` landed in f797e27); one s*8*4-byte topk-index
download remains per MoE call for pointer dispatch (selecting expert slices
for the GEMV launches; `topk_w` stays on device). The f32 routed sum is
uploaded and combined with the sigmoid-gated shared expert via
`breadgin_qwen4_shared_gate` (GPU, existing kernel).

## 4. Hidden-source decision + state

- `mtp_use_hidden_state_from_layer: null` → the MTP input hidden is the
  TARGET's FINAL hidden. Concretely (M2b verify pass): the 4-branch stream
  AFTER the last layer's ffn inject, BEFORE the `hyper_connection_mixer` head
  chain (the mixer is a head, not part of the layer output; the stream is what
  `pre_fc_norm_hidden` [8192] consumes). The verify pass must stash this stream
  (D2D copy, 8 KiB/token) before running the head.
- Recycled hidden (ASSUMPTION A2): each MTP step's output stream = the layer
  output stream AFTER the ffn inject, BEFORE the MTP head mixer chain. The
  first draft step uses the target's stashed stream; subsequent steps recycle
  the MTP layer's own output stream (vLLM qwen3_next_mtp recycles the hidden
  between steps analogously). Alternative reading — recycle the post-mixer
  NORMED stream — is rejected because the mixer chain is a read-only head in
  the main model too.
- MTP QSA KV state: OWN `QsaLayerState` instance (same geometry as a
  main-model QSA layer: 16Q/2KV×256, indexer 4+1×128, pool 512×128, tail 3×128).
- K=1 drafting: the MTP ingests ONLY COMMITTED tokens (the verify pass runs
  the target over the accepted prefix; the MTP drafter then re-runs its layer
  over the same committed tokens) → the KV/pool/tail state never sees abandoned
  tokens → NO rollback machinery needed.
- K≥2 recursion: draft token t+1 is fed back as the next MTP input; if the
  verify pass rejects, the MTP KV state contains un-committed rows. Options
  (M2b): (a) recompute from the last committed state (QSA state snapshot —
  `tail_k/tail_cs/d_past` + KV rows are position-indexed, so a `d_past` reset +
  re-run over committed tokens suffices), or (b) K=1-only drafting. Decide in
  M2b after the K sweep.

## 5. Assumptions (parity tests validate internal consistency; ground-truth
logit parity vs transformers/vLLM validates the reading — M4-style)

- A1: `fc_hidden` is applied per-branch (shared across the 4 branches);
  `fc_embedding(normed_e)` is broadcast-added to ALL 4 branches.
- A2: recycled hidden = raw layer output stream (pre-mixer); first-step hidden
  = target's final pre-mixer stream.
- A3: fused expert `gate_up_proj[e]` = [gate; up] row-concat (gate first).
- A4: `"hybrid": true` — unresolved. If parity against a reference
  implementation breaks in a way the layer math can't explain, revisit (it may
  indicate a hybrid MTP variant with different input wiring).

### Norm-weight semantics (verified from the checkpoint)

ALL Qwen4MoeTextRMSNorm weights in the checkpoint are ZERO-CENTERED (verified:
`pre_fc_norm_hidden` mean +0.0002 sd 0.035, `pre_fc_norm_embedding` mean -0.0007
sd 0.052, q/k/indexer norms and all hc_norms mean≈0 sd 0.02–0.07) — the
`(1 + w)` parameterization (modeling snapshot line 1016: "initialize with 0s to
be 1 centered as the RMSNorm here does (1 + weight)"). Kernel mapping used:

- `pre_fc_norm_hidden` / `pre_fc_norm_embedding` / all HC norms →
  `breadgin_qhc_norm` which applies `(1 + w)` (validated by the HC parity test).
- q/k/indexer head norms → `breadgin_qsa_head_norm` which applies PLAIN `w` — the
  exact kernel + convention the main model's QSA layers use. The MTP drafter
  inherits the main model's QSA convention BY DESIGN: draft acceptance is
  measured against the ENGINE's target, so the drafter must compute the same
  function as the engine's QSA layers, not a different one.
- FOLLOW-UP (out of M2a scope, flagged for review): the engine's plain-w
  `qsa_head_norm`/`rmsnorm_bf16` kernels applied to zero-centered checkpoint
  weights diverge from the transformers snapshot's `(1 + w)` semantics. The
  empirically validated end-to-end behavior (coherent generation + DFlash2
  1.70x lossless acceptance on the real checkpoint) suggests the engine's
  operative convention is self-consistent, but the divergence vs the modeling
  snapshot is unexplained (the M4 synth-parity used weights=1.0 where the two
  conventions differ by 2x — how that gate passed with plain kernels is
  unresolved). If a future transformers-parity pass on the REAL checkpoint
  fails, check the norm convention FIRST.

## 6. M2b integration plan (NOT in this pass)

- `MtpDrafter` lives in `crates/engine/src/mtp.rs`; loader reads the 31 tensors
  from the MAIN checkpoint dir (`ModelShards::open`, BF16 mmap → DeviceBuf,
  ~1.7 GiB VRAM) + borrows the target's `embed_tokens`/`lm_head` DeviceBufs.
- Drafter trait/flag: alternative to DFlash2 behind a serve flag
  (`--drafter mtp|dflash2|none`); stash the pre-mixer stream in the verify pass
  (one D2D copy per step), run `forward_step` K times per verify block.
- K sweep: K=1 first (no rollback), then K∈{2,3} with the §4 recompute
  strategy; acceptance-rate comparison vs DFlash2's 1.70x lossless baseline.
- The drafter's argmax over its own logits gives the draft token
  (`breadgin_argmax_f32`).

## 7. Parity gates (crates/engine/tests/qwen4_mtp_kernels.rs)

CPU reference in the test file (f32 math, bf16 rounding at storage boundaries —
same pattern as qwen4_qsa/router_hc_ple tests):
(a) input construction (norms + fc formula) parity;
(b) QSA attention parity at MTP dims (reuses the qsa test approach);
(c) BF16 MoE parity (router + top-8 + fused experts + shared expert, tol 2e-2);
(d) end-to-end MTP logits parity (fixed h_prev + token → logits, tol 2e-2);
(e) real-checkpoint loader test: all 31 mtp tensors load with exact shapes.

### Measured results (2026-12 pass, RTX 5090 sm_120, synthetic fixture)

| gate | result |
|---|---|
| (a) input construction | PASS, max abs err < 2e-2 (was 0.38 before fixing the in-place fc_embedding GEMM, see below) |
| (b) QSA stack at MTP dims | PASS, pool ~bitwise, attention < 2e-2 |
| (c) BF16 fused MoE | PASS, < 2e-2 (s=1 and s=2) |
| (d) end-to-end logits | PASS: step 0 err 1.3e-3, step 1 err 1.4e-3 vs GPU-exact input (max\|logit\| ~0.76); recycled-stream err 1.6e-2 / 7.8e-3; draft argmax agrees both steps |
| (e) real checkpoint | PASS: 31/31 mtp tensors load with exact shapes |

Root cause found during gating: `build_input` ran the `fc_embedding` GEMM
IN-PLACE (`e_proj` as both X and Y). For M≤2, N=2048, K=2048 the dispatch
takes `gemm_bf16_mma_splitk_kernel`, where every output tile reads the whole
input row — in-place aliasing corrupts the input and produced the 0.38
input-construction error and a 7.4e-2 step-1 end-to-end error. Fixed by adding
a dedicated `e_out` scratch buffer (mtp.rs). `fc_hidden` already used distinct
buffers and was unaffected.

## 8. State discipline in the spec loop (engine + server paths)

### Full-accept vs partial-accept asymmetry (draft-quality only)

After each verify pass the MTP drafter state is realigned to the committed
prefix:

- **Full accept** (all K drafts accepted): the drafter KEEPS its
  self-recursion hiddens — `draft_k` ingested anchor + drafts[0..K-2] through
  its own recursion, and every ingested token was committed, so the QSA state
  is already exact. Only the next draft's stream is primed from verify row K
  (the target hidden that predicted the bonus token).
- **Partial accept / full reject** (acc < K, INCLUDING acc == 0): the
  pre-draft QSA snapshot is RESTORED (rolling back the uncommitted draft
  ingests) and the accepted drafts are replayed from the TARGET's pre-mixer
  streams (`streams_a`), then row acc is primed for the corrected token. A
  full reject replays zero rows: restore + prime row 0.

The asymmetry is draft-quality-only: on partial accept the drafter's next
hiddens derive from target forwards instead of its own recursion. Acceptance
is decided by the target's argmax only, so committed output is identical
either way (losslessness holds under both).

WARNING (fixed 2026-12): the engine/CLI path (`step_mtp_greedy`,
model.rs) originally skipped the restore on full reject, claiming "only the
anchor was ingested". False for K>=2: `draft_k` ingests anchor +
drafts[0..K-2] BEFORE verify, so the reject branch drifted the QSA state
+(K-1) per rejected step (stale rejected rows readable; long CLI generations
eventually aborted with "mtp: past + s exceeds max_seq"). Both server paths
(pipeline.rs fused + batched) always restored when acc < K and were correct.

### GLM checkpoints: --drafter mtp fails fast

`--drafter mtp` on a GLM checkpoint fails at startup with
"mtp drafter is qwen4-only" (`PipelineEngine::load_mtp_drafter`, model.rs).
This is intentional and stricter than silently ignoring the flag: the MTP
layer 45 only exists in qwen4 checkpoints, and a silent fallback to
no-drafter would mask a user error. GLM behavior is otherwise unchanged
(its DFlash2 path is untouched).
