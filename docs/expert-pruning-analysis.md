# Expert Usage Analysis & Pruning Roadmap

Goal: identify the most- and least-used routed experts for a target workload domain
(example: cooking-only traffic), enable domain-focused pruning of GLM-5.3-Flash W4A16
on this engine (`breadgin`), and generalize the method to future MoE models.
The engine already ships per-expert activation counters and a live telemetry surface;
what is missing is persistence, an exclusion mechanism, and a checkpoint-surgery tool.
This document is an analysis only — nothing described below is implemented.

## 1. Existing measurement infrastructure

| Component | Location | Notes |
|---|---|---|
| GPU counters | `MoeWeights.d_expert_hist: DeviceBuf` — `crates/engine/src/model.rs` ~108-109, allocated zeroed ~380 | one u32 per expert, per MoE layer (~1.15 KiB/layer) |
| Counter increment | `moe_router_topk_kernel` — `cuda/breadgin_kernels.cu` ~9993-10065 | `atomicAdd(&expert_hist[chosen], 1u)`; CUDA-Graph-safe (persistent buffer, no allocation in graph) |
| Read path | `PipelineEngine::read_expert_hist()` — `crates/engine/src/pipeline.rs` ~1091-1098 | `StageMsg::ReadExpertHist`, ~11 KiB D2H per GPU, zero graph impact |
| Reset | `reset_telemetry()` / `StageMsg::ResetExpertHist` | zeroes device counters |
| Aggregation | `ExpertMatrixSnapshot` — `crates/server/src/dashboard.rs` ~470-540 | cumulative + delta per `[layer][expert]`; `top_live`/`top_total` lists of `TopExpertItem{layer, expert, delta, total}` (12 entries each) |
| HTTP surface | `GET /api/telemetry`, `POST /api/telemetry/reset` | browser polls every 500 ms |
| Dashboard | `DASHBOARD_HTML` in `crates/server/src/dashboard.rs` | 42×288 heatmap canvas + "Top Active Experts (Live)" |
| Profiler trace | `prof.record_moe_step(...)` with `moe_topk_idx` — `crates/engine/src/model.rs` ~1073-1081; `crates/profiler/src/lib.rs` ~228 | per-step routed assignments; exports `evidence/profiler-trace.jsonl` + `profiler-dashboard.html` |

**Gap:** all live telemetry is in-memory only. Nothing persists expert histograms to
disk; a server restart loses the profile.

## 2. Locating never-used experts — methodology

### Definitions

- **Never-used**: zero activations across the entire measurement corpus.
- **Rare**: below threshold θ, e.g. < 0.01% of the layer's routed assignments.
- **Domain-hot**: top decile of the layer's routed assignments for the domain corpus.

### Measurement protocol

1. Define a representative corpus per domain (cooking, coding, mixed, …). Size
   guidance: a token touches 8/288 ≈ 2.8% of experts per layer (top-8 of 288), so a
   single token samples almost nothing. Use millions of tokens so every expert has
   had ample chances to be selected; report the token count alongside every profile.
2. `POST /api/telemetry/reset`.
3. Run the corpus through the server (any endpoint that routes tokens).
4. `GET /api/telemetry` → read `experts.cumulative` (per `[layer][expert]`).
5. Repeat per domain; diff the profiles (per-layer, never aggregated).

### Per-layer analysis is mandatory

An expert unused in layer 5 may be critical in layer 40. Never aggregate across
layers for pruning decisions; every pruning decision is `(layer, expert)`.

### Richer option: profiler trace

`--profiler trace` records per-token routed assignments (`moe_topk_idx`) into
`evidence/profiler-trace.jsonl`. This enables offline co-activation analysis:
which experts fire together, per-domain clustering of expert sets, and
per-token (not just per-count) statistics.

### Decision rule

- Zero-activation experts across a large representative corpus = **safe removal
  candidates**. Removing them is a routing no-op: they were never selected, so the
  top-k set and the `norm_topk_prob` denominator are unchanged.
- Near-zero experts = candidates, but **must pass soft-mask validation first**
  (Stage 1 below) before hard removal.

### Caveats

- **Usage ≠ importance.** There is no gradient or ablation signal at inference
  time; a rarely-selected expert may be disproportionately important for the rare
  inputs that select it.
- **Distribution shift.** The measured corpus must match the target deployment
  traffic; a cooking-only profile says nothing about coding traffic.
- **Token count matters.** A "never-used" verdict from 10k tokens is noise; always
  report corpus size with the profile.

## 3. Pruning plan — staged

### Stage 0 — Instrument (persistence)

Add expert-histogram persistence: periodic JSONL dump from `DashboardHub`, or a
snapshot-with-tag endpoint. Reuse the profiler export style
(`evidence/profiler-trace.jsonl` pattern). Deliverable: per-domain expert profiles
on disk, comparable across runs.

### Stage 1 — Soft pruning (inference-time exclusion)

Add an exclusion mask to `moe_router_topk_kernel`: a bitmask in constant/global
memory checked before selection. CUDA-Graph safety constraint: the mask *content*
may change per launch, but it must not change graph topology — a fixed-size buffer
read inside the captured graph satisfies this.

Expose CLI/config: `--exclude-experts <file>` or `--expert-mask`.

Note: per-token FLOPs are unchanged (still top-8, now out of 288−M candidates).
This stage validates quality; it saves nothing.

### Stage 2 — Hard pruning (checkpoint surgery)

Offline tool that:

1. Drops experts from safetensors shards: remove `{lp}.mlp.experts.{e}.*` tensors
   (`weight_packed` + `weight_scale` for `gate_proj`/`up_proj`/`down_proj`).
2. Rewrites `model.safetensors.index.json`.
3. Sets `config.json` `n_routed_experts` to the new count.

Engine side:

- Pointer tables (6 tables × 288 entries, `model.rs` ~365-377) and `d_expert_hist`
  are already config-driven (`for e in 0..tc.n_routed_experts`).
- Headroom constants are **floors, not exact-size assumptions**:
  `tc.n_routed_experts.max(288)` in scratch sizing (`model.rs` ~522-524), `+288`
  tile headroom in `breadgin_moe_w4a16_marlin_gpu` (`breadgin_kernels.cu` ~4114-4176),
  shared-mem arrays sized 512 in router/dedup kernels. Smaller E is safe.
- Router bias `e_score_correction_bias` (F32, `model.rs` ~316-317) must be sliced
  to the surviving expert IDs.
- **Index mapping must be preserved.** Recommend keeping original expert IDs for
  survivors with a remap table, so kernel logic is untouched; alternatively remap
  all tables consistently — but that touches more code for no benefit.

Memory math (per removed expert, per MoE layer):

```
bytes ≈ 3 matrices × (moe_intermediate_size × hidden_size) × 0.5 byte   // W4A16
      + 3 × (K/128 groups × N × 2 bytes)                                // FP16 group-128 scales
total = bytes × 42 layers × M removed experts
```

Reference `moe_intermediate_size` / `hidden_size` from `TextConfig`
(`crates/engine/src/config.rs` ~71, values from the model's `config.json`, not in
repo). Worked example: *placeholder — fill in once config values are available.*

### Stage 3 — Recovery (optional, out of current repo scope)

Light fine-tune / distillation on domain data after hard prune. This repo has no
training tooling; noted for completeness only.

### Validation criteria per stage

| Stage | Criteria |
|---|---|
| 1 (soft) | Domain eval set quality parity (task-specific pass rate, perplexity on domain + general held-out); no crash under CUDA graphs |
| 2 (hard) | `verify-gates` passes; CPU oracle comparison (`crates/engine/src/cpu_oracle.rs` has reference routing/MLP); `tools/compare_engines.py` regression vs unpruned; VRAM delta matches the memory formula |

## 4. Generalization to other architectures / future models

### Generic in the method

1. Atomic per-expert counters inside the top-k/router kernel.
2. Reset + snapshot HTTP surface.
3. Soft-mask before hard prune.
4. Per-expert tensor surgery + index rewrite.
5. Eval-driven validation.

### GLM-5.3-specific (must be re-derived per model)

- Expert count / top-k location in the kernel.
- `norm_topk_prob` renormalization semantics: removing never-selected experts is an
  exact no-op **only** under top-k selection without renormalization over the full
  expert set — check each model.
- `noaux_tc` sigmoid + `e_score_correction_bias` routing (bias table slicing).
- Shared-expert architecture: shared experts are always active — never prunable by
  usage (`model.rs` ~318-327, dense BF16).
- MTP layer; hybrid KDA/DSA attention (irrelevant to MoE pruning but constrains
  layer indexing).

### Architecture variations checklist for a new model

| Variation | Impact |
|---|---|
| (a) softmax-topk (Mixtral-style) vs sigmoid+bias (GLM/DeepSeek-style) | counter hook identical, mask hook identical; renormalization semantics differ |
| (b) expert-choice routing (experts pick tokens) | histogram meaning changes (capacity factors) |
| (c) fine-grained / upcycled MoE (many small experts) | pruning granularity and memory math change |
| (d) expert parallelism (EP) | histograms per rank; aggregation across ranks needed |
| (e) merged/packed expert weights (no per-expert tensors) | checkpoint surgery needs unpacking first |
| (f) CUDA-graph capture | counters must be graph-safe — this repo's atomicAdd-into-persistent-buffer pattern is the template |
| (g) multi-GPU pipeline | per-stage histograms + aggregation — the `StageMsg` pattern is the template |

### Porting checklist (ordered)

1. Find router/top-k kernel.
2. Add graph-safe atomic histogram.
3. Expose snapshot + reset endpoints.
4. Build domain profiles.
5. Soft-mask in top-k.
6. Eval.
7. Checkpoint surgery tool.
8. Eval.
9. (Optional) fine-tune.

## 5. Risks & open questions

- **Usage ≠ importance**; polysemantic experts may serve multiple domains.
- **Corpus representativeness** — the single largest validity threat.
- **Near-zero (not zero) experts** carry quality risk; never hard-prune without
  Stage 1 validation.
- **Renormalization edge cases** — re-verify `norm_topk_prob` semantics per model.
- **Quantization interplay**: W4A16 Marlin repack happens at load
  (`breadgin_repack_w4a16_marlin`, `model.rs` ~181-215) — pruned checkpoints repack
  identically, but scale-group boundaries (group-128) must stay aligned.
- **CUDA graph re-capture** if expert count changes at runtime — not planned;
  pruning is offline.
- **DFlash2 drafter quality** on pruned-base outputs: the drafter (~2.18 GiB,
  independent of routed experts) was trained on the unpruned base — verify
  acceptance rate does not regress after pruning.

## 6. References

| Path | Contents |
|---|---|
| `crates/engine/src/model.rs` | `MoeWeights`, `d_expert_hist`, `load_marlin_w4`, pointer tables |
| `crates/engine/src/pipeline.rs` | `read_expert_hist`, `StageMsg`, `LiveTelemetry` |
| `crates/engine/src/config.rs` | `TextConfig` (routing/expert fields) |
| `crates/engine/src/cpu_oracle.rs` | reference routing/MLP for validation |
| `crates/engine/src/safetensors.rs` | mmap'd shard loading |
| `cuda/breadgin_kernels.cu` | `moe_router_topk_kernel`, `breadgin_moe_w4a16_marlin_gpu`, repack kernels |
| `crates/kernels/src/lib.rs` | CUDA FFI declarations |
| `crates/server/src/dashboard.rs` | `ExpertMatrixSnapshot`, `DASHBOARD_HTML` |
| `crates/profiler/src/lib.rs` | trace export (`record_moe_step`, JSONL) |
| `tools/compare_engines.py` | OpenAI SSE benchmark suite |
| `AGENTS.md` | repo guide |
| `GLM-5.3-Flash-SM80-RUNBOOK.md` | architecture detail (plan-only caveat) |

---
Status: analysis only — nothing implemented. Last verified: 2026-12-09.
