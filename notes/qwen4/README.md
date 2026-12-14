# Qwen4-35B-A3B design docs & reference extracts

Design docs, math derivations, and golden artifacts for the `qwen4` family adapter
(`crates/engine/src/models/qwen4.rs` — see its module doc comment for facts verified
against the real checkpoint).

## Design docs

- `GDN_MATH.md` — Gated DeltaNet (GDN) linear attention: recurrence, gating math, and
  kernel-mapping notes for the 30 GDN layers.
- `QSA_MATH.md` — QSA (sparse attention with indexer) math for the 10 QSA layers
  (interval 4), incl. the indexer top-k selection.
- `HC_PLE_ROUTER_MATH.md` — mHC-style router + PLE (n-gram embedding) math: hash,
  layout, and routing formulas.
- `PLE_LAYOUT.md` — PLE block memory layout: pinned host RAM + zero-copy UVA mapping
  (19.07 GiB at layer idx 1).
- `MTP_DESIGN.md` — native MTP drafter design: the checkpoint's 1-layer QSA draft head
  (`mtp.*` tensors, BF16, shared embed/lm_head), draft/verify loop, K=1..3.
- `SPEC_COMMIT_DESIGN.md` — speculative-decode commit design: commit-only-accepted-prefix,
  no repair path, losslessness argument.
- `M4_TRANSFORMERS_PARITY.md` — M4 transformers logit-parity recipe: `tools/convert_m4.py`,
  golden comparisons (max diff 0.0091/0.0175 ≤ 2e-2).
- `PERF_ROADMAP.md` — decode-perf campaign state + next-session brief: banked numbers and
  determinism md5s, measured per-segment step table, what worked (4 kernel wins with
  before/after) and what FAILED (hc standalone fusion, lm_head fast — with measured evidence
  so they are not retried blindly), ranked next-stage levers with basalt reference files,
  gates recipe, and the env-flag inventory.
- `CHECKPOINT_PROVENANCE.md` — Hub repo deprecated/weights removed, local-copy-only status,
  Strix successor analysis + migration scope.

## Golden artifacts (extracts from the REAL checkpoints)

Snapshots from the real checkpoints (downloaded under ./models/, mirrored in
/tmp/qwen4ref during development) used to build the `qwen4` family adapter:

- `config.json` — asf0/Qwen4-35B-A3B-GPTQ-Int4 config.json (model_type
  `qwen4_moe`, text_config with GDN/QSA/indexer/PLE/hc fields, eos_token_id as
  plain int).
- `config_gptq.json` — the quantization_config variant (compressed-tensors
  pack-quantized W4 group-128 symmetric; only routed experts are 4-bit, as
  per-expert `weight_packed` I32 [N, K/8] + `weight_scale` BF16 [N, K/128] +
  `weight_shape` I64 [2] tensors).
- `index_summary.txt` — filtered view of model.safetensors.index.json showing
  exact tensor names/shapes/dtypes for: a GDN layer (0), a QSA layer (3),
  MoE router/shared/per-expert W4 tensors, the PLE n-gram block (layer 1),
  and top-level/MTP tensors.
- `ple_hash_golden.json` — golden PLE hash values for parity tests.
- `tokenizer_golden.json` — golden tokenizer outputs for parity tests.
- `modeling_qwen4_moe.py` / `configuration_qwen4_moe.py` — upstream HF reference
  implementation snapshots (the CPU oracle mirrors these).

## Related tools

- `tools/k_sweep.sh` — 5-mode drafter perf sweep (plain / dflash2 K=3 / mtp K=1/2/3).
- `tools/spec_losslessness_server.sh` — spec-decode byte-identity gate
  (modes: k3, adaptive, mtp1/2/3).
- `tools/mtp_shapes.py` — MTP drafter tensor-shape reference.
- `tools/convert_m4.py` — M4 transformers logit-parity converter (see
  `M4_TRANSFORMERS_PARITY.md` for the recipe).

## Evidence

- `evidence/mtp/sweep/SUMMARY.md` — K-sweep results: throughput table (final DP2c state:
  MTP K=2 141.4 tok/s = 1.19x vs plain 118.5 — recommended default; plain itself gained
  1.76x over the decode-perf campaign, 67.5 → 118.5), acceptance stats, per-stage sweep
  history (DP1/DP2a/DP2b/DP2c), QSA drafter-phase profile, and losslessness results.
- `evidence/mtp/` — raw sweep responses (`resp_<mode>_r*.json`), wall times
  (`wall_<mode>*.txt`), serve logs, and CLI base/mtp outputs.
