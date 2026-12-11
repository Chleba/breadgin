# Qwen4-35B-A3B reference extracts

Snapshots from the REAL checkpoints (downloaded under ./models/, mirrored in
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

Facts verified against these files are documented in
`crates/engine/src/models/qwen4.rs` (module doc comment).
