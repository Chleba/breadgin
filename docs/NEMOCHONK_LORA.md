# Native PEFT LoRA Support for NemoChonk-Nano-95B (`glm53f-sm80`)

Implemented on branch `feat/nemochonk-lora` for zero-overhead inference and sub-second live hot-swapping during Latent JEPA + Verifiable RSI / GRPO training.

## Design Summary

- **Weight-Space FP32-Accumulated BF16 Merge (`crates/engine/src/nemochonk/lora.rs`):**
  - Reads standard HuggingFace PEFT directories (`adapter_config.json` + `adapter_model.safetensors`, supporting `BF16`, `F16`, and `F32` adapter weights).
  - Supports `r`, `lora_alpha`, `use_rslora`, and heterogeneous per-module `rank_pattern` / `alpha_pattern` (e.g., `r=24` on Global DSA attention + `r=8` on Shared Experts and Shortcut Latent MoE bottlenecks).
  - Computes `W_merged = round_bf16(f32(W_base) + scale * (B @ A))` in parallel across CPU cores (`rayon`) and all 4 PP4 GPU stages.
  - Patches GPU `DeviceBuf` buffers **in-place** (including exact row-slice offsets inside vertically fused `GdpWeights::w_in_fused` and `DsaMqaWeights::w_in_fused`).
- **Zero Runtime Overhead & Full CUDA Graph Preservation:**
  - Every `DeviceBuf` device pointer stays unchanged, so captured `S=1`, `verify S=2..8`, and `B=2` CUDA Graphs remain 100% valid and decode stays at full native speed (`60–95 tok/s` single-stream greedy / `~49 tok/s` sampled, up to `301 tok/s` 8-concurrent aggregate) with adaptive MTP-3.
- **Zero Extra Disk Space:**
  - Never copies or rewrites the 58.94 GiB base checkpoint — operates directly over the read-only `ConsolidatedShards` mmap plus the ~30–70 MB PEFT adapter directory.
- **Reversible Live Hot-Swap + KV Prefix Safety:**
  - Tracks patched targets per stage (`NemoChonkStage::active_lora_targets`).
  - On `load_lora` / `unload_lora`, the HTTP server acquires all `num_slots` admission semaphore permits (draining active requests cleanly), restores previously patched BF16 slices directly from `base_shards`, applies the new adapter, resets GPU slot caches, and invalidates `SlotPool` prefix metadata so stale KV is never reused across weights.

## Supported BF16 Target Matrices

All native BF16 linear projections in NemoChonk-Nano-95B are supported; quantized MXFP4 routed experts (`layers.*.experts.*`) are rejected with a clear diagnostic error:

- **Global DSA Sparse MQA (`X` slots `5, 12, 21, 30, 39, 48, 57, 64`):**
  - Fused `w_in_fused`: `attention.wq` (row `0`), `attention.wk` (`4096`), `attention.wv` (`4352`), `attention.indexer.wk` (`4608`), `attention.indexer.weights_proj` (`4736`)
  - Standalone: `attention.wo`, `attention.indexer.wq_b`
- **GDP Linear Attention (`G` / `F` slots, 32 layers):**
  - Fused `w_in_fused`: `attention.wq` (`0`), `attention.wk` (`3072`), `attention.wv` (`12288`), `attention.wo_gate` (`16896`), `attention.w_decay` (`18432`), `attention.w_beta` (`18456`)
  - Standalone: `attention.wo`
- **Shortcut Latent MoE (`F` / `X` slots, 28 layers):**
  - `shared_experts.w1`, `shared_experts.w2`, `routed_expert_down_proj`, `routed_expert_up_proj`, `gate`
- **Dense FFNs (`D` slots `1, 3, 69, 71`):**
  - `ffn.ffn.w1`, `ffn.ffn.w2`
- **Stage 3 Optional Targets:**
  - `mtp_linear`, `mtp_layers.0.{attention.*, shared_experts.*, routed_expert_{down,up}_proj, gate}`
  - `output` / `lm_head` (automatically re-quantizes `output_weight_i8` for INT8 MTP drafting!)

## CLI & HTTP Usage

```bash
# Serve with an initial PEFT LoRA adapter
./target/release/glm53f-sm80 serve \
  --model-dir /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --lora-dir /path/to/peft_lora_adapter \
  --port 8001

# One-shot CLI generation with LoRA
./target/release/glm53f-sm80 generate \
  --model-dir /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --lora-dir /path/to/peft_lora_adapter \
  --chat --thinking --prompt "Solve ..."

# Live hot-swap during Universal v5.4 GRPO rollout collection (zero restart!)
curl -s http://127.0.0.1:8001/v1/lora/status
curl -s -X POST http://127.0.0.1:8001/v1/lora/load \
  -H 'Content-Type: application/json' \
  -d '{"adapter_dir": "/path/to/checkpoints/cycle_001/lora"}'
curl -s -X POST http://127.0.0.1:8001/v1/lora/unload

# vLLM-compatible dynamic LoRA aliases (plug-and-play with v5.4 rollout_backends.py!)
curl -s -X POST http://127.0.0.1:8001/v1/load_lora_adapter \
  -H 'Content-Type: application/json' \
  -d '{"lora_name": "cycle_001", "lora_path": "/path/to/checkpoints/cycle_001/lora"}'
curl -s -X POST http://127.0.0.1:8001/v1/unload_lora_adapter \
  -H 'Content-Type: application/json' \
  -d '{"lora_name": "cycle_001"}'
```

## Universal `v5.4` Rollout Compatibility

- `/v1/lora/load` & `/v1/load_lora_adapter` return full `LoraStatus` JSON including `load_ms`, `num_targets`, `total_lora_params`, `ranks`, `use_rslora`, and per-stage `stage_counts`.
- `/v1/chat/completions` resolves reasoning effort across OpenAI, vLLM, and Universal `v5.4` client schemas: `reasoning_effort`, `reasoning.effort`, `chat_template_kwargs.reasoning_effort`, `enable_thinking`, `chat_template_kwargs.enable_thinking`, and maps `"xhigh" → "max"`.
- Pairs with `ROLLOUT_BACKEND="nemochonk_sm80"` and `LOAD_MODE="nemochonk_mxfp4_pp4"` in `breadwen-35b-a3b/docs/V5_4_UNIVERSAL_PLAN.md` (Co-Resident Zero-Restart GRPO across 4× CMP 170HX 256 GiB VRAM).
