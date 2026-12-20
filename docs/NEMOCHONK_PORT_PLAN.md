# NemoChonk-Nano-95B Port Plan — `breadgin` engine

Status: **Phase 1 + Phase 2 Performance, Pixtral Vision & Live Web `/dashboard` COMPLETE & GPU-VERIFIED** · Created 2026-12-18 · Updated 2026-12-18 · Branch: `nemochonk-port`

Detailed architectural equations, exact 60,861-tensor schema, tekken v15 wire format, and
Phase 1 CUDA kernel blueprint: [NEMOCHONK_ARCH_SPEC.md](file:///home/chleba/glm5.3-flash-sm80/docs/NEMOCHONK_ARCH_SPEC.md).

Goal: serve `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano, 95.2B total / 6.7B
active MoE) on this machine's 4× CMP 170HX using our native Rust + CUDA sm_80 engine,
alongside (not replacing) the existing GLM-5.3-Flash serving path.

**Feasibility verdict (verified 2026-12-18 against snapshot `734979ee` + vLLM PR #75326 `b4ba5f85`):**
**Completely doable — and cleaner/more memory-efficient on SM 8.0 than originally estimated.**
The original draft had several architectural inaccuracies (omitted 3-stream wide residuals,
clamped squared-ReLU, and `shortcut_moe_pos1`; assumed non-expert weights were FP8 when they are
already BF16; assumed KV sharing across DSA layers when there is none; underestimated 1M-ctx BF16
KV fit; assumed a BF16 grouped-MoE kernel existed in-tree). All specs below are corrected from the
real checkpoint headers and upstream reference code.

---

## 1. Target model (verified from snapshot `734979ee` + vLLM PR #75326)

Source: `~/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2/`
(downloaded, **58.94 GiB / 63.29 GB**, 4 consolidated shards, 60,861 tensors, `params.json`, `tekken.json` v15).

| Spec | Verified Value |
|---|---|
| Total / active params | 95.2B / 6.7B (`dim=3072`, `hidden_dim=12288`) |
| Sublayers → Decoder blocks | `n_layers=72` sublayer slots in `hybrid_layer_pattern` collapse into **40 decoder blocks** (32 `M` GDP + 8 `*` DSA): **4 `M-`** (GDP + dense FFN, `-` stored in slots `1,3,69,71`), **8 bare `M`** (GDP only, no FFN), **20 `ME`** (GDP + shortcut MoE), **8 `*E`** (DSA + shortcut MoE). All 28 `E` slots are empty spacers; their MoE weights live inside the preceding `M`/`*` slot. |
| Residual topology | **3-stream wide residual** (`num_residuals=3`, `wide_embedding=false`, `retention.max_forget=0.1`). Embed repeats `[S, 3072] → [S, 3, 3072]`; final `wide_residual_readout.read_logit` collapses before `norm` → `output` (`unemb_logits_in_fp32=true`). |
| FFN activation | **Clamped squared ReLU** (`ffn_type="squared_relu"`, `squared_relu_tanh_clamp_scale=16.0`): `relu(16 * tanh(x / 16))^2` in FP32. **2-matrix FFN (`w1`, `w2`) — no `w3` gate multiply.** |
| MoE (28 layers) | **Shortcut Latent MoE** (`shortcut_moe_pos1=true`): 512 routed experts, top-10 + 1 shared expert. Router reads **pre-mixer** wide residual via `shortcut_moe_reader` + `shortcut_moe_pre_norm` (`RMSNorm`), computes FP32 `sigmoid(logits)` + `router_biases` (`router_bias_space="score"`), renormalized × `routed_scale=3.16`. Latent bottleneck: `routed_expert_down_proj` (`3072→768`, BF16) → top-10 MXFP4 experts (`768→4096→768`, clamped ReLU²) → `routed_expert_norm` (`RMSNorm(768)`) → `routed_expert_up_proj` (`768→3072`, BF16). Shared expert reads **post-mixer** wide residual (`ffn_connection.reader` + `ffn_norm`), runs `3072→4096→3072` (BF16, clamped ReLU²). Both outputs sum into `ffn_connection.writer`. |
| Attention (8 layers) | **DSA Sparse MQA** at slots `[5, 12, 21, 30, 39, 48, 57, 64]` (**8** layers, not 7). Main attn: 16 Q heads × `d=256`, **1 KV head** × `d=256`, NoPE, `scale=1/16`, top-2048. Indexer: 4 heads × `d=128`, NoPE, **no kpool/APE**, `q_input_norm` & `k_norm` are **LayerNorm with bias** (`eps=1e-6`), `weights_scale = 128^-0.5 * 4^-0.5`. **`kv_sharing: null` and all 8 `dsa.sharing` entries are `"full"` → ZERO KV sharing and ZERO cross-layer indexer sharing.** |
| Linear attention (32 layers) | **GDP (Gated DeltaProduct)** with `num_householder=3`: `n_qk_heads=n_v_heads=24`, `qk_head_dim=128`, `v_head_dim=64`, causal conv1d `k=4` + SiLU (no bias) on Q (`3072`), K (`9216 = 24×3×128`), V (`4608 = 24×3×64`). Scalar FP32 log-decay per head: `g = -exp(A_log) * softplus(decay + dt_bias)` (`lower_bound=null`), FP32 `beta = sigmoid(beta_raw)` `[24, 3]`. Recurrence is **3 consecutive Gated DeltaNet steps per token** (L2-norm Q/K, Q scaled by `128^-0.5`; decay on `u=0` only; output read with Q on `u=2` only; FP32 state `[24, 64, 128]` = 768 KiB/layer/slot). Output gate (`output_gate="mamba2"`): **`RMSNormGated(1536, group_size=64, norm_before_gate=False, activation="silu")`** with per-channel weight `[1536]`, followed by `wo [3072, 1536]`. |
| Checkpoint dtypes (actual) | **Zero `F8_E4M3` weight tensors on disk.** Breakdown of all 60,861 tensors: **1,328 `BF16`** (12.57 GiB: all embeddings, norms, attention, GDP, dense FFN, shared experts, latent projections, vision), **141 `F32`** (0.15 GiB: 28 `router_biases` + 113 `qscale_weight` sidecars for SM90/100 dynamic MXFP8 conversion — **ignored on SM 8.0**), **59,392 `U8`** (46.22 GiB: 28 MoE + 1 MTP × 512 experts × `w1`/`w2` packed MXFP4 E2M1 + UE8M0 block-32 scales). |
| Context & tokenizer | 1,048,576 tokens; vocab 262,144 (`tekken.json` **v15**, 1,000 special tokens incl. `[MODEL_SETTINGS]`/`[/MODEL_SETTINGS]` ranks 36–37, `[THINK]`/`[/THINK]` ranks 34–35, `[ARGS]`/`[CALL_ID]`/`[TOOL_CONTENT]` ranks 32, 33, 19). |
| Extras (Phase 2) | MTP drafter (1 layer, depth 3, single-stream Sparse-MQA + shortcut latent MoE, `1.75 GiB` native MXFP4+BF16; shares target `tok_embeddings` & `output`); Pixtral-style Vision ViT (30 layers, `d=2048`, patch 14, max 1540, `3.08 GiB` BF16). |
| Sampling & License | `temperature=1.0`, `top_p=1.0`, `min_p=0.005`; reasoning effort `low`/`high`/`max` (default `high`). Mistral 5 Ecosystem Open-Weight License (modified MIT; commercial MaaS or >$1B revenue requires separate agreement). |

### Exact Equations Reference (from vLLM PR #75326)

1. **Wide residual (`num_residuals=3`, `max_forget=0.1`):**
   - Read: `x = sum_{s=0..2} sigmoid(read_logit[s]) * streams[:, s, :]` → `RMSNorm(x, w, eps=1e-5)`
   - Write: `streams[:, s, :] = (1 - 0.1 * sigmoid(-retention_logit[s])) * streams[:, s, :] + (2 * sigmoid(write_logit[s])) * update`
2. **Shortcut MoE block order (`ME` / `*E`):**
   - Before mixer writes: read `mixer_in` (`attention_connection.reader` + `attention_norm`) AND read `shortcut_in` (`shortcut_moe_reader` + `shortcut_moe_pre_norm`).
   - Run mixer (`GDP` or `DSA`) → write `mixer_out` via `attention_connection.writer`.
   - Read `ffn_in` (`ffn_connection.reader` + `ffn_norm`).
   - Routed experts use `shortcut_in` (pre-mixer); shared expert uses `ffn_in` (post-mixer).
   - Write `routed_out + shared_out` via `ffn_connection.writer`.
3. **Clamped squared ReLU (`scale=16.0`):** `y = relu(16.0 * tanh(x_f32 / 16.0))^2`.
4. **GDP `o_norm` (`norm_before_gate=False`, `silu`):** per head `h` (`group_size=64`), `y = RMSNorm(x * silu(gate)) * w[h*64..(h+1)*64]`. (**Different from GLM's `breadgin_rmsnorm_gated_bf16`, which is `RMSNorm(x) * w * sigmoid(gate)` with shared `[head_dim]` weight!**)

---

## 2. Machine constraints (verified from `evidence/hardware.json` & `df -h`)

- 4× NVIDIA CMP 170HX (GA100, **SM 8.0**), 64 GiB HBM2e each (~1.5 TB/s/card), BF16/FP16 Tensor Cores, **no native FP8 or FP4 Tensor Cores** (register dequant to BF16/FP16).
- **PCIe Gen2 ×4 active** (`pcie_gen_current=2`, `pcie_width_current=4`, ~2 GB/s; link max ×16), all PHB, P2P disabled → PP4 with XferLink is optimal. Cross-stage payload is `S × 3 × 3072 × 2 = 18 KiB/token` (~9 µs/hop at decode, smaller than GLM's 32 KiB/token).
- 6c/12t i7-5930K, 62 GiB RAM — fine for mmap'd streaming shard loads (avoid `std::fs::read` on full 18.6 GiB shards).
- Disk: **34 GiB free** on `/` (97% full). Keep build artifacts lean (`cargo clean -p ...` / avoid duplicate weight copies).
- **Production constraint:** `breadgin` serves GLM-5.3-Flash on port 8000, occupying ~60 GiB/GPU. Never kill it from agent work; all port work stays on branch `nemochonk-port`; GPU testing only during an agreed maintenance window.

---

## 3. Why not vLLM (confirmed 2026-12-18)

- vLLM stable 0.35.0 cannot load the model (`Mistral DSA requires MLA + MoE`).
- Upstream PR [vllm-project/vllm#75326](https://github.com/vllm-project/vllm/pull/75326) (head `b4ba5f85`, open/unmerged, 57 files, +12k LoC) **explicitly rejects SM 8.0 in multiple places**:
  - `MistralLarge5QuantConfig.get_min_capability() == 90` (Hopper+)
  - `MistralSparseMQABackend.supports_compute_capability()` requires `major in (9, 10)`
  - cuDNN Frost GDP prefill requires SM100; FlashInfer CutEDSL MXFP4 tactics only cover B200/B300.
- Conclusion: native `breadgin` is the right SM 8.0 serving path, and PR #75326 serves as our exact mathematical reference for parity verification.

---

## 4. Engine reuse & gap map (verified against codebase)

| Component | Existing code | Reuse / Work needed for NemoChonk |
|---|---|---|
| Linear projections & embeddings | `breadgin_embedding_bf16`, `breadgin_linear_bf16` (cuBLAS + `bf16_v2` GEMV), `breadgin_linear_bf16_to_f32` | **Reuse as-is.** All non-expert weights are already BF16 on disk. |
| Norms & misc | `breadgin_rmsnorm_bf16`, `breadgin_layernorm_bf16`, `breadgin_add_bf16`, `breadgin_argmax_*` | **Reuse as-is.** Add tiny `nemochonk_clamped_relu2_bf16` kernel (~15 LoC). |
| Wide residual (3-stream) | `breadgin_mhc_*` (`H=4`, Sinkhorn) | **New lightweight kernel** (~40 LoC): fused write+read+RMSNorm with 3 scalar logits (much simpler than Sinkhorn mHC); reuse `breadgin_mhc_expand_bf16(..., H=3, D=3072)` for initial stream repeat! |
| MoE Router | `moe_router_topk_kernel` (`breadgin_kernels.cu` L9993) | **Reuse almost as-is!** Shared mem already sized `512` experts / `16` top-k, already implements `sigmoid + bias` + renorm × `routed_scale`. Verify `fast_sigmoid` precision & optional `expert_hist`. |
| MoE Experts (512 × MXFP4, latent 768→4096→768) | `breadgin_moe_w4a16_marlin_gpu` (INT4 3-matrix SwiGLU) | **New kernel required** — **there is NO grouped BF16 MoE kernel in-tree.** Build native **packed-MXFP4 2-matrix clamped-ReLU² MoE kernel** (in-register FP4 E2M1 LUT + UE8M0 scale decode; reuse GPU expert-dedup pattern). |
| GDP linear attention (32 layers) | `breadgin_causal_conv1d_silu_bf16`, `breadgin_kda_*` | **Reuse `breadgin_causal_conv1d_silu_bf16`** per Q/K/V (widths differ: 3072/9216/4608). **New kernels**: (1) `nemochonk_gdp_gates` (FP32 softplus log-decay + beta sigmoid), (2) `nemochonk_gdp_recurrent` (decode + prefill, 3 Householder steps, scalar decay, `H=24, d_k=128, d_v=64`, FP32 state `32 KiB/head` fits in smem!), (3) `nemochonk_rmsnorm_gated_mamba2_bf16` (`norm_before_gate=False`, SiLU, per-channel `[1536]` weight). |
| DSA Sparse MQA (8 layers) | `breadgin_dsa_*`, `breadgin_mla_sparse_attn` | **New kernels** (simpler than GLM MLA — no absorb/unabsorb, no kpool/APE): (1) token-level NoPE lightning indexer (`4×128`, top-2048), (2) Sparse MQA attention (`16 Q × 256`, `1 KV × 256`, top-2048, BF16 KV cache). |
| PP4 Pipeline & KV Pool | `crates/engine/src/pipeline.rs` (3.4k LoC) | **Parameterize / parallel NemoChonk runner**: 40 blocks across 4 stages (balanced `20/16/16/20` slots), `hc_mult=3`, `hidden=3072`, GDP state + BF16 Sparse-MQA KV cache. |
| Server / CLI / Profiler | `crates/server/src/main.rs`, `backend_adapter.rs`, `crates/profiler` | **Moderate refactor (not zero-touch)**: `main.rs` holds `Arc<PipelineEngine>` and `Arc<Glm5Tokenizer>` directly in `AppState` (only `infer-kit` uses `InferenceBackend`), and `breadgin-profiler` hardcodes `NUM_ROUTED_LAYERS=42, NUM_EXPERTS=288`. Add a clean `EngineKind` enum dispatch in `server` and parameterize profiler dims. |
| Tokenizer & Chat Template | `tools/tekken_to_tokenizer.py`, `nemochonk/chat.rs` | Tokenizer conversion **done & verified (20/20 round-trip)**. Chat template **needs v15 update** (`[MODEL_SETTINGS]`, `[THINK]`/`[/THINK]`, `[TOOL_CALLS]`/`[CALL_ID]`/`[ARGS]`/`[TOOL_CONTENT]`). |

---

## 5. Key design decisions (updated)

1. **Native Packed-MXFP4 MoE in Phase 1 (with BF16 CPU/single-layer oracle for parity).**
   - Exact text-only VRAM (excluding Vision `3.08 GiB` & MTP `1.75 GiB`):
     - **Native MXFP4 experts + BF16 rest:** **53.94 GiB total** (~12.5–14.5 GiB/GPU on PP4 → **~50 GiB/GPU free**!).
     - **Full BF16 dequant:** **177.31 GiB total** (~43–45 GiB/GPU balanced, or 49.5 GiB/GPU under 18/18/18/18).
   - Because the engine has **no existing grouped BF16 MoE kernel**, writing a native packed-MXFP4 2-matrix clamped-ReLU² MoE kernel costs almost the same effort as a BF16 MoE kernel (~40 extra lines for 16-entry FP4 LUT + UE8M0 exponent decode), while delivering **3.3× smaller VRAM** and **~3.7× faster MoE decode** (~8.8 GiB total active bytes/token vs ~11.4 GiB; ~165 tok/s B=1 HBM ceiling on 1.5 TB/s/GPU, ~300+ tok/s with Phase 2 MTP).
   - Keep `dequant_mxfp4_to_bf16` in `safetensors_ext.rs` for the CPU reference oracle and single-layer GPU parity checks.
   - *Bonus:* At 53.94 GiB total, native MXFP4 even fits on **1× 64 GiB CMP 170HX** for single-slot serving (~56.5 GiB at 1M ctx), though PP4 remains primary for multi-slot KV, Vision, MTP, and pipelined concurrency.

2. **MoE-balanced PP4 split: `20 / 16 / 16 / 20` slots (`11 / 9 / 9 / 11` decoder blocks).**
   - Every split lands cleanly on a decoder-block boundary (never splits `M-`, `ME`, or `*E`):
     - **Stage 0 (slots `0..20`, B00–B10):** 9 GDP, **2 DSA**, **7 MoE**, 2 dense + `tok_embeddings` (+ Phase 2 Vision) → **14.5 GiB** MXFP4 (`45.0 GiB` BF16)
     - **Stage 1 (slots `20..36`, B11–B19):** 7 GDP, **2 DSA**, **7 MoE**, 0 dense → **12.5 GiB** MXFP4 (`43.0 GiB` BF16)
     - **Stage 2 (slots `36..52`, B20–B28):** 7 GDP, **2 DSA**, **7 MoE**, 0 dense → **12.5 GiB** MXFP4 (`43.0 GiB` BF16)
     - **Stage 3 (slots `52..72`, B29–B39):** 9 GDP, **2 DSA**, **7 MoE**, 2 dense + `wide_residual_readout` + `norm` + `output` (+ Phase 2 MTP) → **14.5 GiB** MXFP4 (`45.0 GiB` BF16)
   - Compare against original `18/18/18/18` (`6/8/8/6` MoE → 39.2 / 49.5 / 49.5 / 39.2 GiB BF16): `20/16/16/20` balances both MoE compute and DSA KV cache identically across all 4 GPUs.

3. **BF16 KV cache easily supports FULL 1M context on day one.**
   - Only **8 DSA layers** (2 per GPU) with **1 MQA KV head** (`d=256`) + indexer K (`d=128`):
     - Per token per DSA layer (BF16): `(256 + 256 + 128) × 2 B = 1,280 B/tok/layer`.
     - Per GPU (2 DSA layers): **2.5 KiB/tok/GPU** → **2.56 GiB/GPU for 1,048,576 tokens**!
   - GDP state per slot per GPU (7–9 GDP layers): `9 × (24×64×128×4 B + 16896×3×2 B) ≈ 7.8 MiB/slot/GPU` (constant in context length).
   - With ~48 GiB/GPU free under native MXFP4, even 4 concurrent 1M-context slots use only ~10.3 GiB/GPU in BF16. FP8 KV/indexer is strictly an optional Phase 2 bandwidth optimization.

4. **Strict isolation from GLM-5.3-Flash.**
   - All NemoChonk Rust code stays in `crates/engine/src/nemochonk/`, CUDA kernels in `cuda/nemochonk_kernels.cu` (or dedicated section linked into `libbreadgin_sm80.a`), and server dispatch via an `EngineKind` enum. GLM-5.3-Flash path remains byte-identical.

5. **Validation strategy (CPU oracle first → short GPU maintenance window).**
   - Build a CPU-only single-layer / full-block reference oracle (`nemochonk/cpu_oracle.rs`) implementing the exact equations from §1 and verify against real weights (layers 0, 1, 5, 7) on CPU before touching GPUs.
   - In the Phase 1 maintenance window: (1) per-op CUDA kernel parity vs CPU oracle (`<1e-3` rel err in BF16 / `<1e-5` in FP32 states), (2) full 40-block greedy decode parity & sanity benchmarks (coding/reasoning/tool-call prompts).

---

## 6. Phases

### Phase 0 — CPU-only foundations (done in commits `9479f02`..`d616654`, 39/39 tests passing)
- [x] `nemochonk/config.rs`: serde from `params.json` + validation
- [x] `nemochonk/safetensors_ext.rs`: MXFP4 + FP8 e4m3 block-32 UE8M0 dequant + real-expert verification
- [x] `nemochonk/weights.rs`: 72-slot classification (`CANONICAL_SLOT_KINDS`) + real 60,861-tensor index verification
- [x] `tools/tekken_to_tokenizer.py` + `metadata/nemochonk/tokenizer.json`: tekken → HF `tokenizer.json` (262,144 vocab, 20/20 round-trip)
- [x] `nemochonk/chat.rs`: initial Mistral chat template + golden tests
- [x] `cargo test -p breadgin-engine nemochonk` green (36 unit + 3 real-snapshot ignored tests)

### Phase 0.5 — Audit fixes & CPU oracle (done, CPU-only, 49/49 tests passing)
- [x] **Fixed `nemochonk/chat.rs` for tekken v15:** verified byte-for-byte against `mistral-common` `InstructTokenizerV15` + `test_v15.py` (`[MODEL_SETTINGS]{"reasoning_effort": "..."}[/MODEL_SETTINGS]`, `[THINK]`/`[/THINK]` splitter, `[TOOL_CALLS]{name}[ARGS]{json}` & raw `[TOOL_RESULTS]` serializer/parser, all 16 special-token IDs verified against `metadata/nemochonk/tokenizer.json`).
- [x] **Fixed `nemochonk/weights.rs`:** added `attention_connection.*` to `SlotKind::FullDsaMoe` expected suffixes, added strict unexpected-layer-tensor rejection, switched `PP4_SPLITS` to balanced block-aligned `[20, 16, 16, 20]` (7 MoE + 2 DSA per stage, verified against all 60,861 real tensors).
- [x] **Tightened `nemochonk/config.rs`:** strongly typed & validated `residual.wide_residual` (`num_residuals=3`, `max_forget=0.1`), `ffn_type="squared_relu"`, `squared_relu_tanh_clamp_scale=16.0`, `shortcut_moe_pos1=true`, `expert_latent_rms_norm=true`, `routed_scale=3.16`, `router_bias_space="score"`, plus `decoder_blocks()` (40 blocks).
- [x] **Cleaned up `nemochonk/safetensors_ext.rs`:** removed dead-code warning and added streaming header-seek `read_safetensor_raw` (<10 ms vs 38 s).
- [x] **Added `nemochonk/cpu_oracle.rs`:** pure-CPU FP32/BF16 reference oracle for WideResidual, ClampedReLU2, GDP (3-Householder + Mamba2 gated norm), DSA-MQA + Lightning Indexer, MoE router, and packed MXFP4 matmul, validated against real Block 0 (slots 0+1) and Slot 5 weights.
- [x] **Documented full spec in [NEMOCHONK_ARCH_SPEC.md](file:///home/chleba/glm5.3-flash-sm80/docs/NEMOCHONK_ARCH_SPEC.md).**

### Phase 1 — GPU kernels & PP4 serving (COMPLETE & GPU-verified 2026-12-18)
- [x] **Core CUDA kernels (`cuda/nemochonk_kernels.cu`, `sm_80` cubin SASS verified via `cuobjdump`):**
  - `nemochonk_wide_residual_read_rmsnorm_bf16` / `read2_rmsnorm` / `write_bf16`
  - `nemochonk_clamped_relu2_bf16` (`relu(16 * tanh(x / 16))^2`)
  - `nemochonk_rmsnorm_gated_mamba2_bf16` (`RMSNorm(x * silu(gate)) * w`, `group_size=64`, per-channel `[1536]` weight)
  - `nemochonk_gdp_gates_f32` + `nemochonk_gdp_recurrent_bf16` (register-resident `d_k=128, d_v=64`, 3 Householder steps, FP32 state)
  - `nemochonk_dsa_append_caches_bf16` + `nemochonk_dsa_indexer_topk_bf16` (NoPE `4×128`, 4-pass radix top-2048) + `nemochonk_sparse_mqa_attn_bf16` (16×256 Q, 1×256 KV, online softmax)
  - `nemochonk_moe_mxfp4_clamped_relu2_bf16` (native packed MXFP4 E2M1 + IEEE UE8M0 in-register decode, 512 experts, top-10, `768→4096→768`, deterministic zero-atomic W2 reduction)
- [x] **PP4 runner (`nemochonk/model.rs` + `nemochonk/pipeline.rs`):** 40-block 4-stage pipeline (`20/16/16/20`), zero-copy mmap H2D loader (direct MXFP4 + BF16, ignoring `qscale_weight`), auto-sized BF16 KV up to 1M ctx, per-slot GDP + DSA caches, live prefix matching, expert histogram telemetry, clean worker-join `Drop`.
- [x] **Server/CLI/Profiler wiring:** auto-detect `params.json` + `consolidated.safetensors.index.json` in `crates/server/src/main.rs` → isolated `crates/server/src/nemochonk_server.rs` (OpenAI SSE + non-streaming `/v1/chat/completions`, `/v1/completions`, `reasoning_effort`, `[THINK]`, v15 tool calls, `/api/telemetry`, plus `NemoChonkBackend` for `infer-kit`) + parameterized `breadgin-profiler` (`new_with_moe_shape`).
- [x] **GPU kernel parity gate (`gpu_block0_and_slot5_parity_vs_cpu_oracle`):**
  - Prefill (`S=2`): Block 0 (GDP + Dense) `cos=1.000000, rel_l2=0.00009, max_abs=0.00391`; Block 3 (DSA + Shortcut MXFP4 MoE) `cos=1.000000, rel_l2=0.00028, max_abs=0.00391`
  - Decode (`S=1`): Block 0 `cos=0.999999, rel_l2=0.00119, max_abs=0.00781`; Block 3 `cos=1.000000, rel_l2=0.00033, max_abs=0.00391`
  - Caught & fixed `GdpLayerState` conv state sizing (`[C, K]` = 4 for `breadgin_causal_conv1d_silu_bf16` vs `[C, K-1]`).
- [x] **4-GPU end-to-end CLI & OpenAI HTTP/SSE validation (4× CMP 170HX, PCIe Gen2 ×4):**
  - **Load time:** `14.10s–14.60s` warm page-cache (`132.7s` cold disk) for 53.94 GiB native MXFP4+BF16 across 4 GPUs.
  - **VRAM (2× 1,048,576-token BF16 KV slots):** `23.9 / 21.8 / 21.8 / 23.9 GiB` used (**>41 GiB free per GPU**); CLI 1× 4K slot: `18.3 / 16.3 / 16.3 / 18.3 GiB`.
  - **Decode speed (unoptimized Phase 1, pre-CUDA-Graphs, pre-MTP):** `26.05–26.71 tok/s` (`ttft=478.5 ms` SSE on short prompt); `619 ms` CLI prefill.
  - **End-to-end checks passed:** CLI greedy decode (`25 primes are below 100.`), clean exit 0, `/health`, `/v1/models`, `/api/telemetry`, non-streaming `reasoning_effort` (`low` & `high`) with `[THINK]...[/THINK]` → `reasoning_content` split, streaming SSE (`[DONE]`), tekken v15 tool calling (`finish_reason="tool_calls"`, `get_weather({"city":"Prague","unit":"celsius"})`), and 3,038-token needle-in-a-haystack (`CHONK-4291` / `4291`, exercising DSA top-2048 radix selection; ~71 tok/s unoptimized prefill → Phase 2 grouped MXFP4 prefill target).

### Phase 2 — Performance (COMPLETE 2026-12-18) & Multimodal/Dashboard
- [x] **Prefill MXFP4 Tensor Core kernel + Register-LUT Decode MXFP4 + Split-K MQA (`cuda/nemochonk_kernels.cu`):**
  - Eliminated SM 8.0 constant-cache serialization via 1-register bit-table FP4 E2M1 decode (`0xC8643210u`).
  - Decode (`S < 16`): 128-bit `uint4` vectorized W1 + parallel split-expert zero-skip W2 (`815 µs → 109 µs`, **7.5× faster**).
  - Prefill (`S >= 16`): single-launch GPU-bucketed BF16 WMMA `16×16×16` Tensor Core MXFP4 MoE (`212,045 µs → 4,409 µs` at `S=512`, **48.1× faster**; **1.000000 cosine parity** vs CPU oracle).
  - Split-K (`splits=8`) Sparse MQA attention for `S <= 4` (`688 µs → 204 µs` at `past=3000`, **3.4× faster**).
- [x] **Per-slot CUDA Graphs (`S=1` decode & `S=4` MTP verify):** device-scalar `d_past_len` DSA kernels (`0..1M` ctx without re-capture) + device-scalar `d_prev_accept` speculative GDP rollback/commit (`nemochonk_gdp_recurrent_spec_d_bf16` + `breadgin_causal_conv1d_silu_spec_d_bf16`). Non-spec decode jumped **`26.05 → 59.99 tok/s`** (**2.3×**).
- [x] **MTP depth-3 speculative decoding (`mtp_layers.0.*`, 1.75 GiB MXFP4+BF16 on GPU 3):** single-stream Sparse-MQA + Shortcut Latent MXFP4 MoE + `mtp_norm_{e,h}` / `mtp_linear` / `mtp_norm`, 1-graph combined draft steps 1&2 (zero inter-step sync), exact greedy & unbiased stochastic verification, and clean `CommitSpec` GDP/MTP sync.
  - **Measured end-to-end (4× CMP 170HX, 2× 1M-ctx slots, VRAM `24.0 / 21.9 / 21.9 / 30.4 GiB`):**
    - **3,038-token prefill:** `43.89 s (71 tok/s)` → **`2.34 s (1,295.7 tok/s)`** (**18.2× faster**), `CHONK-4291` retrieved.
    - **TTFT (short prompt):** `478.5 ms` → **`94.8–104.8 ms`** (**4.8× faster**).
    - **Decode B=1:** **`91.3–93.1 tok/s`** on structured math/reasoning (**3.38 tok/step**, 79.7% draft acceptance, **3.5× faster** than baseline); **`65.1–69.0 tok/s`** greedy long-reasoning; **`48.9 tok/s`** stochastic `temp=0.6`.
- [x] **Vision encoder (`nemochonk/vision.rs`, GPU-verified 2026-12-18):** 30-layer Pixtral-style BF16 ViT (`d=2048, H=16, d_head=128, inter=6144` SwiGLU, `3.08 GiB` on GPU 0), 2D interleaved complex RoPE, bidirectional MHA (`nemochonk_vit_mha_d128_bf16`), `pre_mm_projector_norm`, exact `[D, 2, 2]` unfold `patch_merger` (`8192→2048`), tanh-approx GELU `vision_language_adapter` (`2048→3072`), OpenAI `image_url` + CLI `--image` wiring (`683.1 ms` total image+prompt prefill, `60.11 tok/s` decode, accurately identified shapes/colors/positions on first run).
- [x] **Web `/dashboard` integration (`dashboard.rs` + `nemochonk_server.rs`, GPU-verified 2026-12-18):**
  - `DashboardHub::start_nemochonk` + `DashboardSource` enum (GLM-5.3-Flash path unchanged).
  - Non-contiguous MoE `layer_ids` mapping renders NemoChonk's exact **`28 × 512` live MoE expert heatmap** (verified all 28 rows active, 80,640 hits), dynamic stage dividers, `E0 → E511` X-axis, `MTP-3` speculation KPI (`3.36 tok/step`), `Pixtral ViT (30L BF16)` pill (`61.6 ms`/img), live 4-GPU VRAM/util/temp/power cards, and 40-block `GDP`/`DSA` wave grid.
  - Full-stack VRAM (53.94 GiB MXFP4+BF16 + 3.08 GiB ViT + 3.3 GiB MTP-3 + 2× 1M-ctx BF16 KV): `27.2 / 21.9 / 21.9 / 30.4 GiB` (34.5–43.0 GiB free per GPU).
- [x] **Concurrent 4-GPU pipeline parallelism & high-slot 1M-ctx auto-sizing (GPU-verified 2026-12-18):**
  - Double-buffered pinned host `XferLink` with per-buffer backpressure permits (`acquire_write` / `release_read`), atomic FIFO stage enqueue (`enqueue_mu`), per-slot `MtpSlotState.h_verify`, and per-slot `StageSlotCache.active_img_embeds` eliminate inter-slot contention so all 4 GPUs execute independent requests simultaneously.
  - Tightened auto-sizer (`24 GiB` GPU 3 reserve with MTP-3, `3,840 B/tok` across 2 target + 1 MTP DSA layers + `40 MiB/slot` GDP state) maximizes free VRAM across `--max-num-seqs 1..32`.
  - **Live 8-slot × 1,048,576-ctx stress test (8,388,608 live KV tokens, full stack ViT + MTP-3):**
    - **VRAM:** `42.9 / 37.5 / 37.5 / 53.8 GiB` used across GPUs 0–3 (`~11.5 GiB` headroom on GPU 3).
    - **Peak throughput (greedy MTP-3 code):** `N=1`: **`91.9 tok/s`** → `N=4`: **`208.9 tok/s`** aggregate (`52.2–61.6 tok/s` per stream) → `N=8`: **`221.4 tok/s`** aggregate (`27.7–32.1 tok/s` per stream simultaneously).
    - **Reasoning throughput (thinking enabled):** `N=1`: `64.8 tok/s` → `N=4`: **`187.5 tok/s`** aggregate (`2.89×` scaling) → `N=8`: **`187.5 tok/s`** aggregate.
    - **8-way mixed concurrency (3 greedy + 2 stochastic `temp=0.6` + 1 SSE stream + 2 simultaneous Pixtral ViT `image_url`):** 8/8 HTTP 200, **`165.4 tok/s`** aggregate, exact math (`1952`) & vision isolation (red circle left / blue square right), zero deadlocks.
- [x] **Phase 2.5 — Full-Stack Turbo Pass (`__dp4a` INT8 draft LM head, fused QKV, side-stream MoE, `B=2` micro-batching, pipelined prefill, balanced `[20, 18, 18, 16]` — GPU-verified 2026-12-18):**
  - **CUDA kernels (`cuda/nemochonk_kernels.cu`):** hardware `__dp4a` INT8×INT8 `lm_head` + fused argmax (`0.55 ms`/draft, 3 KiB smem, 100% SM occupancy; exact BF16 Tensor Core `lm_head` preserved for target verification), decode-once grouped unique-expert MXFP4 (`2 <= S <= 7`) + WMMA Tensor Core MXFP4 lowered to `S >= 8`, barrier-free warp-independent 3-Householder GDP scan (`0 __syncthreads()`/tok), shared-K multi-query DSA indexer (`4×–8×` less HBM traffic), Split-K MQA extended to `S <= 16`, vectorized fused-projection split kernels.
  - **Model & Pipeline (`weights.rs`, `model.rs`, `pipeline.rs`):** rebalanced `PP4_SPLITS = [20, 18, 18, 16]` equalizing all 4 GPUs (`7.89 / 8.24 / 8.10 / 7.29 ms` per step), vertically fused GDP (`[18528, 3072]`) & DSA (`[4752, 3072]`) input projections (zero extra VRAM), side-stream shared-expert overlap inside CUDA Graphs, 100% graphed MTP Step `0..K-1` + fused GPU-3 greedy verify+draft, pipelined multi-chunk prefill, and opportunistic **`B=2` continuous micro-batching CUDA Graphs** (`s_total = 8` WMMA).
  - **Verified parity:** `cos = 1.000000` (Block 0 & Block 3 prefill/decode/WMMA), 67/67 workspace unit tests passing.
  - **Verified live 8× 1M-ctx benchmarks (VRAM `43.1 / 40.0 / 40.0 / 50.2 GiB`, `15.3 GiB` headroom on GPU 3):**
    - `N = 1`: **`95.1 tok/s`**
    - `N = 2` (`B=2`): **`177.9 tok/s`** aggregate (`93.8 + 89.0 tok/s` per stream, `1.87×` scaling)
    - `N = 4`: **`288.6 tok/s`** aggregate (`+38.2%` vs `208.9`, `72.2–86.4 tok/s` per stream)
    - `N = 8`: **`301.4 tok/s`** aggregate *(peak **`341.4 tok/s`**)* (`+36.1%` vs `221.4`, `37.7–44.0 tok/s` per stream across all 8 users!)
    - 3K-token pipelined prefill: **`3,382.9 tok/s` (`757.9 ms` TTFT)** (`+2.61×` vs `1,295.7 tok/s`), `CHONK-4291` retrieved.
- [ ] **Optional FP8 KV cache + FP8 indexer** & single-GPU serving mode (`--tp 1 --pp 1`).

---

## 7. Risks & mitigations

- **Mistral tekken v15 chat/tool/`reasoning_effort` format:** `[MODEL_SETTINGS]`, `[THINK]`, `[ARGS]`, `[TOOL_CALLS]` exact wire format is now verified against `mistral-common` `InstructTokenizerV15` + `test_v15.py` and covered by golden + real-tokenizer tests; keep an eye on streaming partial-tag boundaries when wiring the server SSE parser in Phase 1.
- **GDP numerics (FP32 state, FP32 beta, 3-Householder ordering, `o_norm` gate order):** BF16 beta rounding snaps `>0.998 → 1.0`, and `norm_before_gate=False` + SiLU differs from GLM KDA. *Mitigation:* keep GDP state, log-decay, and beta strictly FP32; validate against `cpu_oracle.rs` on real layer 0/7 weights.
- **Disk headroom (~34 GiB free on `/`):** incremental CUDA + Rust release builds need ~5–10 GiB; never materialize BF16-dequantized weights on disk. *Mitigation:* stream mmap directly to GPU H2D, keep `target/` lean.
- **Production uptime:** GLM-5.3-Flash owns all 4 GPUs on port 8000. *Mitigation:* complete all Phase 0.5 + CUDA compile checks on CPU; batch GPU verification into scheduled maintenance windows (`tools/maintenance_window.sh`).
- **License:** Mistral 5 Ecosystem Open-Weight License — review before any external MaaS or >$1B-revenue commercial deployment.
