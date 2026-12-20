# NemoChonk-Nano-95B (`mistral_large5`) — Detailed Architecture, Wire-Format & SM 8.0 Kernel Spec

Verified 2026-12-18 against:
- Real HuggingFace snapshot `734979ee6f2e51b194a223139ce58b00f7a6dde2` (`params.json`, `consolidated.safetensors.index.json`, all 4 shard headers + sampled weight bytes, `tekken.json` v15)
- Upstream vLLM reference PR [`vllm-project/vllm#75326`](https://github.com/vllm-project/vllm/pull/75326) (`b4ba5f85`)
- Upstream `mistralai/mistral-common` (`InstructTokenizerV15` + `tests/unit/tokens/tokenizers/instruct/test_v15.py`)
- This engine (`breadgin`: `crates/engine`, `crates/server`, `cuda/breadgin_kernels.cu`, `evidence/hardware.json`)

Companion roadmap: [NEMOCHONK_PORT_PLAN.md](file:///home/chleba/glm5.3-flash-sm80/docs/NEMOCHONK_PORT_PLAN.md).

---

## 1. Sublayer Pattern → 40 Decoder Blocks & Balanced PP4 Split

`params.json` specifies `n_layers = 72` and:
```text
hybrid_layer_pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
```

Each character is a Megatron sublayer index `0..71`. Mixers (`M` = GDP, `*` = DSA Sparse MQA) start a decoder block; an immediately following FFN (`-` = Dense, `E` = Shortcut Latent MoE) belongs to that same block. This collapses 72 sublayers into **40 decoder blocks** (`B00..B39`):

| Block type | Pattern | Count | Checkpoint weight placement |
|---|---|---|---|
| GDP + Dense FFN | `M-` | 4 (`B00, B01, B38, B39`) | Mixer in `M` slot (`0, 2, 68, 70`); dense FFN in `-` slot (`1, 3, 69, 71`) |
| GDP only (no FFN) | `M` | 8 (`B02, B06, B11, B16, B21, B26, B31, B35`) | Mixer in `M` slot (`4, 11, 20, 29, 38, 47, 56, 63`) |
| GDP + Shortcut MoE | `ME` | 20 | **Both** mixer and MoE in `M` slot; `E` slot has 0 tensors |
| DSA + Shortcut MoE | `*E` | 8 (`B03, B07, B12, B17, B22, B27, B32, B36`) | **Both** DSA and MoE in `*` slot (`5, 12, 21, 30, 39, 48, 57, 64`); `E` slot has 0 tensors |

Canonical 72-slot weight classification (`nemochonk::CANONICAL_SLOT_KINDS`):
```text
GDGDGX_F_F_GX_F_F_F_GX_F_F_F_GX_F_F_F_GX_F_F_F_GX_F_F_F_GX_F_F_GX_F_GDGD
```
(`G` = 12 GDP-only slots, `F` = 20 GDP+MoE slots, `X` = 8 DSA+MoE slots, `D` = 4 dense-FFN-only slots, `_` = 28 empty `E` spacer slots.)

### Balanced PP4 Split: `[20, 16, 16, 20]` slots (`11 / 9 / 9 / 11` blocks)

Every boundary lands cleanly between decoder blocks (`20`, `36`, `52`) and gives **every GPU exactly 7 MoE blocks and 2 DSA blocks**:

| Stage | Slot range | Blocks | GDP (`M`) | DSA (`*`) | MoE (`E`) | Dense (`-`) | Globals | Native MXFP4+BF16 | Full BF16 |
|---|---|---|---|---|---|---|---|---|---|
| 0 (GPU 0) | `0..20` | `B00..B10` (11) | 9 | **2** | **7** | 2 | `tok_embeddings` (+ Phase 2 Vision `3.08 GiB`) | **14.5 GiB** | 45.0 GiB |
| 1 (GPU 1) | `20..36` | `B11..B19` (9) | 7 | **2** | **7** | 0 | — | **12.5 GiB** | 43.0 GiB |
| 2 (GPU 2) | `36..52` | `B20..B28` (9) | 7 | **2** | **7** | 0 | — | **12.5 GiB** | 43.0 GiB |
| 3 (GPU 3) | `52..72` | `B29..B39` (11) | 9 | **2** | **7** | 2 | `wide_residual_readout`, `norm`, `output` (+ Phase 2 MTP `1.75 GiB`) | **14.5 GiB** | 45.0 GiB |
| **Total (text)** | `0..72` | **40** | **32** | **8** | **28** | **4** | — | **53.94 GiB** | **177.31 GiB** |

---

## 2. Exact Checkpoint Tensor Inventory & Dtypes (60,861 tensors, 58.94 GiB)

Observed dtypes across all 4 consolidated shards (`consolidated-00001..00004-of-00004.safetensors`):
- **`BF16`**: 1,328 tensors (`12.567 GiB`) — **all non-expert weights are already BF16.**
- **`F32`**: 141 tensors (`0.152 GiB`) — 28 `router_biases` `[512]` (used!) + 113 `*.qscale_weight` block-32 power-of-2 scales (verified `bmax / qscale_weight ∈ [226, 432] ≤ 448 = fp8_e4m3_max`; vLLM uses them only to quantize BF16 → MXFP8 on SM90/100; **SM 8.0 loads the BF16 `.weight` directly and ignores `qscale_weight`**).
- **`U8`**: 59,392 tensors (`46.219 GiB`) — 29 MoE layers (28 trunk + 1 MTP) × 512 experts × 4 tensors:
  - `experts.{e}.w1.weight`: `U8 [4096, 384]` (2 packed FP4 E2M1 nibbles/byte, low nibble = even column, logical `[4096, 768]`)
  - `experts.{e}.w1.weight_scale`: `U8 [4096, 24]` (UE8M0 `2^(b - 127)`, 1 scale per 32 input cols)
  - `experts.{e}.w2.weight`: `U8 [768, 2048]` (logical `[768, 4096]`)
  - `experts.{e}.w2.weight_scale`: `U8 [768, 128]` (1 scale per 32 input cols)
- **`F8_E4M3`**: **0 tensors.**

### Per-slot tensor schemas (all shapes verified against shards)

- **Globals:** `tok_embeddings.weight` `BF16 [262144, 3072]` (`1.5 GiB`), `wide_residual_readout.read_logit` `BF16 [3]`, `norm.weight` `BF16 [3072]`, `output.weight` `BF16 [262144, 3072]` (`1.5 GiB`).
- **GDP mixer (all 32 `M` slots: `G` and `F`):**
  - `attention_norm.weight` `BF16 [3072]`
  - `attention_connection.{reader.read_logit, writer.write_logit, writer.discount.retention_logit}` `BF16 [3]`
  - `attention.wq.weight` `BF16 [3072, 3072]` (`24 × 128`)
  - `attention.wk.weight` `BF16 [9216, 3072]` (`24 × 3 × 128`)
  - `attention.wv.weight` `BF16 [4608, 3072]` (`24 × 3 × 64`)
  - `attention.wo_gate.weight` `BF16 [1536, 3072]` (`24 × 64`)
  - `attention.wo.weight` `BF16 [3072, 1536]`
  - `attention.w_decay.weight` `BF16 [24, 3072]`, `attention.w_beta.weight` `BF16 [72, 3072]` (`24 × 3`)
  - `attention.q_conv1d.weight` `BF16 [3072, 4]`, `attention.k_conv1d.weight` `BF16 [9216, 4]`, `attention.v_conv1d.weight` `BF16 [4608, 4]`
  - `attention.decay.A_log` `BF16 [24]`, `attention.decay.dt_bias` `BF16 [24]`
  - `attention.o_norm.weight` `BF16 [1536]`
- **DSA mixer (all 8 `*` slots: `X`):**
  - `attention_norm.weight` `BF16 [3072]`
  - `attention_connection.{reader.read_logit, writer.write_logit, writer.discount.retention_logit}` `BF16 [3]`
  - `attention.wq.weight` `BF16 [4096, 3072]` (`16 × 256`), `attention.wk.weight` `BF16 [256, 3072]` (`1 × 256`), `attention.wv.weight` `BF16 [256, 3072]` (`1 × 256`), `attention.wo.weight` `BF16 [3072, 4096]` (+ ignored `qscale_weight` F32 sidecars)
  - `attention.indexer.q_input_norm.{weight, bias}` `BF16 [3072]`
  - `attention.indexer.wq_b.weight` `BF16 [512, 3072]` (`4 × 128`, + ignored `qscale_weight`)
  - `attention.indexer.wk.weight` `BF16 [128, 3072]`, `attention.indexer.k_norm.{weight, bias}` `BF16 [128]`
  - `attention.indexer.weights_proj.weight` `BF16 [4, 3072]`
- **Dense FFN (4 `-` slots `1, 3, 69, 71`: `D`):**
  - `ffn_norm.weight` `BF16 [3072]`
  - `ffn_connection.{reader.read_logit, writer.write_logit, writer.discount.retention_logit}` `BF16 [3]`
  - `ffn.ffn.w1.weight` `BF16 [12288, 3072]`, `ffn.ffn.w2.weight` `BF16 [3072, 12288]` (+ ignored `qscale_weight`)
- **Shortcut Latent MoE (all 28 `F` and `X` slots):**
  - `ffn_norm.weight` `BF16 [3072]`, `ffn_connection.{reader.read_logit, writer.write_logit, writer.discount.retention_logit}` `BF16 [3]`
  - `shortcut_moe_pre_norm.weight` `BF16 [3072]`, `shortcut_moe_reader.read_logit` `BF16 [3]`
  - `gate.weight` `BF16 [512, 3072]`, `router_biases` `F32 [512]`
  - `routed_expert_down_proj.weight` `BF16 [768, 3072]`, `routed_expert_norm.weight` `BF16 [768]`, `routed_expert_up_proj.weight` `BF16 [3072, 768]`
  - `shared_experts.w1.weight` `BF16 [4096, 3072]`, `shared_experts.w2.weight` `BF16 [3072, 4096]` (+ ignored `qscale_weight`)
  - `experts.{0..511}.{w1,w2}.{weight,weight_scale}` `U8`

---

## 3. Exact Mathematical Specification (Forward Pass)

All matmuls use `Y = X @ W^T`. `rms_eps = 1e-5` everywhere except DSA indexer LayerNorms (`eps = 1e-6`). `round_bf16` denotes IEEE RNE rounding to BF16.

### 3.1 Embedding & 3-Stream Wide Residual
1. **Input expansion (Stage 0):** `x = tok_embeddings[token_ids]` (`[S, 3072] BF16`) → repeat across 3 streams: `streams[t, s, d] = x[t, d]` for `s ∈ {0, 1, 2}` (`[S, 3, 3072] BF16`).
2. **Read + RMSNorm:** given `read_logit [3]` and `norm_w [3072]`:
   ```text
   f_s = round_bf16(sigmoid(f32(read_logit[s])))
   mix[t, d] = sum_{s=0..2} f32(f_s) * f32(streams[t, s, d])
   mix_bf16  = round_bf16(mix)
   out[t, d] = round_bf16(f32(mix_bf16[t, d]) * rsqrt(mean_d(f32(mix_bf16[t, d])^2) + 1e-5) * f32(norm_w[d]))
   ```
3. **Write (`max_forget = 0.1`):** given `write_logit [3]`, `retention_logit [3]`, `update [S, 3072]`:
   ```text
   w_s = 2.0 * sigmoid(f32(write_logit[s]))
   r_s = 1.0 - 0.1 * sigmoid(-f32(retention_logit[s]))
   streams'[t, s, d] = round_bf16(f32(streams[t, s, d]) * r_s + f32(update[t, d]) * w_s)
   ```
4. **Final readout (Stage 3):** Read with `wide_residual_readout.read_logit` + `RMSNorm(norm.weight, 1e-5)` → `logits = h @ output.weight^T` in **FP32** (`unemb_logits_in_fp32 = true`).

### 3.2 Clamped Squared ReLU (`scale = 16.0`)
```text
clamped_relu2(x) = round_bf16( max(0.0, 16.0 * tanh(f32(x) / 16.0))^2 )
```

### 3.3 Dense FFN (`M-` blocks, slots `1, 3, 69, 71`)
```text
ffn_in = wide_read_rmsnorm(streams, ffn_connection.reader.read_logit, ffn_norm.weight, 1e-5)
h      = clamped_relu2(ffn_in @ w1^T, 16.0)        // [S, 12288]
out    = h @ w2^T                                  // [S, 3072]
streams = wide_write(streams, out, ffn_connection.writer)
```

### 3.4 Shortcut Latent MoE (`ME` and `*E` blocks, 28 layers)
**Critical ordering (`shortcut_moe_pos1 = true`):**
1. **Before** mixer writes to `streams`:
   - `mixer_in    = wide_read_rmsnorm(streams, attention_connection.reader.read_logit, attention_norm.weight, 1e-5)`
   - `shortcut_in = wide_read_rmsnorm(streams, shortcut_moe_reader.read_logit, shortcut_moe_pre_norm.weight, 1e-5)`
2. Run mixer (`GDP` or `DSA`) on `mixer_in` → `mixer_out`.
3. `streams = wide_write(streams, mixer_out, attention_connection.writer)`.
4. `ffn_in = wide_read_rmsnorm(streams, ffn_connection.reader.read_logit, ffn_norm.weight, 1e-5)`.
5. **Router (FP32 compute):**
   ```text
   logits = f32(shortcut_in) @ f32(gate.weight)^T             // [S, 512] FP32
   scores = sigmoid(logits)                                   // [S, 512] FP32
   keys   = scores + router_biases                            // bias_space = "score"
   topk_ids[t, 0..10] = argtopk(keys[t], k=10)                // tie-break: smaller expert id wins
   raw_w  = scores[t, topk_ids]
   topk_w = (raw_w / sum(raw_w)) * 3.16                       // norm_topk_prob=true, routed_scale=3.16
   ```
6. **Latent routed experts:**
   ```text
   z_in = shortcut_in @ routed_expert_down_proj.weight^T      // [S, 768] BF16
   z_out[t] = sum_{k=0..9} topk_w[t, k] * (clamped_relu2(z_in[t] @ W1[e_k]^T, 16.0) @ W2[e_k]^T)
   z_norm = RMSNorm(round_bf16(z_out), routed_expert_norm.weight, 1e-5) // [S, 768] BF16
   routed_out = z_norm @ routed_expert_up_proj.weight^T       // [S, 3072] BF16
   ```
   where each MXFP4 element is `fp4_e2m1(nibble) * 2^(scale_u8 - 127)` (`FP4_LUT = [0, 0.5, 1, 1.5, 2, 3, 4, 6]`, sign bit `nibble >> 3`, low nibble = even column).
7. **Shared expert (post-mixer input `ffn_in`):**
   ```text
   shared_out = clamped_relu2(ffn_in @ shared_experts.w1^T, 16.0) @ shared_experts.w2^T   // [S, 3072] BF16
   ```
8. **Write sum:** `streams = wide_write(streams, routed_out + shared_out, ffn_connection.writer)`.

### 3.5 GDP — Gated DeltaProduct (32 `M` layers)
Hyperparameters: `H = 24`, `d_k = 128`, `d_v = 64`, `U = num_householder = 3`, `K_conv = 4`, `lower_bound = None`.
State per layer per slot:
- `conv_state_q [3072, 3]`, `conv_state_k [9216, 3]`, `conv_state_v [4608, 3]` (BF16; `101.4 KiB`)
- `ssm_state [24, 64, 128]` (FP32; `768 KiB`) — stored as `[H, d_v, d_k]` (`S[h, j, i]`).

Forward pass on `x = mixer_in [S, 3072]`:
1. Projections:
   - `q = x @ wq^T` `[S, 3072]`, `k = x @ wk^T` `[S, 9216]`, `v = x @ wv^T` `[S, 4608]`, `gate = x @ wo_gate^T` `[S, 1536]`
   - `decay_raw = x @ w_decay^T` `[S, 24]`, `beta_raw = x @ w_beta^T` `[S, 72]`
2. Depthwise causal conv1d (`k=4`, zero-padded history, no bias) + SiLU independently on `q`, `k`, `v`, updating `conv_state_{q,k,v}`.
3. Reshape: `q [S, 24, 128]`, `k [S, 24, 3, 128]`, `v [S, 24, 3, 64]`, `beta_raw [S, 24, 3]`.
4. **Gates (strictly FP32!):**
   ```text
   softplus(z) = (z <= 20.0) ? ln(1 + exp(z)) : z
   g[t, h]       = -exp(f32(A_log[h])) * softplus(f32(decay_raw[t, h]) + f32(dt_bias[h]))
   beta[t, h, u] = sigmoid(f32(beta_raw[t, h, u]))     // NEVER round beta to BF16!
   ```
5. **Recurrence (3 Householder steps per token `t`, per head `h`, state `S [64, 128]` in FP32):**
   - L2-normalize `q[t, h]` (`eps = 1e-6`) and scale by `128^-0.5`: `q_hat = (q / sqrt(sum(q^2) + 1e-6)) * (1 / sqrt(128))`.
   - For `u = 0, 1, 2`:
     - L2-normalize `k[t, h, u]` (`eps = 1e-6`): `k_hat = k / sqrt(sum(k^2) + 1e-6)`.
     - If `u == 0`: `S *= exp(g[t, h])`. (For `u = 1, 2`: no decay, `exp(0) = 1`.)
     - `v_pred[j] = sum_i S[j, i] * k_hat[i]` (`j ∈ 0..64`)
     - `delta[j]  = beta[t, h, u] * (v[t, h, u, j] - v_pred[j])`
     - `S[j, i]  += delta[j] * k_hat[i]` (rank-1 delta update)
   - Read output after `u = 2`: `o[t, h, j] = sum_i S[j, i] * q_hat[i]` (`[S, 24, 64]`).
6. **Mamba2 gated output RMSNorm (`norm_before_gate = False`, `activation = "silu"`, `group_size = 64`):**
   ```text
   // For each token t, head h in 0..24, j in 0..64:
   u[j] = f32(o[t, h, j]) * silu(f32(gate[t, h, j]))
   y[t, h, j] = round_bf16( u[j] * rsqrt(mean_j(u[j]^2) + 1e-5) * f32(o_norm.weight[h * 64 + j]) )
   ```
   *(Contrast with GLM's `breadgin_rmsnorm_gated_bf16`, which normalizes BEFORE gating, uses sigmoid, and shares a `[head_dim]` weight across heads!)*
7. Output projection: `mixer_out = y @ wo^T` `[S, 3072]`.

### 3.6 DSA — DeepSeek Sparse MQA + Lightning Indexer (8 `*` layers)
Hyperparameters: `H_q = 16`, `H_kv = 1`, `d_head = 256`, `NoPE`, `attn_scale = 1/16`, `H_idx = 4`, `d_idx = 128`, `topk = 2048`, `indexer_eps = 1e-6`, **no KV sharing, no indexer sharing**.

Forward pass on `x = mixer_in [S, 3072]` at cache offset `past_len`:
1. Main QKV: `q = x @ wq^T` `[S, 16, 256]`, `k = x @ wk^T` `[S, 256]`, `v = x @ wv^T` `[S, 256]`. Append `k, v` to BF16 KV cache at `[past_len .. past_len + S)`.
2. Lightning Indexer:
   - `q_idx = LayerNorm(x, q_input_norm.weight, q_input_norm.bias, 1e-6) @ wq_b^T` → `[S, 4, 128]`
   - `k_idx = LayerNorm(x @ wk^T, k_norm.weight, k_norm.bias, 1e-6)` → `[S, 128]`; append to BF16 indexer K cache at `[past_len .. past_len + S)`.
   - `w_idx = (x @ weights_proj^T) * (128^-0.5 * 4^-0.5)` → `[S, 4]` FP32.
   - For each query `t` (global position `pos = past_len + t`):
     - If `pos + 1 <= 2048`: attend to all causal positions `0..=pos` directly (no pruning needed).
     - Else score every causal key `j ∈ 0..=pos`:
       ```text
       score(t, j) = sum_{h=0..3} w_idx[t, h] * max(0.0, dot(q_idx[t, h], k_idx_cache[j]))
       ```
       and select top-2048 indices `j`.
3. Sparse MQA Attention: for each query `t`, head `h ∈ 0..16`, over selected indices `J_t` (`|J_t| ≤ 2048`):
   ```text
   logits[h, j] = dot(q[t, h], K_cache[j]) * (1.0 / 16.0)
   probs[h, j]  = softmax_j(logits[h, j])
   out[t, h]    = sum_{j in J_t} probs[h, j] * V_cache[j]
   ```
4. Output projection: `mixer_out = out.reshape(S, 4096) @ wo^T` `[S, 3072]`.

---

## 4. Mistral Tekken v15 Chat, Reasoning & Tool-Call Wire Format

Verified directly against `mistral-common`'s `InstructTokenizerV15` + `test_v15.py` and NemoChonk's `tekken.json` (`version = "v15"`, `model_settings_builder.reasoning_effort = {values: ["low", "high", "max"], default: "high", accepts_none: true}`).

### Prompt serialization order
```text
<s>
[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT]                                   (optional; if system message present)
[AVAILABLE_TOOLS]{tools_json}[/AVAILABLE_TOOLS]                           (optional; if tools non-empty)
[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]             (optional; omitted if reasoning_effort is None)
[INST]{user_1}[/INST]{assistant_1}</s>
[INST]{user_2}[/INST]
```
Rules verified from `InstructTokenizerV13` / `InstructTokenizerV15`:
1. **`[MODEL_SETTINGS]` placement:** always emitted immediately **before the first `[INST]`**, **after** `[SYSTEM_PROMPT]` and `[AVAILABLE_TOOLS]` — even when there is **no** system message! JSON uses Python `json.dumps` spacing (`{"reasoning_effort": "high"}`).
2. **Assistant turn content order:**
   - Optional reasoning history: `[THINK]{reasoning_content}[/THINK]`
   - Optional visible text: `{content}`
   - Optional tool calls (v13/v15 — **NO `[CALL_ID]`**): for each call, `[TOOL_CALLS]{name}[ARGS]{arguments_json}` (multiple calls concatenate directly: `[TOOL_CALLS]t1[ARGS]{}[TOOL_CALLS]t2[ARGS]{}`).
   - Terminated by `</s>` (except when assistant-prefilling the final turn).
3. **Tool result turn (v13/v15 — raw content, NO JSON wrapper, NO `call_id`):**
   `[TOOL_RESULTS]{raw_content}[/TOOL_RESULTS]` (multiple tool results emit consecutive `[TOOL_RESULTS]...[/TOOL_RESULTS]` blocks).
4. **Assistant output parsing (server response):**
   - Reasoning: extract `[THINK]...[/THINK]` into `reasoning_content` (handling unclosed `[THINK]` during streaming / max-token truncation).
   - Tool calls: parse `[TOOL_CALLS]{name}[ARGS]{json}` segments into OpenAI `tool_calls` (assigning generated 9-char alphanumeric call IDs as Mistral APIs expect).

---

## 5. SM 8.0 Kernel Inventory (Phase 1 Implementation Blueprint)

New kernels go into `cuda/nemochonk_kernels.cu` (compiled into `libbreadgin_sm80.a`, `sm_80` SASS verified via `cuobjdump`) with C FFI in `cuda/breadgin_kernels.h` and Rust bindings in `crates/kernels/src/lib.rs`:

| Kernel | Reuses / Replaces | Shape & Smem Budget (SM 8.0) |
|---|---|---|
| `nemochonk_wide_residual_write_read_rmsnorm_bf16` | New (~50 LoC); `breadgin_mhc_expand_bf16(..., H=3, D=3072)` reused for embed | `S` blocks × 256 threads; optional write (1 or 2 updates) + up to 2 reads + RMSNorm in 1 pass |
| `nemochonk_clamped_relu2_bf16` | New (~20 LoC) | Vectorized BF16x2 elementwise `relu(16 * tanh(x/16))^2` |
| `nemochonk_rmsnorm_gated_mamba2_bf16` | New (~40 LoC) | 1 warp/head (`head_dim=64`), `RMSNorm(x * silu(gate)) * w[h*64 + d]` |
| `nemochonk_gdp_gates_f32` | New (~25 LoC) | FP32 `g = -exp(A_log) * softplus(decay + dt_bias)` + `beta = sigmoid(beta_raw)` |
| `nemochonk_gdp_recurrent_bf16` | New (decode + prefill) | Decode: 24 blocks (1/head) × 128 threads; entire `64×128` FP32 state = **32 KiB** fits in smem (SM80 has 164 KiB); loops `u=0..3` per token. Prefill: 3-step expanded chunked-WY `mma.sync.m16n8k16`. |
| `nemochonk_dsa_indexer_topk_bf16` | New (simpler than GLM kpool) | NoPE token-level `4×128` ReLU dot + radix top-2048 (reuse GLM's radix-select pattern) |
| `nemochonk_sparse_mqa_attn_bf16` | New (replaces MLA absorb/unabsorb) | 16 Q heads × 256, 1 KV head × 256, online softmax over top-2048 BF16 K/V rows (`scale=1/16`) |
| `nemochonk_moe_mxfp4_clamped_relu2` | New (reuses `moe_router_topk_kernel`!) | Packed MXFP4 E2M1 + UE8M0 in-register dequant, 512 experts, top-10, latent `768→4096→768`, clamped ReLU², GPU dedup |

### Bandwidth & Latency Estimates (4× CMP 170HX, 1.5 TB/s/GPU)
- Active weights per decode token (Native MXFP4 + BF16): `~7.85 GiB` non-expert BF16 + `0.94 GiB` MXFP4 routed experts = **`~8.8 GiB/token`** (`~2.2 GiB/GPU`).
- Decode HBM roof (B=1, PP4 sequential): `8.8 GB / 1.5 TB/s ≈ 5.9 ms/tok` (**~165 tok/s** ceiling; **~300+ tok/s** with Phase 2 MTP depth-3).
- PCIe Gen2 ×4 (`~2 GB/s`) cross-stage overhead: `3 hops × 18 KiB ≈ 27 µs/token` (<0.5% of step time).
- KV cache + GDP state at **1M context** (BF16, 1 slot): `2.56 GiB` DSA KV + `7.8 MiB` GDP state per GPU → **~46 GiB/GPU still free**.
