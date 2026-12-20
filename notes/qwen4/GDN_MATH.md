# Qwen4 Gated DeltaNet (GDN) — Extracted Math

Source of truth: `notes/qwen4/modeling_qwen4_moe.py` (transformers `main`, fetched 2026-12-11)
and `notes/qwen4/configuration_qwen4_moe.py`. Line references below are into
`modeling_qwen4_moe.py` unless stated otherwise.

## 1. Dimensions (config defaults, configuration_qwen4_moe.py:114–128; synth-qwen4/config.json)

| Symbol | Value | Meaning |
|---|---|---|
| `hidden_size` (d_model) | 2048 | layer input/output |
| `num_k_heads` (HK) | 16 | linear-attn key/query heads |
| `num_v_heads` (HV) | 32 | linear-attn value heads (GQA: each k-head serves 2 consecutive v-heads) |
| `head_k_dim` (Dk) | 128 | q/k head dim |
| `head_v_dim` (Dv) | 128 | v head dim = recurrent state col dim |
| `linear_conv_kernel_dim` | 4 | short-conv kernel size K=4 |
| `rms_norm_eps` | 1e-6 | both RMS norms |
| `hidden_act` | "silu" | short-conv activation |
| `output_gate_type` | "sigmoid" (synth config) | output gate activation |

Derived: `key_dim = HK*Dk = 2048`, `value_dim = HV*Dv = 4096`, `conv_dim = 2*key_dim + value_dim = 8192`.

## 2. Projections (Qwen4MoeTextGatedDeltaNet.__init__, :477–503)

- `in_proj_qkv: Linear(2048 → 8192, bias=False)` — fused qkv, split later as q[0:2048], k[2048:4096], v[4096:8192] (:541–545).
- `in_proj_z: Linear(2048 → 4096, bias=False)` — output gate pre-activation, reshaped `[B,S,HV,128]` (:489–491).
- `in_proj_b: Linear(2048 → 32, bias=False)` — beta raw per v-head (:492).
- `in_proj_a: Linear(2048 → 32, bias=False)` — gate raw per v-head (:493).
- `out_proj: Linear(4096 → 2048, bias=False)` (:497).
- `conv1d: Conv1d(8192, 8192, kernel_size=4, groups=8192, bias=False, padding=3)` (:478–484).
- `dt_bias: f32[32]`, `A_log: f32[32]` (:487–489).
- `norm: RMSNormGated(head_v_dim=128, eps=1e-6, activation="sigmoid")` (:494–496).

## 3. Short conv (causal_conv1d_forward, :180–231; causal_conv1d_fn :155; causal_conv1d_update :135)

Depthwise causal conv over `mixed_qkv` viewed `[B, 8192, S]`, per channel c:

```
y[c,t] = Σ_{j=0..3} w[c,j] * x[c, t-3+j]        (x[c,·<0] = conv_state[c,·] for cached decode;
                                                 zeros for a fresh prefill with no state)
y = silu(y)
```

- Prefill (no cache): `F.conv1d(x, w, padding=3)[:, :, :S]` — left zeros (:163–172).
- Prefill (cached): state tokens are prepended by the cache, same formula (:222–226).
- Decode (S==1): `hidden_states_new = cat([conv_state, x], -1)` (state holds the last K-1=3 tokens,
  oldest first); `conv_state ← new[:, :, -3:]`; `out = conv1d(valid) `; then silu (:135–151).
- Conv state layout used by our kernels: `state[c*3 + j]`, j=0 oldest → j=2 newest (matches
  `st[c*K + j]` convention of the GLM KDA conv kernels).

## 4. Gating (forward, :551–553)

```
beta[b,t,h] = sigmoid(in_proj_b(x)[b,t,h])                    h ∈ [0, HV)
g[b,t,h]    = -exp(A_log[h]) * softplus(a[b,t,h] + dt_bias[h])   (a = in_proj_a(x); all f32)
```

`g ≤ 0` is a per-(token, v-head) **scalar** log-decay (contrast: GLM KDA uses a per-head-dim
vector decay `[S,H,128]` — this is the main structural delta; see §8).

## 5. Recurrent step (torch_recurrent_gated_delta_rule, :384–452)

Per v-head h (after GQA repeat_interleave of q/k, :404–406), state `S_h ∈ f32[128,128]`
(rows = k-dim i, cols = v-dim j), inputs cast to f32, q/k L2-normalized (:414–415,
`l2norm` :235–239: `x * rsqrt(Σx² + 1e-6)`), then `q ← q / sqrt(128)` (:419):

```
S ← S * exp(g_t)                       # scalar decay per head (:434–435)
kv_mem[j] = Σ_i S[i,j] * k_t[i]        # (:437)
delta[j]  = (v_t[j] - kv_mem[j]) * beta_t        # (:439)
S[i,j]   += k_t[i] * delta[j]          # (:440)
out[t,j]  = Σ_i S[i,j] * q_t[i]        # (:442) — uses the POST-update state
```

## 6. Chunkwise prefill (torch_chunk_gated_delta_rule, :242–381, chunk_size=64 default)

Exact UT-transform reformulation of §5 (we use chunk size C=32 in the kernels; the
reformulation is exact for any C — CPU reference uses plain sequential §5 and must match the
GPU chunkwise kernel within BF16 tolerance). Per chunk of C tokens, per v-head:

```
G_t     = Σ_{τ≤t, same chunk} g_τ                    (cumulative log decay, scalar per token) :322
pd[t,τ] = exp(G_t − G_τ)  for τ ≤ t;  0 for τ > t    (pairwise decay; upper triangle masked) :326–330
kβ_t    = beta_t * k_t ;  vβ_t = beta_t * v_t        (:303–304)
A[t,τ]  = kβ_t · (k_τ * pd[t,τ])   (strictly lower)  → UT system T = I + A   (:333)
B[t,τ]  = q_t · (k_τ * pd[t,τ])    (lower incl. diag) = intra-chunk attn   (:334)
W  = T⁻¹ @ (kβ * exp(G))                             ("k_cumdecay")  :341–347
U0 = T⁻¹ @ vβ                                        ("new_values")  :341–347
Qhat_t = q_t * exp(G_t) ;  Kbar_t = k_t * exp(G_last − G_t)   (:355–356)
```

Sequential scan over chunks (with running state S_h, :361–368):

```
v_new = U0 − W @ S
out_chunk = (Qhat @ S + B @ v_new)
S ← S * exp(G_last) + Kbarᵀ @ v_new
```

## 7. Output norm + gate (Qwen4MoeTextRMSNormGated, :102–124; forward :622–627)

Per token, per v-head (128-dim):

```
x̂ = x_f32 * rsqrt(mean(x_f32²) + 1e-6)
out = bf16(x̂) * w_norm * sigmoid(z_f32)      (w_norm: bf16[128], init 1.0)
```

Assumption (documented per task): we compute `bf16(x̂)` rounding once, then the two multiplies
in f32 and round the product to bf16 once. CPU reference and GPU kernel implement exactly this.

Then `out_proj: Linear(4096 → 2048)` (:629) — NOT part of these kernels (plain GEMM, done by
cublas on the Rust side when wired).

## 8. Deltas vs the engine's GLM KDA kernels

| Aspect | GLM KDA (breadgin_kda_*) | Qwen4 GDN (breadgin_qgdn_*) |
|---|---|---|
| Decay g | per (head, dim) vector `[S,H,128]`, `lower_bound*sigmoid(exp(A_log)·x)` | per (token, v-head) **scalar** `[S,HV]`, `−exp(A_log)·softplus(a+dt_bias)` |
| q/k norm | l2norm + q/√128 folded in (identical math) | l2norm (eps 1e-6) + q/√128 (:414–419) — same result |
| GQA | none (H q-heads = H v-heads) | 16 k-heads → 32 v-heads; v-head h reads k-head h>>1 |
| State | `[H,128,128]` | `[B,HV,128,128]` (batch-aware) |
| Conv | 3 separate q/k/v convs | one fused 8192-channel depthwise conv |
| Output norm | gated RMSNorm (silu gate) after o_proj-fold | RMSNormGated(sigmoid) on core_attn_out before out_proj |
| Chunk alg | UT transform, C=32, mma.sync m16n8k16 bf16 | same UT transform, C=32, same mma shapes; scalar decay simplifies stage-1 pairwise decays and stage-2 Glast to one float per (chunk, head) |

## 9. Kernel set (FFI in crates/kernels/src/lib.rs, header cuda/breadgin_kernels.h)

All kernels launch on `g_breadgin_stream`, are CUDA-graph-safe (no allocs in the decode/gating/conv
paths; the chunkwise prefill path uses a cached workspace like KDA's `ensure_kda_chunk_ws`,
which is graph-capture-unsafe by design and only used on the non-graphed prefill path, same as
KDA). Layouts: q/k `[B,S,HK,128]` bf16 (pre-conv split), v `[B,S,HV,128]` bf16,
g/beta `[B,S,HV]` f32, state `[B,HV,128,128]` f32, out `[B,S,HV,128]` bf16.

1. `breadgin_qgdn_conv1d_silu` — fused 8192-ch depthwise conv k=4 + silu; in-place state update;
   optional initial state (NULL ⇒ zeros). Handles any S (prefill and decode).
2. `breadgin_qgdn_gating` — `g = −exp(A_log)·softplus(a+dt_bias)`, `beta = sigmoid(b)` (f32 out).
3. `breadgin_qgdn_recurrent` — recurrent multi-token step (decode), state updated in place,
   l2norm(q/k) inside, GQA head mapping inside. Template variant with `prev_*` replay =
   `breadgin_qgdn_recurrent_spec` (commit prev_accept tokens, then run S candidates WITHOUT
   committing state → exact rollback on spec rejection, mirroring breadgin_kda_recurrent_spec).
4. `breadgin_qgdn_prefill` — chunkwise C=32 TC prefill (2 kernels: stage1 per-chunk matrices,
   stage2 sequential chunk scan with mma.sync), state committed at the end.
5. `breadgin_qgdn_norm_gate` — RMSNormGated(sigmoid) on `[S,HV,128]` with z gate `[S,HV,128]`.

State commit/rollback for prefix caching: plain D2D memcpy of the state buffer
(`breadgin_memcpy_d2d_async`), same mechanism model.rs uses for KDA layer states; the spec kernel
provides the in-kernel rollback used by speculative decode.

## 10. Parity results (RTX 5090, sm_120, crates/engine/tests/qwen4_gdn_kernels.rs)

All 10 parity tests pass (CPU f32 sequential reference vs GPU kernels):

| Test | Result |
|---|---|
| conv1d+silu (S ∈ {1,7,64,130,512}, with/without state) | max abs err ≤ 2e-2 tol (bf16 outputs) |
| gating g/beta | err ≤ 1e-3 / 1e-4 (f32) |
| chunkwise prefill S=512 vs sequential CPU | out err 2.1e-4, state err 2.1e-4 |
| prefill B=4 | out/state within tol |
| decode-only B∈{1,4}, 8 steps | out/state within tol |
| prefill 100 + decode 5 continuity | out err 6.1e-5, state err 8e-6 |
| d2d state rollback | within tol |
| spec-kernel rollback (replay 3 + 4 uncommitted candidates) | within tol |
| norm_gate | within 2e-2 tol |

Microbench (B=1 decode: 316,523 tok/s; B=4: 829,625 tok/s; prefill S=512:
2,730,673 tok/s = 0.187 ms/chunk) — kernel-only, launch-overhead included.
