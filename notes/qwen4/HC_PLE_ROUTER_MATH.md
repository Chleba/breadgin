# Qwen4 router / hyper-connections / PLE — extracted math (transformers source of truth)

Source: `notes/qwen4/modeling_qwen4_moe.py` (committed snapshot). Config values from
`notes/qwen4/config.json` (text_config): hidden 2048, hc_count 4, hc_lowrank 256,
num_experts 256, num_experts_per_tok 8, ngram_size 3, heads_per_ngram 8,
ple_embed_dim 2048, ple_conv_kernel_size 4, rms_norm_eps 1e-6, vocab 248320,
seed absent → default 1234 (`configuration_qwen4_moe.py:156`).

---

## 1. Router — `Qwen4MoeTextTopKRouter` (lines 703–722)

```
logits = h @ W_router^T            # W_router [256, 2048] BF16, NO bias
probs  = softmax(logits, f32)      # FP32 softmax over ALL 256 experts
top_v, top_i = topk(probs, 8)      # top-8 ON PROBABILITIES
scores = top_v / sum(top_v)        # norm_topk_prob=true renorm, NO scaling factor
```

Contrast with GLM (`moe_router_topk_kernel`, cuda/breadgin_kernels.cu ~:9993): GLM is
sigmoid + `e_score_correction_bias` + `routed_scaling_factor`. Qwen4 is softmax +
renorm, no bias, no scaling. **These are separate kernels** — the GLM kernel is NOT
modified; the new `qwen4_router_topk_kernel` implements the softmax path and mirrors
the GLM kernel's `atomicAdd(&expert_hist[chosen], 1)` telemetry behavior.

Tie-break convention (documented): selection picks the LOWEST expert index on exact
ties (same convention as the GLM kernel's warp reduction). `torch.topk` tie order is
unspecified on CUDA; the CPU reference and the kernel agree with each other by
construction.

Kernel: `qwen4_router_topk_kernel` — one block per row (S rows), 32 threads,
E ≤ 512 shared probs; inline FP32 softmax (max-subtracted), top-8 selection on
probabilities, renorm with +1e-20 guard (same guard as GLM), f32 scores out,
i32 indices out, optional u32 expert_hist atomicAdd. Graph-safe (no allocs).

## 2. Hyper-connections — `Qwen4MoeTextGatedResidual` (lines 1490–1519)

Per layer there are TWO instances (`attn_hyper_connection`, `mlp_hyper_connection`,
both `use_combine=true`) plus the top-level `hyper_connection_mixer`
(`use_combine=false`, no block_inject). Real tensors per instance:

| tensor | shape |
|---|---|
| `hc_norm.weight` | [8192] (= hc_count 4 × hidden 2048, branch-wise) |
| `input_mix_weight_down.weight` | [256, 8192] |
| `input_mix_weight_up.weight` | [8192, 256] |
| `block_inject_weight.weight` | [4, 8192] (per-layer instances only) |

Forward (input `hyper_input` [S, 8192] bf16):

```
normed = RMSNorm_grouped(hyper_input; groups of 2048, eps 1e-6) * (1 + w)   # f32 math, bf16 out
d = silu( down(normed) / hc_count )          # down: [S,8192]→[S,256], divide by 4 BEFORE silu
mix_w = sigmoid( up(d) )                     # up: [S,256]→[S,8192]
mixed = mean_h( mix_w[h,:] * normed[h,:] )   # unflatten to [S,4,2048], mean over branches → [S,2048]
# use_combine=true additionally:
inj_w = 2 * sigmoid( block_inject(normed) / hc_count )    # [S,4]
return (mixed, hyper_input, inj_w)
```

Decoder-layer wiring (lines 1536–1573):

```
# PLE (layer 1 only): hidden_states += ple(hidden_states, input_ids)   (see §3)
mixed, hyper_input, inj_w = attn_hyper_connection(hidden_states)
attn_out = attn_or_gdn(mixed)                                # [S,2048]
hidden_states = hyper_input + attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)   # broadcast to [S,4,2048], flatten
# same again for mlp_hyper_connection + mlp
```

The residual stream is BRANCH-WISE: everything is [S, 4, 2048] flattened to [S, 8192].
`hc_norm` normalizes each 2048-wide branch independently (grouped RMSNorm,
group_size = hidden = 2048, weight semantics `(1 + w)`, computed in f32, cast back
to input dtype — `Qwen4MoeTextRMSNorm`, lines 75–101). The same grouped norm is used
for PLE's `norm_key`/`norm_query`/`norm_conv` ([8192] weights, group 2048).

Comparison with GLM mHC kernels (`mhc_*` in breadgin_kernels.cu): GLM mHC is a
Sinkhorn-normalized matrix mixer (hc_mult 8, sinkhorn iters, eps) — DIFFERENT math
family. Fresh `breadgin_qhc_*` kernels are written; no GLM kernel is touched.

Kernel decomposition (matmuls via existing cuBLAS `breadgin_linear_bf16`, torch-linear
convention y = x·W^T):

| kernel | math |
|---|---|
| `breadgin_qhc_norm` | grouped RMSNorm (1+w): x [S,C] → out [S,C], group G, eps; f32 accum |
| `breadgin_qhc_silu_div` | y = silu(x / hc) elementwise (down-proj output, [S,256]) |
| `breadgin_qhc_sigmoid2_div` | y = 2·sigmoid(x / hc) elementwise (block_inject output, [S,4]) |
| `breadgin_qhc_mix_mean` | mixed[s,d] = (1/hc)·Σ_h sigmoid-mix_w[s,h,d]·normed[s,h,d] → [S,2048] |
| `breadgin_qhc_inject_apply` | out[s,h,d] = hyper[s,h,d] + layer_out[s,d]·inj_w[s,h] → [S,8192] |

All elementwise/norm kernels are graph-safe (no allocs, no sync, grid-stride or
block-per-token).

## 3. PLE — `Qwen4MoeTextPLELayer` + `Qwen4MoeTextNGramEmbedding` (lines 753–990)

### 3a. Hash (splitmix64-derived, seed 1234)

```
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15; M1 = 0xBF58476D1CE4E5B9; M2 = 0x94D049BB133111EB
splitmix64(v): v += GAMMA; v ^= v>>30; v *= M1; v ^= v>>27; v *= M2; v ^= v>>31   (all mod 2^64)
multipliers[pos] = 2 * (splitmix64(seed + 10007*ple_layer_index + GAMMA*(pos+1)) % half_bound) + 1
  half_bound = max(1, ((2^63 - 1) // vocab_size) // 2)     # vocab_size 248320
head_vocab_sizes[h] = nth prime after 9,999,999 (count = ple_layer_index*16 + h + 1)   # 16 primes ~10M
head_offsets[h] = Σ sizes[0..h); padded_vocab = ceil(total/512)*512 = 160,003,584
```

GOLDEN FIXTURE: `notes/qwen4/ple_hash_golden.json` — computed by executing the
functions VERBATIM from the committed transformers source with system python3
(pure integer arithmetic; provenance inside the JSON). A Rust test re-derives
multipliers/sizes/offsets and the sample hash rows and asserts equality.

Per-token n-gram row indices (forward, lines 862–906): with shifted history
`tok[0]=t-2, tok[1]=t-1, tok[2]=t` (oldest first; context padded with eos and
segment-aware shift-right — the CALLER owns the history, the kernel takes the three
shifted arrays):

```
bigram:   mixed = (tok[1]*m[0]) ^ (tok[2]*m[1])          (mod 2^64, u64)
trigram:  mixed = (tok[0]*m[0]) ^ (tok[1]*m[1]) ^ (tok[2]*m[2])
head h in 0..16: row[h] = (mixed_block % head_vocab_sizes[h]) + head_offsets[h]
  bigram → heads 0..7, trigram → heads 8..15
```

### 3b. Gather + dequant

Table: FP8 E4M3 [padded_vocab, 128] (synth: [65536, 128]), single BF16
`weight_scale` [1]. `ngram_embedding(ngram_ids).flatten(-2)` → [S, 16×128 = 2048]:
row[h] gathered, E4M3 → f32 (exact), × f32(weight_scale), → BF16.
Kernel: `breadgin_qple_hash_gather` — one block per token; computes both mixed values,
16 row indices, gathers 16×128 FP8 bytes, converts, scales, writes [S,2048] BF16.
Table is a raw device pointer (placement-agnostic: synth 8 MiB on GPU, real 19 GiB
placement is a later workstream). Graph-safe.

FP8 E4M3 decode (documented convention, matches CPU reference bit-for-bit):
sign s = b>>7, exp e = (b>>3)&15, mantissa m = b&7;
e==0 → subnormal: (-1)^s · m/8 · 2^-6; e==15 && m==7 → NaN; else (-1)^s · (1+m/8) · 2^(e-7).
(No infinities in E4M3.)

### 3c. PLE layer forward (lines 941–989)

```
embeddings = hash_gather(...)                        # [S, 2048] bf16
key_n = RMSNorm_grouped(key_proj(embeddings))        # key_proj [8192,2048]; norm [8192] group 2048
value  = value_proj(embeddings)                      # value_proj [2048,2048] → [S,2048]
query_n = RMSNorm_grouped(hidden_states)             # hidden_states [S,8192] (hyper stream)
gate[b] = Σ_d key_n[s,b,d]·query_n[s,b,d] / sqrt(2048)         # per branch b in 0..4
gate[b] = sign(gate[b]) · sqrt(max(|gate[b]|, 1e-6))
gated[s,b,d] = sigmoid(gate[s,b]) · value[s,d]                  # broadcast → [S,8192]
gated_n = RMSNorm_grouped(gated)                                 # norm_conv
out = gated + silu(conv1d_dilated(gated_n))                      # see below
```

Short conv: depthwise causal conv1d, kernel 4, dilation = ngram_size = 3,
groups = 8192, bias none, activation silu AFTER the conv (`causal_conv1d_fn`,
lines 155–170: F.conv1d with padding (k-1)·dilation, truncate to seq_len, then silu).
Conv state length = (k-1)·dilation = 9 time steps (`short_conv_state_len`).
Kernel: `breadgin_qple_conv1d_silu` — x [S,8192], w [8192,4], state [8192,9] bf16
in/out (oldest first), optional residual add (the `+ gated`), y [S,8192].
Mirrors the qgdn conv kernel pattern but with dilation 3 and state 9.

Kernel decomposition (matmuls via `breadgin_linear_bf16`):

| kernel | math |
|---|---|
| `breadgin_qple_hash_gather` | §3a + §3b: tokens → 16 rows → FP8 gather → ×scale → BF16 [S,2048] |
| `breadgin_qple_gate_value` | gate dot/sqrt/sign-clamp + sigmoid·value broadcast → [S,8192] |
| `breadgin_qhc_norm` | reused for norm_key / norm_query / norm_conv (grouped RMSNorm) |
| `breadgin_qple_conv1d_silu` | dilated depthwise causal conv k=4 d=3 + silu + optional residual, state [C,9] |

## 4. Assumptions / conventions

- Router tie-break: lowest index wins (kernel + CPU reference agree; torch.topk
  order on ties is unspecified).
- `hc_norm`/`norm_*` are grouped RMSNorm with weight `(1 + w)`, f32 math, output
  cast to input dtype (transformers `Qwen4MoeTextRMSNorm`).
- `down(...) / hc_count` divides BEFORE silu; `block_inject(...) / hc_count`
  divides BEFORE sigmoid (exact source order).
- PLE history ownership (eos padding, segment shift-right) lives in the caller;
  kernels consume the three shifted token arrays directly.
- `mean over branches` uses f32 accumulation then a single BF16 rounding.
- Matmul BF16 rounding: cuBLAS BF16 in/out; CPU reference uses f32 accum → BF16,
  so parity tolerances are BF16-scale (2e-2 relative-ish), matching the GDN tests.
