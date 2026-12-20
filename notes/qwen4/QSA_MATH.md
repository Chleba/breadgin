# Qwen4 QSA (Qwen-Sparse-Attention) — exact math extracted from transformers

Source of truth: `notes/qwen4/modeling_qwen4_moe.py` (line refs below) and the real
checkpoint config `notes/qwen4/config.json` (`text_config.*`). The `configuration_
qwen4_moe.py` *defaults* differ from the checkpoint config in one place: the .py default
says `indexer_head_dim = 256`, but the shipped checkpoint config says
**`indexer_head_dim = 128`**. We follow the checkpoint config (matches the task brief's
`index_qk_proj [640, 2048] = (4+1)×128`).

## 0. Dimensions (config.json `text_config`)

| symbol | value | meaning |
|---|---|---|
| `hidden_size` | 2048 | model dim |
| `num_attention_heads` H_Q | 16 | query heads |
| `num_key_value_heads` H_KV | 2 | KV heads (GQA group = 8) |
| `head_dim` D | 256 | attention head dim |
| `indexer_n_heads` HI_Q | 4 | indexer query heads (MQA) |
| `indexer_kv_heads` HI_KV | 1 | indexer key heads (shared) |
| `indexer_head_dim` D_I | 128 | indexer head dim (**checkpoint config**, not the 256 .py default) |
| `indexer_budget` | 2048 | token budget per query |
| `indexer_compress_ratio` R | 4 | tokens per compressed block |
| group budget | 2048/4 = **512 blocks** | top-k block count |
| `rope_theta` | 1e7 | |
| `partial_rotary_factor` | 0.25 | → rotary dim **64** of the 256-dim head |
| `rms_norm_eps` | 1e-6 | |
| `mrope_section` | [11, 11, 10] | M-RoPE grid split (text: identity, see §3) |

## 1. Attention core (`Qwen4MoeTextAttention`, modeling:1398–1489)

- `q_proj: 2048 → 16·256·2 = 8192`, chunked into `query_states` (16×256) and `gate`
  (16×256) (modeling:1445–1449).
- `q_norm = RMSNorm(256)`, `k_norm = RMSNorm(256)` applied **per head, before RoPE**
  (modeling:1451–1453). `v_proj: 2048 → 2×256`, no norm.
- **Scaling** `head_dim**-0.5 = 1/16` (modeling:1410) — plain 1/sqrt(256).
- RoPE applied to q and k (§3), then `cache.update(k, v)` — **full K/V for every token is
  cached** (2 heads × 256, BF16). QSA sparsity is a *masking* mechanism on top of the full
  KV cache, not a different cache (modeling:1456–1457).
- Indexer (§4) produces `topk_indices` per query; `build_attention_mask_from_topk`
  converts them to an additive mask (selected positions → 0, everything else → −inf).
- Attention (eager, modeling:1373–1395): `softmax(Q·Kᵀ · scaling + mask) @ V`, softmax in
  fp32, output cast back to bf16. **Only the selected tokens contribute**; the selected set
  already encodes causality (§4), so no additional causal mask is needed.
- **Output gating** (modeling:1485–1487): `attn_out = attn_out * sigmoid(gate)` per head,
  then `o_proj: 16·256 → 2048`. (Gating is elementwise; not part of the QSA kernels.)

## 2. Partial RoPE (modeling:1037–1100, 1246–1289; config rope_parameters)

- `inv_freq = 1 / theta^(arange(0, 64, 2)/64)` → 32 frequencies (modeling:1070–1071,
  `dim = int(256 * 0.25) = 64`).
- `apply_rotary_pos_emb` (modeling:1253–1289) uses **rotate_half = half-split (NOT
  interleaved/GPT-J)** convention on the **first 64 dims** of each head:
  `x_rope = x_rope·cos + rotate_half(x_rope)·sin`, remaining 192 dims pass-through.
  cos/sin have length 64 = `cat(f, f)` (duplicated halves).
- M-RoPE (`mrope_interleaved: true`, `mrope_section [11,11,10]`): position_ids are
  expanded to 3 identical grids for text (modeling:1081–1082) and
  `recomposition_frequencies` (modeling:1089–1100) re-interleaves the three grids —
  but with all three grids **identical** the recomposition is the identity.
  **Assumption (documented):** text-only inference ⇒ cos/sin = standard 1-D RoPE
  cos/sin duplicated to length 64. Vision/multi-grid M-RoPE is out of scope.

## 3. Indexer (`Qwen4MoeTextQSAIndexer`, modeling:1291–1359)

Per token, from `hidden_states` (2048):

1. `index_qk_proj: 2048 → (4+1)·128 = 1280` (modeling:1305–1308), split into
   q (4×128) and k (1×128).
2. `q = q_layernorm(q)` — **RMSNorm(128)** per indexer head (modeling:1309, 1317),
   then RoPE on the first 64 dims of each indexer head with the token's own cos/sin
   (modeling:1318).
3. `k` (1×128) is kept **raw (un-normed, un-roped)**; the token's state is
   `cat(k, cos, sin)` = 128 + 64 + 64 = 256 values (modeling:1327–1329).
4. **Compression groups** (`prepare_compression_groups`, modeling:1113–1169): tokens are
   grouped in **non-overlapping blocks of R=4 consecutive tokens**, aligned to absolute
   token rank (a tail of 1–3 tokens from the previous chunk is prepended so group
   boundaries stay at absolute ranks 4g..4g+3). The last (incomplete) group becomes the
   new tail; all complete groups are pooled.
5. **Pool compression** (modeling:1341–1349): for each complete group g covering tokens
   4g..4g+3:
   `k_pool[g] = RoPE_64( k_layernorm( mean(k_raw[4g..4g+3]) ) )`
   — mean over the 4 raw keys (fp32 mean), RMSNorm(128), then RoPE using the **group-start
   token's** cos/sin (`cos_groups[:, :, 0]`, modeling:1346–1349). Pooled keys are appended
   to the compressed pool: **1 entry of 128 dims per 4 tokens**.
6. **Scores** (modeling:1352–1354): `scores[b,t,h,g] = q[b,t,h] · k_pool[b,g]` in fp32;
   `score[b,t,g] = relu(Σ_h scores) / sqrt(128)` — ReLU is applied to the **per-head dot
   products**, then summed over the 4 indexer heads, scaled by `1/sqrt(128)`.
7. **Top-k block selection** (`select_compression_indices`, modeling:1180–1244):
   - Per query at absolute position p (valid count c = p+1): visible blocks are the
     **complete** groups `0 .. floor(c/4) - 1` (a block is visible only if all 4 of its
     tokens precede the query). Blocks ≥ floor(c/4) are masked to −inf.
   - Top **512** blocks by score. **Tie-breaking convention (documented, both sides
     agree):** stable descending order, ties → lower block index. The kernel implements
     this as iterative argmax with strict `>` (first/lowest index wins a tie); the CPU
     reference sorts descending with `then(a.cmp(&b))`. transformers does not specify a
     tie order for its deterministic top-k; we picked this convention.
   - Each selected block expands to its 4 token ranks `4g + [0,1,2,3]`; selections are
     padded with −1 up to 2048 entries.
   - **Tail**: up to 3 extra ranks `floor(c/4)*4 + [0,1,2]`, each kept only if `< c`
     (these are the query's own partial block, i.e. the tokens between the last complete
     block and the query). Appended after the 2048 entries → **2051 indices per query**.
     Note when `c % 4 == 0` the tail is EMPTY (all 3 tail slots −1) and exactly 2048
     slots are selected; the query's own token can only be attended if its block wins
     top-k.
   - Rank → physical KV index is the identity for contiguous (unpacked) sequences
     (the `searchsorted` at modeling:1240–1244 maps cumulative-valid ranks to physical
     positions; with no padding they coincide). **Assumption (documented):** no sequence
     packing in our engine.

## 3.8 Bitwise CPU↔GPU parity conventions (REQUIRED for exact top-k equality)

Top-k selection is extremely sensitive: a 1-ulp difference in any pool entry or indexer
q value perturbs scores by ~0.04% and reorders near-tied blocks. The parity tests assert
EXACT index equality, so CPU reference and kernels must be bitwise-identical up to the
score computation. Conventions (implemented on both sides):

1. **RoPE uses fma**: `fmaf(x, cos, rot*sin)` in the kernel; `x.mul_add(cos, rot*sin)`
   in the CPU reference. Plain mul+add differs by 1 fp32 ulp and flips bf16 rounding.
2. **Pool entries round ONCE** at the pool write (normed value stays fp32 through the
   group-start RoPE; `__float2bfloat16` / `round_bf16` only at storage).
3. **Pool RMSNorm variance reduction order**: per-dim square → 32-lane `shfl_down`
   tree within each warp → 4 warp partials summed in order `((w0+w1)+w2)+w3`. The CPU
   reference replicates this exact tree order (sequential summation gives different
   low bits).
4. **Indexer score dot products** are fma chains in dim order (nvcc contracts
   `dot += a*b` by default, `--fmad=true`); CPU uses `mul_add` in the same order.
5. With 1–4 in place, pool entries and indexer q are bitwise equal and top-k selections
   match exactly (verified: S=512 and S=4096, 0 mismatches).

Attention output parity is tolerance-based (2e-2): the kernel uses `__expf` and a
strided/tree-ordered softmax sum vs the CPU's sequential `exp`, giving ≤ ~0.002 max
abs error at real dims — bf16 last-digit effects only.

**Kernel implementation note (bug fixed):** the softmax pass must write exp weights to a
SEPARATE shared buffer, not back into the score buffer. Writing `s_score[j] = w` while
other warps have not yet read `s_score[j]` as a score is a cross-warp race (independent
thread scheduling): later warps then compute `exp(weight − m)` garbage. Symptom was
O(1) output errors on a random subset of heads, including single-index queries where
the output must equal V[0] exactly.

## 4. KV cache / pool geometry (engine-facing)

Per QSA layer, persistent state:

| buffer | shape | notes |
|---|---|---|
| K cache | B × 2 × max_seq × 256 bf16 | full keys, all tokens |
| V cache | B × 2 × max_seq × 256 bf16 | full values, all tokens |
| index pool | B × ceil(max_seq/4) × 128 bf16 | pooled+normed+roped keys, 1 per complete block |
| index tail | B × 3 × 256 (k 128 + cos 64 + sin 64) | raw states of the incomplete block |

**D1 alloc correction:** the D1 assumption `pool_keys_cache = (max_seq/512)·128·128·2`
per layer is **wrong** for Qwen4 QSA. Transformers geometry is
`ceil(max_seq/4)` pool entries × 128 dims (× 1 indexer KV head) ≈ `32·max_seq` bf16
values, plus a 3×256 tail. The D1 alloc code needs a follow-up fix; these kernels
implement the transformers geometry.

## 5. Kernel decomposition (breadgin_qsa_*)

1. `breadgin_qsa_rope` — partial half-split RoPE on first 64 dims of q/k (generic over
   head count/dim; also used for indexer q with D=128).
2. `breadgin_qsa_indexer_norm` — RMSNorm(128) for indexer q (per head) — fused into the
   indexer kernel instead; see below.
3. `breadgin_qsa_pool_append` — append chunk's raw indexer keys + cos/sin, emit pooled keys
   for newly complete blocks (mean → RMSNorm(128) → group-start RoPE), rotate the tail.
   Graph-safe (fixed shapes, device-side past count).
4. `breadgin_qsa_indexer_topk` — indexer q (already normed+roped) · pool keys →
   relu-sum-scale scores → per-query top-512 visible blocks (stable) → 2051 indices
   (−1 padded). Graph-safe.
5. `breadgin_qsa_attn` — sparse attention over the 2051 selected indices (gather K/V from the
   full cache, fp32 softmax, ·V). Used for prefill (S>1) and decode (S=1); fixed shapes,
   no allocs ⇒ graph-safe decode.

Indexer q norm+rope: `breadgin_qsa_rope` handles rope; the RMSNorm(128) of indexer q is a
plain per-head RMSNorm the caller applies with the existing norm kernel path (or the test
applies it on CPU before upload — parity is against the CPU reference either way).
