# PLE n-gram embedding — VERIFIED physical layout

Verified on 2026-12-11 against BOTH the real checkpoint shards
(`models/Qwen4-35B-A3B-GPTQ-Int4/`) and the transformers implementation:
https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py
(class `Qwen4MoeTextNGramEmbedding`, `__init__` ~lines 786–825, `forward` ~lines 862–908).

## TL;DR

The n-gram table is a **flat `nn.Embedding(padded_vocab_size, head_dim_per_ngram)`
= [160,003,584, 128] FP8 E4M3**, stored as 128 shards that concatenate along
dim0. There is **NO** `[10,000,224, 2048]` reshape — that factorization has the
same element count (20,480,458,752) but wrong semantics.

## Derivation (transformers `Qwen4MoeTextNGramEmbedding.__init__`)

From the real `config.json` (`text_config`):

| field | value |
|---|---|
| `ngram_size` | 3 |
| `heads_per_ngram` | 8 |
| `ple_embed_dim` (embedding_dim) | 2048 |
| `ngram_vocab_size_base` | 10,000,000 |
| `make_ngram_vocab_size_divisible_by` | 512 |
| `split_ngram_parts` | 128 (shard count) |

transformers code path:

```python
self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram   # (3-1)*8 = 16
head_dim_per_ngram = embedding_dim // self.ngram_heads             # 2048 // 16 = 128
for head_idx in range(self.ngram_heads):
    size = _find_nth_prime_after(self.ngram_vocab_size_base - 1, global_head_idx + 1)
    self.head_vocab_sizes.append(size)          # 16 primes, each ~10M
    self.head_offsets.append(self.total_vocab_size)
    self.total_vocab_size += size               # sum of 16 primes ~ 160M
ngram_vocab_divisor = config.make_ngram_vocab_size_divisible_by  # 512
padded_vocab_size = math.ceil(self.total_vocab_size / ngram_vocab_divisor) * ngram_vocab_divisor
self.ngram_embedding = nn.Embedding(padded_vocab_size, head_dim_per_ngram)
```

- `ngram_heads = 16` → matches the real buffers `ngram_heads_offsets` I64 [16]
  and `ngram_heads_vocab_sizes` I64 [16] (NOT [8] — the earlier "heads_per_ngram
  8" reading missed the `(ngram_size - 1)` factor).
- `head_dim_per_ngram = 128` → matches every shard's dim1.
- `padded_vocab_size = 160,003,584` (= 512 × 312,507; total_vocab_size is the
  sum of 16 successive primes after 10M, padded up to a multiple of 512).
- `layer_multipliers` I64 [3] — one multiplier per n-gram position
  (`_build_layer_multipliers(..., ngram_size, ...)`), splitmix64-derived, seed
  from `config.seed`.

## Checkpoint shard geometry (verified from safetensors headers)

- `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight`
  — F8_E4M3 **[1,250,028, 128]** each (1,250,028 = 160,003,584 / 128 shards).
  Shards 0–11 in model-00001-of-00033, 12–23 in -00002, ..., 108–119 in -00010,
  120–127 in model-ngram-extra.safetensors.
- `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale`
  — BF16 **[1]** (single dequant scale for the FP8 table; the embedding is in
  the quantization_config `ignore` list as `re:.*\.ple\..*`, so this scale is
  checkpoint metadata rather than compressed-tensors group scales).
- Concatenating shard_0..shard_127 along dim0 yields the embedding **directly**:
  `[160,003,584, 128]`. The forward lookup is
  `ngram_embedding(ngram_ids + head_offsets[head])` per head — a flat row index
  into this table (transformers `forward`, ~line 908:
  `self.ngram_embedding(ngram_ids).flatten(-2)`).

## Why the [10M, 2048] hypothesis is wrong

160,003,584 × 128 = 20,480,458,752 = 10,000,224 × 2048 — the element counts
coincide, but transformers never reshapes: the embedding is consumed as
`[padded_vocab_size, head_dim_per_ngram]` with per-head offsets, and the
`ngram_heads_*` buffers being length 16 (not 8) proves `ngram_heads = 16`.

## Loader contract (crates/engine)

`Qwen4PleWeights` stores:
- `ngram_table`: concatenated shard bytes, `[ngram_rows, row_dim]` FP8 E4M3
  as-is on GPU (real: [160,003,584, 128]; synth: [65536, 128]).
- `row_dim`: head_dim_per_ngram = `ple_embed_dim / ngram_heads` (validated:
  every shard's dim1 must equal it; total rows must be divisible by
  `make_ngram_vocab_size_divisible_by`).
- `weight_scale`: BF16 [1], loaded (previously skipped).
- `layer_multipliers` [ngram_size], `ngram_heads_offsets` /
  `ngram_heads_vocab_sizes` [ngram_heads] — I64, loaded as raw bytes.

`Qwen4Config` gained `ngram_size` and `make_ngram_vocab_size_divisible_by`
fields; validation requires `ngram_size >= 2` and
`ple_embed_dim % ngram_heads == 0`.
