# M4: transformers logit-parity validation (synth-qwen4)

## Purpose

Independent reference-math validation of the qwen4 forward pass. The engine's
synth-qwen4 forward (KDA/linear attention, PLE ngram embeddings, W4A16 MoE) is
compared against HuggingFace `transformers` running the same weights on CPU.
Agreement within the gate proves the engine's math (dequant, fusion, PLE
gathering, attention) matches the reference implementation, not just itself.

**Status: PASSED** (validated earlier today; artifacts were volatile, this doc
persists the recipe and results).

## Artifacts (volatile — recreate as needed)

| Artifact | Location |
|---|---|
| Converter script | `tools/convert_m4.py` (copied from `/tmp/convert_m4.py`) |
| Python venv | `/tmp/m4venv` |
| Converted HF checkpoint | `/home/chleba/m4hf_conv` |
| Engine logit-dump hook | `GLM5_DUMP_LOGITS` env in `crates/engine/src/model.rs` (commit `5fb9f4e`) |

## Venv setup

```sh
python3 -m venv /tmp/m4venv
/tmp/m4venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
/tmp/m4venv/bin/pip install transformers compressed-tensors
```

CPU-only torch is sufficient (and avoids CUDA wheel bloat).

## Converter usage

```sh
/tmp/m4venv/bin/python tools/convert_m4.py
```

Reads `synth-qwen4/` (engine-shaped safetensors) and writes
`/home/chleba/m4hf_conv/model.safetensors` in HF layout. Rules:

- **Experts**: per-expert compressed-tensors-style packed tensors
  (`weight_packed` I32 `[N, K/8]` + `weight_scale` BF16 `[N, K/128]`) are
  dequantized with `W = scale * (nibble - 8)` (nibble `b` of word `w` at bit
  `4b` — matches `cpu_oracle.rs` `cpu_linear_w4a16`), then fused into HF's
  `mlp.experts.gate_up_proj [E, 2*inter, hidden]` /
  `mlp.experts.down_proj [E, hidden, inter]`.
- **PLE**: 128 FP8 shards × scalar BF16 scale are concatenated into dense
  embedding rows and zero-padded to HF's prime-derived `padded_vocab_size`
  (1049600 rows). The engine's placeholder PLE buffers
  (`layer_multipliers=[1,1,1]`, `ngram_heads_vocab_sizes/offsets=(h+1)*1024`)
  are kept so HF gathers the same rows; padding rows are never read (gathered
  row indices stay < 32768).
- **quantization_config** is dropped from `config.json` so transformers loads
  the dequantized BF16 weights directly.

## Engine hook usage

Set `GLM5_DUMP_LOGITS` when running the engine (see `crates/engine/src/model.rs`,
commit `5fb9f4e`) to dump per-token logits for the comparison.

## Comparison method

Run the same token sequences through (a) the engine with `GLM5_DUMP_LOGITS`
and (b) the HF `transformers` forward on the converted checkpoint, then compare
logits element-wise per position: max absolute difference vs. the gate, plus
argmax token agreement.

## Results

- Max abs logit diff: **0.009084** @ 11 tokens / **0.017510** @ 9 tokens
- Gate: **2e-2** — both runs **PASS**
- Argmax: **token 4715 on both sides** at every compared position

## Caveats

- The synth tokenizer maps all text to token 0, so the test sequences were
  `[0]*N` at two lengths (N=9 and N=11) — this exercises the forward math, not
  tokenizer behavior.
- The HF forward used **reference PyTorch fallbacks** for `causal_conv1d` and
  flash-linear-attention (i.e. reference math, not the optimized libs). This is
  intentional: the comparison validates math parity against the reference
  implementation, not kernel-level parity with the optimized libraries.
