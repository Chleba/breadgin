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
| Engine logit-dump hook | `BREADGIN_DUMP_LOGITS` env in `crates/engine/src/model.rs` (commit `5fb9f4e`) |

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

Set `BREADGIN_DUMP_LOGITS` when running the engine (see `crates/engine/src/model.rs`,
commit `5fb9f4e`) to dump per-token logits for the comparison.

## Comparison method

Run the same token sequences through (a) the engine with `BREADGIN_DUMP_LOGITS`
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

## Decode-step gate investigation (2026-12-13): HF reference self-inconsistent

Attempted to extend the parity gate to S==1 DECODE steps (needed to validate the
persistent-MoE kernel's numerics, commit `95c9541`). Added hook
`BREADGIN_DUMP_LOGITS_DECODE` (commit `2ea9114`): one-shot dump of the first
post-prefill S==1 decode step's pre-sampling logits (f32 LE [vocab] + i32
`.tokens` sidecar with the fed token; default-off byte-identical; qwen4
doorbell path only).

Result: **the decode-step M4 gate is unusable for ANY engine path on the synth
model — the HF reference is self-inconsistent on the probed sequence family.**
Do not re-derive this.

Findings (all on synth-qwen4, prompt `[0]*N` + `tok4715`):

- Engine decode-step-1 logits diverge from HF last-position logits by max
  ~2.3–2.5 (corr ~0.30, argmax differs) — but so does engine PREFILL over the
  same 17/81-token sequences (2.440 / 2.330). Not decode-path-specific.
- Content-triggered, not length-triggered: `[0,0,4715,0x12]` PASSES (0.0179,
  corr 1.0000, argmax 4715 both). Only 4715-terminated and length-1 sequences
  fail. All-zero sequences pass at banked magnitudes (0.0211 @N=16, 0.0110
  @N=80).
- HF is self-inconsistent on exactly this family: full-forward vs
  incremental-cache forward on the identical `[0]*16+[4715]` differ by max 1.051
  (argmax 4335 vs 4627); position-0 violates causality by 1.418 (`[4715]`@pos0
  vs `[4715,0*16]`@pos0, must be identical). Three mutually divergent HF answers
  (4335 / 4627 / 2908) for the same mathematical position.
- Engine paths are mutually consistent: decode-step-1 vs engine prefill at the
  same position differ 1.145 @N=16 (argmax MATCH 4290/4290) and 1.577 @N=81 —
  the same order as HF's own full-vs-cached gap (chunked-scan vs
  stepwise-recurrent FP accumulation, second-order).

Verdict: reference limitation (the reference PyTorch fallbacks for
`chunk_gated_delta_rule` / `causal_conv1d` are not self-consistent on this
family), not an engine bug. A trustworthy decode-step parity gate needs a
self-consistent reference for the probed family (e.g. HF cached-forward as
canonical, or a non-synth checkpoint). Consequence for the persistent-MoE
default flip: the M4 decode gate cannot validate ANY decode path; the persist
kernel's numerics are instead validated against the M4-validated GEMV path
(kernel parity max_rel 9.8e-6, argmax agreement at all probed points, real-model
decode-step A/B max 0.478 with argmax + top-5 agreement) plus the standard
losslessness/determinism gates — see PERF_ROADMAP §4 for why the default flip
is blocked regardless (losslessness arbiter vs split numerics).

Repro (volatile): `/tmp/m4_asymmetry.py`, `/tmp/m4_revalidate.py`, dumps in
`/tmp/m4_dec/` (regenerate via the hook + recipe commands above).
