# Qwen4 Checkpoint Provenance — Hub repo DEPRECATED, weights REMOVED

Status: **CRITICAL PROVENANCE NOTICE (2026-12-14).** The Hugging Face repo for the qwen4
checkpoint is deprecated and its weights have been REMOVED. The local copy
`./models/Qwen4-35B-A3B-GPTQ-Int4` is now effectively the ONLY known copy in existence.
Facts below verified 2026-12-14 via `curl` of the Hub card + API (see §7).

## 1. TL;DR — read this first

> **⚠️ The local checkpoint `./models/Qwen4-35B-A3B-GPTQ-Int4` (43 GB) is IRREPLACEABLE.**
> The Hub repo `asf0/Qwen4-35B-A3B-GPTQ-Int4` was deprecated on 2026-12-13 and its weights
> were removed — only `.gitattributes`, `LICENSE`, and `README.md` remain. If the local copy
> is lost, there is no known re-download source. **Back it up and/or checksum it against the
> golden artifacts in `notes/qwen4/`** (`config.json`, `config_gptq.json`,
> `ple_hash_golden.json`, `tokenizer_golden.json`).
> Impact on the decode-perf campaign: NONE (§4). Strix migration: deferred, separately
> scoped (§5–§6).

## 2. What the Hub card says (verified 2026-12-14)

Repo: `asf0/Qwen4-35B-A3B-GPTQ-Int4` — carries a **deprecated** tag; card dated 2026-12-13.
Verbatim:

> "This repository is deprecated and its weights have been removed."

The API `siblings` list confirms only `.gitattributes`, `LICENSE`, and `README.md` remain —
**no safetensors**. Card metadata: `base_model: Qwen/Qwen4-35B-A3B`, license `apache-2.0`.

Stated reason (verbatim from the card):

> "It was an early uniform group=128 prototype superseded in libstrix / strix-vllm v0.3.4
> (ghcr.io/asf0/strix-vllm:0.3.4)."

### Successors (all require asf0/libstrix v0.3.4+ format)

| repo | description | quality |
|---|---|---|
| `Qwen4-35B-A3B-Strix-W4-G16` | "direct 4-bit replacement": calibrated GPTQ + H128 + LUT16 + group=16 | 40.25 GiB KV free; +0.59% 8k PPL; 97.6% GSM8K; 92.7% HumanEval |
| `Qwen4-35B-A3B-Strix-Mixed16` | top-16 layers calibrated int8 + 24 layers W4-G16 | +0.22% 8k PPL; 98.0% GSM8K; 68.0% MATH-500 |
| `Qwen4-35B-A3B-Strix-W8` | near-lossless 8-bit: calibrated int8 + H128, W8A16/W8A8 | 0.01055 multi-domain 8k KLD; 98.0% GSM8K |

## 3. Local copy status + verification evidence

- `./models/Qwen4-35B-A3B-GPTQ-Int4`: 43 GB, intact, loads in ~18 s (22.12 GiB VRAM).
- **Index-consistency verified 2026-12-14:** exactly 17 safetensors on disk = exactly the 17
  files `model.safetensors.index.json` references — 10 shards of the
  `model-000XX-of-00033` series + all 6 of the `model-w4a16-0000X-of-00006` series +
  `model-ngram-extra.safetensors`.
- **NOW EFFECTIVELY THE ONLY COPY IN EXISTENCE — treat as irreplaceable.** Recommended:
  back it up off-machine and/or checksum it against the golden artifacts in `notes/qwen4/`
  (`config.json`, `config_gptq.json`, `ple_hash_golden.json`, `tokenizer_golden.json`).

## 4. Impact on the decode-perf campaign: NONE

- The checkpoint is the **fixed benchmark workload** — engine-perf work is unaffected by the
  Hub deprecation. All determinism md5 baselines are tied to it:
  `126fa567843a` (default), `0abbd308918e` (HC-int8), `796c2918821c` (GDN+HC),
  `2d20d4651eb0`/`98880f57b673` (sweep).
- Architecture is unchanged in the successors (same base model `Qwen/Qwen4-35B-A3B`), so all
  kernel work (GDN/QSA/PLE/MTP/HC int8) transfers conceptually.

## 5. Strix migration scope (IF serving quality becomes the priority)

Target: `Qwen4-35B-A3B-Strix-W4-G16` ("direct 4-bit replacement"). Required work:

1. Parse the libstrix checkpoint format (H128/LUT16/group=16 are custom).
2. Rewrite group-128 assumptions in the Marlin repack + dequant-in-register GEMV paths.
3. Re-derive golden artifacts.
4. Full md5 re-baseline of every gate.
5. M4 transformers parity re-run (`tools/convert_m4.py` recipe).
6. Verify the PLE n-gram extra file ships with the Strix checkpoints.

Estimate: a separate multi-week campaign, **zero decode-perf value**.

## 6. Decision log

- **2026-12-14 — user decision: STAY THE COURSE** on the current checkpoint for the
  decode-perf campaign; Strix migration deferred as a separately-scoped follow-up.

## 7. How to re-verify

```bash
# Raw README (deprecation notice + reason + successors):
curl https://huggingface.co/asf0/Qwen4-35B-A3B-GPTQ-Int4/raw/main/README.md

# API (siblings list — confirm no safetensors remain):
curl https://huggingface.co/api/models/asf0/Qwen4-35B-A3B-GPTQ-Int4
```
