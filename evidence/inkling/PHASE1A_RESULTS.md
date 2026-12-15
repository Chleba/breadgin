# Phase 1A Results — Inkling-2-Mini N-Gram / Speculative-Decoding Baseline

Date: 2026-12-14 · Workspace: `/home/chleba/Documents/inkling-ngram/`

## Hardware & software

- GPU: 1× NVIDIA RTX 5090 (sm_120), 32 GiB
- Engine: Unsloth llama.cpp fork (binaries in `bin/`, commit ref a57225816), CUDA backend
- Harness: `bench_spec.py` (8 prompts, `prompts_czech_rust.jsonl`, temp 0, 512 max tokens,
  non-streamed `/v1/chat/completions`; run with **system** python3 — the `.venv` lacks `requests`)

## Model

- Target: `/home/chleba/.lmstudio/models/unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf`
  (looped arch, thinking model; loads ~5 s with `-ngl 99 -fa on`, ~31 GiB VRAM)
- Drafter: DSpark `dspark-Inkling-2-Mini-Q8_0.gguf` (402 MB, symlink → HF blob
  `44d6371e1a59e511ba42a0056c79aa3518f5ecbe557790a05d229269c3883319`);
  server log confirms impl `draft-dspark`: n_max per sweep, block_size=8, n_extract=4

## Corpus & n-gram cache

- Corpus: `corpus/*.txt`, 601 MB total — czech_000..002 (~242 MB, fineweb-2/wiki Czech with
  diacritics), rust_000..003 (~303 MB, Rust source), anchor_000 (~61 MB)
- Static lookup cache: `corpus.lcs` = **466.8 MB** (~193M tokens), built in 4m04s
  (8 per-shard `llama-lookup-create` runs + `llama-lookup-merge`; per-shard parts in `lcs_parts/`)

### GOTCHA: `llama-lookup-create -f`

`llama-lookup-create` does **not** accept repeated `-f` flags — it silently uses **only the
last** file (deprecation warning: "only last value will be used"). Comma-separated `-f`
also fails (tries to open the literal comma-joined string). To use multiple files, build one
`.lcs` per shard and merge:

```bash
for f in corpus/*.txt; do
  bin/llama-lookup-create -m $MODEL --lookup-cache-static "lcs_parts/$(basename $f .txt).lcs" -f "$f"
done
bin/llama-lookup-merge lcs_parts/*.lcs corpus.lcs   # last arg = output
```

## Results (8 prompts, 512 max tokens, temp 0, RTX 5090)

| config | mean tok/s | median tok/s | Δ mean vs baseline | draft acceptance | mean accepted len |
|---|---|---|---|---|---|
| baseline (no spec) | 152.9 | 153.1 | — | — | — |
| ngram_cache_warmed (`--spec-type ngram-cache -lcs corpus.lcs`) | 106.3 | 104.4 | **−30.5%** | 23.3% (1005/4317) | 1.6–3.0 |
| ngram_mod (`--spec-default`) | 154.1 | 152.9 | +0.8% | 26.5% (85/321; engaged on only 3/8 prompts) | 1.0–31.0 |
| dspark n_max=2 | **199.0** | **204.4** | **+30.2%** | 51.0% (2022/3967) | up to ~3 |
| dspark n_max=3 | 186.9 | 191.1 | +22.2% | 40.3% (2200/5453) | 1.5–3.1 |
| dspark n_max=4 | 181.0 | 181.1 | +18.4% | 34.4% (2330/6772) | up to ~3.1 |
| dspark n_max=6 | 166.4 | 158.2 | +8.8% | 26.4% (2447/9264) | up to ~3.1 |

Aggregate tok/s (total_tok/total_wall): baseline 152.8; ngram_cache_warmed 105.6;
ngram_mod 154.0; dspark n2 194.2 / n3 179.4 / n4 171.8 / n6 153.4.

## Findings

1. **Winner: DSpark drafter with `--spec-draft-n-max 2`** — 199.0 mean / 204.4 median tok/s,
   **+30.2% vs baseline**, with the highest draft acceptance (51%). Acceptance degrades
   monotonically with draft length (51% → 40% → 34% → 26% for n=2/3/4/6) and throughput
   falls with it; shorter drafts win because drafting cost is paid per token drafted.
2. **The corpus n-gram cache actively hurts** (−30.5%) on this thinking-model output:
   ~23% acceptance is far below break-even, and the model's reasoning tokens are not
   well-covered by the Czech/Rust corpus n-grams.
3. **ngram-mod (`--spec-default`) is a wash** (+0.8%): the n-gram-mod heuristic rarely
   fires on these prompts (drafted on only 3/8 requests).
4. Harness note: `bench_spec.py` had a post-summary crash (TypeError: set of dicts in the
   final spec-timings debug print) — fixed (JSON-deduped list) and verified exit 0.
   Minor known quirk: the `--max-tokens` CLI flag is parsed but the payload uses the
   internal `MAX_TOKENS` constant (512).

## Tuning (2026-12-15)

Follow-up sweep tuning the Phase 1A winner (DSpark drafter), including drafter combination:

| config | mean tok/s | median tok/s | vs baseline 152.9 |
|---|---|---|---|
| dspark n_max=1 | 191.6 | — | 1.25x, 64.8% acceptance |
| **dspark n2 + ngram-mod combined** (`--spec-type draft-dspark,ngram-mod --spec-draft-n-max 2`) | **202.7** | **209.4** | **1.33x** |
| probabilistic drafting | no gain | | |
| n-min variants | no-op | | |

Combined DSpark + ngram-mod drafting at n_max=2 is the new winner (202.7 mean / 209.4 median,
1.33x baseline); the recommended serving command below is updated accordingly.

## Recommended serving command

```bash
MODEL=/home/chleba/.lmstudio/models/unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf
DSPARK=/home/chleba/.cache/huggingface/hub/blobs/44/44d6371e1a59e511ba42a0056c79aa3518f5ecbe557790a05d229269c3883319
LD_LIBRARY_PATH=bin bin/llama-server -m "$MODEL" -ngl 99 -fa on \
  --host 127.0.0.1 --port 8710 \
  -md "$DSPARK" --spec-type draft-dspark,ngram-mod --spec-draft-n-max 2 -fa on --jinja
```

(GOTCHA: kill the server by PID — pidfiles in `logs/server_*.pid` — never
`pkill -f 'llama-server.*8710'`, which matches your own shell.)

## Artifacts

- Bench outputs: `logs/bench_{baseline,ngram_cache_warmed,ngram_mod,dspark,dspark_n2,dspark_n3*,dspark_n4,dspark_n6}.txt`
  (*dspark n_max=3 was run under tag `dspark` and re-confirmed as `harness_fix_check`)
- Server logs: `logs/server_<tag>.log`; cache build log: `logs/lookup_create.log`
- Raw per-prompt SPEC stats (draft_n / draft_n_accepted) are in each bench output.
