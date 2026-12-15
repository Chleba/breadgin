# Phase 1 Summary — Inkling-2-Mini Czech & Rust Adaptation (RTX 5090)

**Date:** 2026-12-15 · **Model:** `thinkingmachines/Inkling-2-Mini` (NVFP4, looped MoE:
24 layers, core 6–17 × 3 passes, hidden 2304, MoE 128e top-8) ·
**Workspace:** `~/Documents/inkling-ngram/` · **Runbook:** `inkling_2_mini_czech_coding_n_gram_memory_runbook.md`

**Verdict: Phase 1 exit criteria PASSED — but entirely via LoRA. Both n-gram mechanisms
(static lookup cache and neural memory) were tested and contribute nothing; do not scale
them into Phase 2 as designed.**

---

## 1. Environment

- RTX 5090 32 GB (sm_120), 62 GB RAM, CUDA toolkit /opt/cuda; 1.3 TB free disk.
- Serving: **Unsloth llama.cpp fork** `a57225816` (built from `~/.unsloth/llama.cpp`, CUDA sm_120)
  — the ONLY runtime that loads the looped-arch GGUF (upstream master rejects its
  `inkling2` loop tensor naming: `loop.core_start` vs `loop.start`, `loop_attn_down` vs
  `loop_q_ctrl_down`, combined `loop_res_query` vs per-layer `loop_msg_query`).
  Binaries in `~/Documents/inkling-ngram/bin/` (server + all 4 lookup tools + `draft-dspark`).
- Training: `.venv-torch` — torch 2.11.0+cu128, **transformers 5.27.1** (unsloth 2026.12.8
  HARD-REQUIRES ≥5.24 for `inkling2_loop`; 5.18 lacks it entirely), peft 0.22, trl 1.19,
  unsloth 2026.12.8. `causal_conv1d` NOT installed → slow reference fallback (correct, slower).
- Model artifacts: GGUF `~/.lmstudio/models/unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_M.gguf`;
  HF checkpoint `hf/Inkling-2-Mini/` (20.19 GB NVFP4 modelopt + 636 MB mtp.safetensors);
  DSpark drafter blob in HF cache (402 MB Q8_0, internal arch `dflash`, 3 blocks).

## 2. Phase 1A — Inference-time speculative decoding (zero training)

Corpus: 601 MB text (40% Czech: fineweb-2 `ces_Latn` + wikipedia `20231101.cs`;
50% Rust: Strandset-Rust-v1; 10% EN anchor: fineweb-edu) → static lookup cache
`corpus.lcs` 466.8 MB (~193M tokens, per-shard build + `llama-lookup-merge`).

Benchmarks (`bench_spec.py`, 8 Czech+Rust prompts, 512 max tokens, temp 0, greedy):

| config | mean tok/s | median | Δ vs baseline | acceptance |
|---|---|---|---|---|
| baseline (no spec) | 152.9 | 153.1 | — | — |
| ngram-cache (corpus-warmed `.lcs`) | 106.3 | 104.4 | **−30.5%** | 23.3% |
| ngram-mod (`--spec-default`) | 154.1 | 152.9 | +0.8% | engages 3/8 prompts |
| dspark n_max=1 | 191.6 | 198.5 | +25.3% | 64.8% |
| dspark n_max=2 | 199.0 | 204.4 | +30.2% | 51.0% |
| dspark n2 + probabilistic | 199.3 | 204.8 | +30.4% | 51.0% (no gain) |
| **dspark n2 + ngram-mod (combined)** | **202.7** | **209.4** | **+33.2% (1.33×)** | 51.1% |
| dspark n_max=3 | 186.9 | 191.1 | +22.2% | 40.3% |
| dspark n_max=4 | 181.0 | 181.1 | +18.4% | 34.4% |
| dspark n_max=6 | 166.4 | 158.2 | +8.8% | 26.4% |

**Winner command:**
```bash
LD_LIBRARY_PATH=bin bin/llama-server -m $MODEL -ngl 99 -fa on --host 127.0.0.1 --port 8710 \
  -md $DSPARK --spec-type draft-dspark,ngram-mod --spec-draft-n-max 2 -fa on --jinja
```

Findings: acceptance falls monotonically with draft length (51→26% for n=2→6) and throughput
tracks it; probabilistic draft sampling is a wash at temp 0; `--spec-draft-n-min` is a no-op
(drafter already drafts ~2/step); the corpus n-gram cache actively hurts — drafting overhead
exceeds acceptance gains on thinking-model output.

Gotchas: `llama-lookup-create` silently uses only the LAST `-f` file (build per-shard + merge);
kill llama-server by PID, never `pkill -f` with a self-matching pattern; thinking model —
completions land in `reasoning_content` first.

## 3. Phase 1B — LoRA + neural n-gram adapter SFT

**Preflight (PASS):** packed-NVFP4 loads in 18.2 GiB (`UNSLOTH_INKLING2_PACKED_EXPERTS=1`,
`FastModel.from_pretrained(..., load_in_4bit=False, device_map={'':0})`); **backward works
directly on packed NVFP4** — the runbook's BF16-cast contingency was NOT needed.
`MultiOrderNGramMemory` (runbook §6, hidden 2304, CPU sparse table 2^23×256 FP32 = 8 GiB host
RAM) attached via forward_pre_hook on `layers[6]`; verified: gate=0 → bitwise-identical logits,
fires exactly 1× per forward (later loop passes carry `messages` as 3rd positional arg —
there is NO `loop_step` identifier in this codebase; discriminate by arg count), sparse grads
flow (nnz=763 on a dummy batch).

**Data:** `sft_data/*.jsonl` — 91,495 examples / 49.1M tokens, mix 40.7% Czech /
50.9% Rust-code / 8.4% EN anchor. Sources: Strandset-Rust-v1 (40,698), udold/czech-legal-sft
(10,103), corpus-derived Czech synthetic pairs (19,641), Bluesky-CZ multi-turn (8,720),
no_robots + oasst2 EN anchor (12,333). OpenCodeReasoning-2 UNUSABLE (ships `question="-"` in
every row); oasst2 has only 12 Czech messages total. Dedup by assistant-content md5;
assistant turns 50–4000 est. tokens; 0 bad lines across all shards.

**Training** (`train_1b.py`): 150-step ngram warmup (SparseAdam lr=2e-3 CPU table + AdamW
3e-4 GPU head, LoRA frozen) → 1200 joint steps (LoRA r=16 α=32 on attention projections of
layers 6..17 only — 96 tensors / 3.34M params — lr 1e-4 cosine; table SparseAdam 1e-3).
seq 2048 packed (29,091 sequences, 59.6M tokens), accum=4, grad checkpointing.
**1350 steps in 3.29 h**, ~928 tok/s, 8.8 s/step, VRAM 18.35/22.93 GiB peak, loss 1.374 → ~1.0.
Checkpoints every 200 steps → `checkpoints/phase1b/step_001350.pt` (5.1 GB; 5,233,129 table rows).

## 4. Evaluation (held-out: 199 examples from `sft_data/val_000.jsonl`, assistant-only NLL)

| config | NLL/token | Δ vs base |
|---|---|---|
| base | 1.3631 | — |
| **full adapted (LoRA + ngram)** | **1.0949** | **−19.67%** (better on 199/199, SE 0.0175) |
| LoRA only (ngram gate zeroed, L2==0.0 verified) | 1.0946 | −19.70% |
| ngram only (no LoRA) | 1.3650 | +0.14% (noise) |

Generations (6 prompts, greedy, 400 tokens, no KV cache so the ngram hook sees training-time
shapes): base leaks English CoT planning into visible output and never answers on 3/6 prompts;
adapted answers directly in Czech and produces complete Rust — **both adapted Rust generations
pass `cargo check` 1.96.1** (dedup fn + tokio spawn/join). Chat small talk strictly improved.
One minor residual leak on the logic-puzzle prompt.

Sanity: 96/96 LoRA tensors loaded md5-verified (lora_B L2 0.4708, non-random); gate L2
0.375005 == training log; 5,233,129 table rows restored `torch.equal` True.
`fire 2` in training logs = forward + grad-checkpoint backward recompute re-fire — NOT double
application (eval path confirms fire-once).

## 5. N-gram ablation — the honest attribution

**The entire Phase 1B improvement is LoRA. The neural n-gram table contributes nothing
measurable on held-out data: marginal Δ = +0.03% NLL (full vs LoRA-only), within noise.**

- The gate learned to open (L2 0.375) and 5.2M/8.4M rows trained — but the injected features
  (hashed 2/3/4-gram embeddings of the CURRENT input tokens) are redundant with what attention
  already computes over those same tokens.
- Consistent with Phase 1A: the static corpus n-gram cache also lost (−30.5% throughput).
- **Both n-gram mechanisms in the runbook have now been tested and both underdeliver** for
  this looped architecture.

## 6. Conclusions & Phase 2 implications

1. **Keep:** the tuned serving config (dspark+ngram-mod, 1.33×) and the LoRA recipe
   (r=16 on looped-core attention, packed-NVFP4 training works out of the box).
2. **Drop as-designed:** the n-gram memory. If Phase 2 keeps any n-gram component, redesign it:
   inject into LATER loop passes (tokens the model hasn't attended to yet), or repurpose the
   table as a speculative drafter rather than a feature injector. Scaling the current design
   (bigger table, 750M–1.2B token mid-training) is not supported by evidence.
3. **Phase 2 recommendation:** continued pretraining of `Inkling-2-Mini-Base` (19.55 GB,
   identified, not downloaded) with pure LoRA on the looped core, reusing the proven data
   pipeline and training harness (`train_1b.py` minus the ngram module).

## 7. Artifact index

| path | content |
|---|---|
| `~/Documents/inkling-ngram/bin/` | Unsloth fork binaries (server, lookup tools) |
| `~/Documents/inkling-ngram/corpus/` + `corpus.lcs` | 601 MB corpus + 466.8 MB lookup cache |
| `~/Documents/inkling-ngram/{bench_spec.py,prompts_czech_rust.jsonl}` | serving benchmark harness |
| `~/Documents/inkling-ngram/logs/bench_*.txt`, `server_*.log` | all raw benchmark runs |
| `~/Documents/inkling-ngram/{ngram_memory.py,preflight_1b.py}` | n-gram module + preflight (PASS) |
| `~/Documents/inkling-ngram/{build_sft_dataset.py,sft_data/}` | dataset pipeline + shards |
| `~/Documents/inkling-ngram/{train_1b.py,checkpoints/phase1b/}` | training script + checkpoints |
| `~/Documents/inkling-ngram/{eval_1b.py,eval_outputs/}` | eval harness + raw results (incl. `--ablation`) |
| `evidence/inkling/PHASE1A_RESULTS.md` | 1A details + tuning section |
| `evidence/inkling/PHASE1B_EVAL.md` | 1B eval + ablation section |
| `evidence/inkling/PHASE1_SUMMARY.md` | this file |
