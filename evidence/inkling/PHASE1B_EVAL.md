# Phase 1B Evaluation — Inkling-2-Mini LoRA + neural n-gram adapter (step_001350)

**Date:** 2026-12-14 · **Hardware:** 1× RTX 5090 (32 GiB) · **Script:** `eval_1b.py` ·
**Raw outputs:** `eval_outputs/` (`summary.json`, `generations_base.md`, `generations_adapted.md`, `report.md`)

## Setup

- Base: `hf/Inkling-2-Mini` (NVFP4, packed experts via `UNSLOTH_INKLING2_PACKED_EXPERTS=1`),
  unsloth `FastModel.from_pretrained(max_seq_length=2048, load_in_4bit=False, device_map={'':0})`,
  ~15 s load. Each config evaluated in a **fresh subprocess** to guarantee full VRAM release.
- Adapted: identical load + peft wrap (LoRA r=16 α=32 dropout=0.05 on attention projections of
  looped-core layers 6..17, exact same `target_modules` as `train_1b.py`) → all 96 checkpoint
  LoRA tensors copied by exact param-name match (96/96, zero mismatches) → `MultiOrderNGramMemory`
  attached with **byte-identical hook wiring** to `train_1b.py` (decoder pre-hook resets the
  loop-pass counter; `layers[6]` pre-hook fires only on the first pass) → ngram head + the
  5,233,129 touched sparse-table rows restored from `checkpoints/phase1b/step_001350.pt`.
- Held-out loss: 199/200 sampled examples of `sft_data/val_000.jsonl` (seed 42; 1 dropped by the
  min-length filter), assistant-only loss mask with the **verbatim training tokenization**
  (`tokenize_example` from `train_1b.py`), seq capped at 2048, greedy batch-1 forwards.
- Generation: 6 fixed prompts, greedy, max_new_tokens 400, **no KV cache** — every forward sees
  the full token sequence, exactly the training-time shape, so the n-gram hook receives matching
  `(hidden_states, input_ids)`.

## Held-out loss (mean assistant NLL/token, 57,510 assistant tokens)

| config | NLL/token | Δ vs base |
|---|---|---|
| base | 1.3631 | — |
| adapted (step 1350) | **1.0949** | **−19.67%** |

Paired per-example: adapted better on **199/199** examples, worse on 0; mean ΔNLL −0.379
(SD 0.247, SE 0.0175) — improvement is uniform, not driven by a few examples.

## Generation comparison (highlights; full text in `eval_outputs/`)

The dominant qualitative difference: **the base model leaks English chain-of-thought planning
into its visible output** ("The user asks in Czech: … Need answer in Czech. Need explain…"),
often consuming all 400 tokens without ever producing the answer. The adapted model answers
directly, in the requested language, within the token budget.

| prompt | base | adapted |
|---|---|---|
| Czech QA: borrow checker | 400 tokens of leaked English planning, **no actual answer produced** | clean, correct Czech explanation: *"Borrow checker je nástroj v Rustu, který zajišťuje bezpečnost paměti bez použití garbage collectoru…"* with the 3 ownership/borrowing rules |
| Czech QA: why is the sky blue | long English planning leak, Czech answer starts but is **truncated mid-sentence** at 400 tokens | complete concise Czech answer naming *Rayleighovo rozptýlení* |
| Rust: case-insensitive dedup | correct code, but buried in leaked reasoning, explanation truncated | clean complete `fn dedup_case_insensitive` + `main` example — **`cargo check` PASS** |
| Rust: tokio spawn/await | 400 tokens of pure planning, **no code produced** | complete `#[tokio::main]` example with two `tokio::spawn` tasks + `tokio::join!` — **`cargo check` PASS** |
| Logic puzzle (Anna/Mark/Zoe) | correct (Zoe), with scaffolding leak | correct (Zoe); short leak remnant then clean answer |
| Chat small talk ("Jak se máš?") | meta-planning leak, then a serviceable Czech reply | natural in-persona Czech: *"Mám se dobře, děkuji. V práci mám teď klid, takže si můžu dovolit víc času věnovat rodině."* |

## Sanity checks

| check | value | expected |
|---|---|---|
| LoRA tensors loaded by exact name | 96/96 | 96 |
| LoRA probe md5 (layers.6 q_proj lora_B) vs checkpoint | match | match |
| lora_B probe L2 norm | 0.4708 | ≫ 0 (init is zeros → weights are trained, not random) |
| ngram gate L2 norm | 0.375005 | matches training log (0.37500473856925964) |
| nonzero sparse-table rows | 5,233,129 | training log: 5,233,129 ✓ (rows restored verbatim, `torch.equal` True) |

### Fire-count finding

Per **eval** forward (no backward): `layers[6]` hook invoked **3×** (the 3 loop passes),
n-gram delta applied **exactly 1×** — fire-once semantics intact, identical attach code to
training. The training log's `fire 2` per step is **not** a double-application in a single
forward: `train_1b.py` wraps the whole forward+loss in `torch.utils.checkpoint`, and the
backward **recompute re-fires** the decoder pre-hook (counter reset) + layer-6 hook, so the
counter accumulates forward (1) + recompute (1) = 2 per optimizer-step log line. The model was
trained with exactly this behavior, and the eval path (no checkpointing, no backward) confirms
the underlying per-forward semantics is fire-once.

## cargo check (adapted Rust generations, `cargo 1.96.1`)

| generation | verdict |
|---|---|
| dedup `Vec<String>` case-insensitively | **PASS** |
| tokio spawn/join example (tokio 1, features full) | **PASS** |

## Verdict on runbook exit criteria

**PASS — improved, not broken.**
- *Measurable improvement on held-out Czech fluency/QA + Rust coding:* −19.67% NLL
  (1.3631 → 1.0949), 199/199 val examples improved; qualitatively the adapted model produces
  complete, correct Czech answers and compiling Rust code where the base leaks reasoning
  scaffolding and often never answers.
- *Chat formatting not broken:* strictly improved — the base model's visible chain-of-thought
  leakage is gone; the adapted model answers directly in the conversation language.
- *General reasoning not broken:* logic puzzle answered correctly by both; adapted output is
  cleaner (a short leak remnant remains on this one prompt).

## Ablation: n-gram table attribution

Two additional configs evaluated on the **same 199 examples, identical tokenization/seed**
(`eval_1b.py --mode adapted --ablation {lora_only,ngram_only}`; raw outputs in
`eval_outputs/adapted_{lora_only,ngram_only}_results.json`):

- **lora_only** — full adapted load, then `ngram.gate.zero_()` (hook still fires, delta ≡ 0).
- **ngram_only** — base model + ngram module attached, ONLY the ngram head (proj/norm/gate) +
  5,233,129 sparse table rows loaded from the checkpoint; **0 LoRA tensors** (no peft wrap).

| config | NLL/token | Δ vs base |
|---|---|---|
| base | 1.3631 | — |
| ngram_only (ngram head+table, no LoRA) | 1.3650 | **+0.14%** (no improvement) |
| lora_only (LoRA, gate zeroed) | **1.0946** | **−19.70%** |
| full (LoRA + ngram) | 1.0949 | −19.67% |

**Attribution:** the n-gram marginal contribution is **full − lora_only = +0.031% NLL**
(i.e. the n-gram pathway is marginally *worse* than LoRA alone on held-out data, well within
noise: paired per-example SE is 0.0175 NLL), and ngram_only vs base is +0.14% — the sparse
n-gram table contributes **nothing measurable** to held-out loss by itself. Qualitatively it
matches: lora_only generations are indistinguishable from the full adapted model (clean Czech
borrow-checker explanation, natural small talk, compiling tokio example — the CoT-leakage fix
is entirely LoRA), while ngram_only reproduces the base model's leaked-planning behavior.
Interpretation: the n-gram pathway (a 2^23×256 CPU table injected at layer 6 with a learned
gate of norm 0.375) did not learn features that generalize beyond what the LoRA already
captures; its 5.2M touched rows were trained on the same data the LoRA saw, and at inference
the gate-modulated delta adds no net signal on held-out examples. For Phase 2 this argues for
either dropping the n-gram component or re-designing its input (e.g. fire on later passes /
different injection point) rather than scaling the table.

**Gate-zeroing verification (lora_only):** after `ngram.gate.zero_()`, gate L2 == **0.0
exactly** (asserted in-script, `sanity.gate_zeroed=true`, `gate_norm_after_zero=0.0`); the
layer-6 hook still fires once per forward (fire report: 3 hook invocations, 1 application) but
the applied delta is identically zero. **ngram_only verification:** 0 LoRA tensors loaded (no
peft wrap), gate L2 == 0.375005 (checkpoint value), table rows restored verbatim
(`torch.equal` True).
