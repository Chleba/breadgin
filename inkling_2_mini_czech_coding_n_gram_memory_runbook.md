# Two-Phase Engineering Runbook: Adding N-Gram Memory to `Inkling-2-Mini` for Czech & Multi-Language Coding (Rust + Systems + Gemini 4 Neon) on a Single RTX 5090

## 1. Strategic Roadmap: Fast Results First, Deep Architecture Second

Training a full chat, tool-use, and RL pipeline from a raw base checkpoint on a single **RTX 5090 (32 GB VRAM)** takes weeks before producing a usable assistant. Instead, use a **two-phase progressive approach** where every dataset, compiler gate, and n-gram artifact built in Phase 1 directly transfers into Phase 2:

* **Phase 1 — Fast-Track Usable Assistant (`2–4 Days` Total):**
  * **Target Model:** Post-trained [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (already aligned for chat, reasoning, and coding).
  * **N-Gram Integration:**
    * **1A (Zero-Training Instant Baseline, `< 4 Hours`):** Build an inference-time **Token-Aligned N-Gram Lookup & Logit/Speculative Engine** (using Inkling's exact tokenizer) over Czech + Rust/systems corpora for immediate domain recall and faster looped inference.
    * **1B (Targeted SFT LoRA + N-Gram Feature Adapter, `1–2 Days`):** Attach a lightweight LoRA + zero-init gated N-Gram lookup (`layers 6..17`) and fine-tune on high-signal Czech + Rust/multi-language instruction/completion pairs (preserving existing chat/tool behavior).
  * **Exit Criteria to Advance to Phase 2:** Measurable improvement on held-out Czech fluency/QA and Rust `cargo test` pass@1 without breaking chat formatting or general reasoning.

* **Phase 2 — Deep Pre-Loop Architectural Integration (`1–2 Weeks`):**
  * **Target Model:** [`thinkingmachines/Inkling-2-Mini-Base`](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base) (clean 24-layer looped MoE pretraining checkpoint: prelude `0..5`, 3× recurrent core `6..17`, coda `18..23`).
  * **N-Gram Integration:** Graft the full CPU-offloaded **Multi-Order Neural N-Gram Memory Module (2/3/4-grams)** directly before Layer 6 so all 3 recurrent passes natively reason over learned n-gram representations during continued pretraining, followed by SFT using the exact Phase 1 instruction dataset.

---

## 2. Single RTX 5090 Hardware & Memory Budget

| Component | Phase 1A (Inference N-Gram) | Phase 1B (`Inkling-2-Mini` LoRA + N-Gram) | Phase 2 (`Inkling-2-Mini-Base` Deep Pre-Loop) |
| :--- | :--- | :--- | :--- |
| **Model Weights (NVFP4 / MXFP8)** | ~16.5 GB VRAM | ~16.5 GB VRAM | ~16.5 GB VRAM |
| **Trainable GPU Params (BF16)** | 0 GB (Frozen) | ~0.45 GB (LoRA `r=16` + N-Gram Head) | ~0.55 GB (LoRA `r=16` + N-Gram Head) |
| **Activations + Grad Checkpointing** | ~2.0 GB KV Cache | ~7.5 GB (`seq_len=2048`, `bs=1`) | ~8.0 GB (`seq_len=2048`, `bs=1`) |
| **Total RTX 5090 VRAM** | **~18.5 GB / 32 GB** | **~24.5 GB / 32 GB** | **~25.0 GB / 32 GB** |
| **N-Gram Table (Host CPU RAM)** | ~2–4 GB (KenLM / Suffix Array) | ~8.6 GB (`8.38M × 256` FP32 `sparse=True`) | ~8.6 GB (`8.38M × 256` FP32 `sparse=True`) |
| **CPU Optimizer States (`SparseAdam`)** | 0 GB | ~17.2 GB FP32 | ~17.2 GB FP32 |
| **Total Host System RAM** | **16 GB+** | **48–64 GB+** | **48–64 GB+** |

---

## 3. Curated Datasets & Gemini 4 Neon Distillation (Shared Across Phase 1 & Phase 2)

All datasets below stream directly in Parquet/Arrow format (no raw S3 blob retrieval required) and use **Inkling's exact tokenizer**.

### A. Czech Language Corpora (`40%` Mix)
1. **Modern Czech Web & Technical Prose (`30%`):**
   * [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (`ces_Latn`) — Deduplicated Czech web text capturing rich inflectional morphology (7 cases, verb aspects, clitics) and technical phrasing.
2. **Encyclopedic & Factual Czech (`10%`):**
   * [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.cs`) — Clean, high-precision Czech prose.

### B. Rust & Multi-Language Coding Corpora (`50%` Mix)
1. **Compiler-Verified Rust Tasks & Crates (`15%`):**
   * [`Fortytwo-Network/Strandset-Rust-v1`](https://huggingface.co/datasets/Fortytwo-Network/Strandset-Rust-v1) — 191,008 verified Rust samples across 2,383 crates (generation, refactoring, borrow-checker/lifetime fixes, unit tests; 94.3% compile pass rate).
2. **Rust Reasoning Traces (`5%`):**
   * [`WrittenWithRust/Strandset-Rust-Think-TR`](https://huggingface.co/datasets/WrittenWithRust/Strandset-Rust-Think-TR) — Step-by-step Rust reasoning traces tailored for looped inference.
3. **Pre-Materialized Multi-Language Source Code (`15%`):**
   * [`jordangong/the-stack-v2-smollm3`](https://huggingface.co/datasets/jordangong/the-stack-v2-smollm3) — Filter `data/Rust`, `data/TypeScript`, `data/C++`, `data/SQL`, `data/Go`, and `data/Shell`.
4. **Multi-Language Systems & Algorithmic Reasoning (`5%`):**
   * [`nvidia/OpenCodeReasoning-2`](https://huggingface.co/datasets/nvidia/OpenCodeReasoning-2) — Verified multi-language coding problems and reasoning chains.
5. **Compiler-Verified `gemini-4-neon` Synthetic Distillation (`10%`):**
   * Custom distilled corpus generated via **`gemini-4-neon`** (`google-genai` async batch API, `thinking_level="high"`) covering Rust crates (`tokio`, `axum`, `serde`, `sqlx`), TypeScript/C++/SQL refactoring, and **Czech-prompted → multi-language code** instructions.
   * **Mandatory Compiler Gate:** Every generated snippet must pass `cargo check --tests` (for Rust) or `tsc --noEmit` / `g++ -fsyntax-only` / `py_compile` before entering the training or n-gram corpus.

### C. General Reasoning Anchor (`10%` Mix)
* [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`) — Prevents drift on general reasoning.

---

## 4. Phase 1: Fast-Track Usable Model (`Inkling-2-Mini`)

### Phase 1A: Zero-Training Inference N-Gram Engine (`< 4 Hours`)
Get immediate usability and speed gains without modifying weights:
1. Download [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and tokenize the Section 3 Czech + Rust/code corpus into a token-ID binary stream using Inkling's tokenizer.
2. Build a 4-gram / 5-gram token index (e.g., KenLM or memory-mapped suffix array) over the tokenized corpus.
3. Serve `Inkling-2-Mini` on the RTX 5090 with:
   * **N-Gram Speculative Drafting:** Draft candidate token spans from the corpus + prompt n-gram table and verify in parallel (accelerating the 48-layer-visit looped forward pass).
   * **Optional Adaptive Logit Interpolation:** Blend $P_{\text{final}} = (1 - \lambda) P_{\text{Inkling}} + \lambda P_{\text{ngram}}$ with small $\lambda \in [0.05, 0.15]$ active only when Inkling's token entropy is high (e.g., rare Czech inflections or crate symbol names).

### Phase 1B: Lightweight SFT LoRA + Neural N-Gram Adapter (`1–2 Days`)
Upgrade from static n-gram lookup to learned neural n-gram embeddings while preserving `Inkling-2-Mini`'s chat template:
1. **Autograd Pre-Flight Check:** Run a 1-step dummy forward/backward pass on `Inkling-2-Mini`. If NVFP4 kernels block input-activation `backward()`, cast **only** attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) in looped layers `6..17` to `torch.bfloat16` (~1.4 GB extra VRAM) while keeping all MoE experts quantized.
2. **Attach `MultiOrderNGramMemory` (Section 6) before `layers[6]`** (firing once per forward pass on `loop_step == 0`) + **PEFT LoRA** (`r=16`, `lora_alpha=32`) on `layers[6..17]` attention projections.
3. **Train on `50M–150M` Chat-Formatted Tokens (`~6–12 Hours` on RTX 5090):**
   * Format all `Strandset-Rust`, `OpenCodeReasoning-2`, `gemini-4-neon` verified distillation, and Czech instruction/QA pairs using `Inkling-2-Mini`'s native chat template (`loss_mask` applied to user prompt tokens so loss computes only on assistant reasoning + code/Czech responses).
   * **Warmup (`150` steps):** Train `ngram_mem` alone (`SparseAdam` `lr=2e-3`, GPU head `lr=3e-4`) with LoRA frozen.
   * **Joint SFT (`800–1,500` steps):** Unfreeze LoRA (`lr=1e-4`, cosine decay) + `ngram_mem` (`SparseAdam` `lr=1e-3`).

---

## 5. Phase 2: Deep Pre-Loop Integration (`Inkling-2-Mini-Base`)

Execute Phase 2 **only after** Phase 1 confirms strong benchmark gains and validates your data/n-gram pipeline:

1. **Swap Checkpoint to [`thinkingmachines/Inkling-2-Mini-Base`](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base)** while reusing the exact same `MultiOrderNGramMemory` module and verified dataset shards.
2. **Stage 2A — Continued Pretraining / Mid-Training (`750M–1.2B` Tokens, `~48–72 Hours` on RTX 5090):**
   * Pack raw Czech (`40%`), Rust/multi-language code + verified Neon distillation (`50%`), and `fineweb-edu` (`10%`) into contiguous `2049`-token blocks.
   * Train `ngram_mem` alone for `500` warmup steps (`32M` tokens), then jointly train `ngram_mem` + LoRA (`layers 6..17`) so the 3× recurrent block learns to natively incorporate n-gram priors from scratch.
3. **Stage 2B — Supervised Fine-Tuning (`~6–12 Hours`):**
   * Apply the Phase 1B chat-formatted instruction + verified Neon distillation dataset (`50M–150M` tokens) to endow the adapted base model with clean assistant turn formatting and reasoning structure.

---

## 6. Reference Implementation: `MultiOrderNGramMemory` (`ngram_memory.py`)

```python
import torch
import torch.nn as nn

class MultiOrderNGramMemory(nn.Module):
    """
    CPU-offloaded sparse n-gram embedding table (2/3/4-grams) + GPU projection & zero-init gate.
    Injected once immediately prior to Inkling's 3x looped block (Layer 6).
    """
    def __init__(
        self,
        hidden_size: int,
        table_size: int = 8_388_608,  # 2^23 buckets (~8.6 GB FP32 in host RAM)
        embed_dim: int = 256,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.table_size = table_size
        # Stored in system RAM; SparseAdam updates only rows touched in the current batch
        self.table = nn.Embedding(table_size, embed_dim, sparse=True)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.02)

        # Projection, RMSNorm, and gate live on RTX 5090 (BF16)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim * 3, hidden_size, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size, bias=False),
        )
        self.norm = nn.RMSNorm(hidden_size)
        # Zero-init channel-wise gate preserves exact pretrained behavior at step 0
        self.gate = nn.Parameter(torch.zeros(1, 1, hidden_size))

    @torch.no_grad()
    def _compute_ngram_hashes(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t0 = input_ids
        t1 = torch.roll(t0, shifts=1, dims=1); t1[:, 0] = 0
        t2 = torch.roll(t0, shifts=2, dims=1); t2[:, :2] = 0
        t3 = torch.roll(t0, shifts=3, dims=1); t3[:, :3] = 0

        p0, p1, p2, p3 = 1000003, 1000033, 1000037, 1000039
        h2 = ((t0 * p0) ^ (t1 * p1)) % self.table_size
        h3 = ((t0 * p0) ^ (t1 * p1) ^ (t2 * p2)) % self.table_size
        h4 = ((t0 * p0) ^ (t1 * p1) ^ (t2 * p2) ^ (t3 * p3)) % self.table_size
        return h2.cpu(), h3.cpu(), h4.cpu()

    def forward(self, hidden_states: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        device = hidden_states.device
        dtype = hidden_states.dtype

        h2_cpu, h3_cpu, h4_cpu = self._compute_ngram_hashes(input_ids)

        e2 = self.table(h2_cpu).to(device=device, dtype=dtype, non_blocking=True)
        e3 = self.table(h3_cpu).to(device=device, dtype=dtype, non_blocking=True)
        e4 = self.table(h4_cpu).to(device=device, dtype=dtype, non_blocking=True)

        concat_emb = torch.cat([e2, e3, e4], dim=-1)
        mem_delta = self.norm(self.proj(concat_emb))
        return hidden_states + self.gate.to(dtype=dtype) * mem_delta
```

---

## 7. Orchestration Harness Execution Checklist

### Phase 1: Fast-Track Usable Model (`Inkling-2-Mini`)
* [ ] **Step 1.1 (Setup & Neon Distillation):** Download `thinkingmachines/Inkling-2-Mini`; run `gemini-4-neon` async distillation for Rust + multi-language + Czech coding tasks and filter 100% through `cargo check` / `tsc` / `g++` / `py_compile`.
* [x] **Step 1.2 (Phase 1A Instant N-Gram Baseline):** Build token-aligned n-gram index over Czech (`fineweb-2` `ces_Latn` + `wikipedia`) and Rust/code (`Strandset-Rust-v1` + `the-stack-v2-smollm3` + verified Neon data); benchmark inference speed and Czech/Rust quality.
  *Outcome (2026-12-15, tuned): DSpark + ngram-mod combined drafter `--spec-type draft-dspark,ngram-mod --spec-draft-n-max 2` wins at 202.7 mean tok/s (1.33x vs 152.9 baseline, 209.4 median); the corpus n-gram cache LOSES 30% on thinking-model output (23% acceptance) — see `evidence/inkling/PHASE1A_RESULTS.md`.
* [x] **Step 1.3 (Autograd Check & Hook Test):** Verify 1-step backward pass on RTX 5090 (apply selective BF16 cast to `layers[6..17]` attention projections only if NVFP4 input-grad backward requires it) and confirm `MultiOrderNGramMemory` fires once per forward pass (`loop_step == 0`).
  * Outcome (2026-12-15): PASS — backward works directly on packed NVFP4 (no BF16 cast needed); fire-once verified via arg-count discrimination (no `loop_step` identifier exists; later loop passes carry `messages` as 3rd positional arg). See `evidence/inkling/PHASE1_SUMMARY.md` §3.
* [x] **Step 1.4 (Phase 1B Fast SFT + N-Gram Run):** Train `ngram_mem` warmup (`150` steps) + joint SFT LoRA (`800–1,500` steps) on chat-formatted Czech + Rust/code data (`~6–12h`); evaluate against Phase 1A baseline.
  * Outcome (2026-12-15): DONE in 3.29h (1350 steps, 49.1M-token dataset); held-out NLL −19.67% (199/199 improved), CoT leakage eliminated, Rust gens pass `cargo check` — BUT ablation attributes 100% of the gain to LoRA; the neural n-gram table adds +0.03% (noise). See `evidence/inkling/PHASE1_SUMMARY.md` §4–5.

### Phase 2: Deep Pre-Loop Integration (`Inkling-2-Mini-Base`) — *Run After Phase 1 Gate Passes*
* [ ] **Step 2.1 (Pack Pretraining Shards):** Pack `750M–1.2B` tokens (`40%` Czech, `50%` Code + Neon distillation, `10%` `fineweb-edu`) into `uint32` `seq_len=2049` `.bin` shards.
* [ ] **Step 2.2 (Stage 2A Continued Pretraining):** Train `MultiOrderNGramMemory` (`500`-step warmup) + LoRA (`layers 6..17`) on `Inkling-2-Mini-Base` (`~48–72h` on RTX 5090).
* [ ] **Step 2.3 (Stage 2B Chat/Reasoning SFT & Final Eval):** Run Phase 1B SFT dataset on the adapted base model and benchmark Phase 1B vs. Phase 2B on Czech QA/fluency and Rust `cargo test` pass@1.