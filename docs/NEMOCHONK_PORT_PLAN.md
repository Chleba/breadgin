# NemoChonk-Nano-95B Port Plan — `glm53f-sm80` engine

Status: **Phase 0 in progress** · Created 2026-12-18 · Branch: `nemochonk-port`

Goal: serve `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano, 95.2B total / 6.7B
active MoE) on this machine's 4× CMP 170HX using our native Rust + CUDA sm_80 engine,
alongside (not replacing) the existing GLM-5.3-Flash serving path.

---

## 1. Target model (verified from HF repo, snapshot `734979ee`)

Source: model card + `params.json` at
`~/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/734979ee6f2e51b194a223139ce58b00f7a6dde2/`
(downloaded, 63.2GB, 4 consolidated shards + `params.json` + `tekken.json`).

| Spec | Value |
|---|---|
| Total / active params | 95.2B / 6.7B, MoE: 512 routed experts, top-10 + 1 shared, latent experts (`expert_latent_dim` 768, `expert_hidden_dim` 4096) |
| Layers | 72, hybrid pattern `M-M-M*EMEMEM*EMEMEMEM*…EMEM-M-` (M = GDP linear attn, E = DSA + MoE) |
| Attention | DSA sparse attention: indexer top-2048, 4 indexer heads d=128, NoPE, per-layer KV `sharing` pattern (7 "full" layers share KV), FP8 indexer + FP8 KV cache |
| Main attn | MQA: 16 q-heads × d=256, **1 KV head**, NoPE (`nope: "nope"`) |
| Linear layers | GDP: mamba2-style — qk 24 heads d=128, v 24 heads d=64, conv k=4, `output_gate: mamba2`, softplus decay, 3 householder |
| Precision | Routed experts **MXFP4** (packed, 32-elem blocks); everything else **FP8 e4m3 block-quant** (block 32, ue8m0 scales); `unemb_logits_in_fp32` |
| Context | 1,048,576 tokens; vocab 262,144 (tekken n4-v6) |
| Extras | MTP head (1 layer, depth 3, MoE) for speculative decode; vision encoder (ViT 30 layers, d=2048, patch 14, img 1540) |
| Sampling | temp=1.0, top_p=1.0, min_p=0.005; reasoning effort low/high/max |
| License | Mistral 5 Ecosystem Open-Weight License (check terms before any commercial use) |

## 2. Machine constraints

- 4× NVIDIA CMP 170HX (GA100, **SM 8.0**), 64GB HBM2e each, ~1.5TB/s/card; **no native FP8** (dequant on load or on the fly); no bf16 tensor-core advantage issues (Ampere has BF16 MMA).
- PCIe **Gen2 x16** (~8GB/s), all PHB, P2P disabled → PP (pipeline) is the right multi-GPU strategy; engine already does PP4 with XferLink.
- 6c/12t i7-5930K, 62GB RAM — fine for mmap'd layer-streaming loads.
- Disk: ~35GB free after cleanup + download. **Phase 1 build needs headroom — keep build artifacts lean.**
- **Production constraint:** `glm53f-sm80` (pid varies) serves GLM-5.3-Flash on port 8000 from
  `~/models/GLM-5.3-Flash-W4A16-MTP` + `GLM-5.3-Flash-DFlash2`, occupying ~60GB on every GPU.
  This session itself runs through it. Rules: never kill it from agent work; all port work on a
  git branch; GPU testing only in an agreed maintenance window.

## 3. Why not vLLM (findings, 2026-12-18)

- vLLM stable 0.35.0 (latest) **cannot load** the model: `adapt_config_dict` asserts
  `Mistral DSA requires MLA + MoE` — NemoChonk uses sparse MQA, not MLA
  (`vllm/transformers_utils/configs/mistral.py`).
- Support lands in PR [vllm-project/vllm#75326](https://github.com/vllm-project/vllm/pull/75326)
  ("Add Mistral 5 NemoChonk (Nano and Flash)") — open, unmerged, +12,146 lines; no prebuilt
  wheel; author tested on **B300/H200 only**; zero mentions of Ampere/sm80 in the PR.
- SGLang: no support at all.
- Conclusion: even if we built the PR, SM 8.0 support is unproven upstream. Our engine is
  already SM 8.0-native and already implements the same architectural family (GLM-5.3-Flash =
  hybrid KDA linear attention + DSA + MoE + MTP-style speculative decode).

## 4. Engine reuse map (factual, from codebase survey)

Engine: `~/glm5.3-flash-sm80/` — Rust workspace, 5 crates + `cuda/glm5_kernels.cu` (11.7k LoC,
~110 kernels). Key facts:

| Component | Location | Reuse for NemoChonk |
|---|---|---|
| DSA stack (indexer topk, sparse flash MLA, KV pools) | `cuda/glm5_kernels.cu` ~L4779–9900, `engine/src/model.rs` `run_dsa_forward` | **Adapt**: NemoChonk DSA is MQA (1 KV head d=256) + per-layer KV sharing; GLM variant is MLA-latent. Same kernel skeleton, different head geometry + sharing mask. |
| KDA linear attention (conv1d, chunk32 scan, recurrent decode) | `.cu` L5961–7450, `run_kda_forward` | **Skeleton for GDP**: different recurrence math (mamba2 gate, softplus decay, householder 3, qk128/v64). Biggest single kernel lift. |
| MoE (router topk, dedup, grouped Marlin W4A16) | `.cu` L1066–4400, 9993, `run_moe_forward` | **Reuse structure**; quant differs (see §5). |
| BF16 GEMMs (`gemm_bf16_*`, `linear_f32_wbf16_fast`) | `.cu` L362–962 | **Reuse as-is** for the BF16-dequant load path. |
| PP4 pipeline (stage workers, XferLink, slot/KV pool, prefix cache) | `engine/src/pipeline.rs` (3.4k LoC), `model.rs` `DEFAULT_SPLITS_4GPU` | **Parameterize**: 72 layers → 18/18/18/18; remove 45-layer hardcoding in `config.rs::validate()` and `pipeline.rs` assert. |
| Safetensors loader | `engine/src/safetensors.rs` (227 LoC) | **Extend**: add MXFP4 + FP8 e4m3 dtypes with dequant-to-BF16 (currently BF16/F32/I32 only). |
| Tokenizer | `engine/src/chat.rs` `Glm5Tokenizer` (HF `tokenizers` crate) | **Reuse** after one-time `tekken.json → tokenizer.json` conversion (different schema; conversion script, not engine code). |
| Chat template | `engine/src/chat.rs` `format_chat_prompt_full` | **New** Mistral template in a NemoChonk module; GLM one untouched. |
| Server/API/dashboard/infer-kit | `crates/server`, `crates/infer-kit` | **Reuse as-is**; `InferenceBackend` trait is model-agnostic; add a second `backend_adapter` impl. |
| Vision / DFlash2 | `vision.rs`, `dflash2.rs` | **Defer** (Phase 2): NemoChonk ViT differs; its MTP head needs its own drafter path. |

Hardcoded-to-GLM items that must be parameterized: `config.rs` validation (45 layers, layer-type
pattern, `hc_mult==4`), `pipeline.rs` `assert_eq!(num_stages, 4)` + splits, tensor-name prefixes
(`model.language_model.layers.N.*` → NemoChonk `consolidated` naming), vocab sizes.

## 5. Key design decisions

1. **BF16-dequant load path first.** Dequant MXFP4 experts + FP8 everything-else → BF16 at load.
   ~190GB BF16 total ≈ 47GB/stage + KV → fits 64GB/card. Reuses all existing BF16 GEMM/Marlin
   paths; zero new quant kernels for correctness. Packed-MXFP4 expert kernels (~16GB/stage) are a
   Phase 2 perf item.
2. **PP4 with 18/18/18/18 split.** 72 layers ÷ 4 stages; embed on stage 0, lm_head (+later MTP)
   on stage 3. Same XferLink mechanism.
3. **New code lives in `engine/src/nemochonk/`** (config, weights mapping, chat, model) — the GLM
   path stays byte-identical. Architecture dispatch at the server/adapter level.
4. **KV cache: BF16 first** (FP8 KV is a Phase 2 memory optimization; card says FP8 KV but BF16
   is correct-by-construction and we have the VRAM at 1M ctx? — no: 1M ctx KV in BF16 won't fit;
   cap `max_ctx` per VRAM budget, raise in Phase 2 with FP8 KV).
5. **Validation strategy:** Phase 0 is CPU-only (config parse, dequant correctness vs reference,
   shard mapping, tokenizer round-trip, template golden tests). Phase 1 needs a maintenance
   window: greedy decode parity spot-checks against known-good outputs (e.g. short prompts with
   deterministic sampling), `cpu_oracle.rs`-style numerics checks per layer.

## 6. Phases

### Phase 0 — CPU-only foundations (no GPU, no downtime) ← current
- [ ] `NemoChonkConfig` (serde from `params.json`) + validation (72 layers, hybrid pattern, MoE/DSA/GDP shapes)
- [ ] Safetensors: MXFP4 (packed 32-block) + FP8 e4m3 (block-32, ue8m0 scales) readers → BF16, with synthetic-tensor unit tests
- [ ] Weight-name mapping module: shard index → per-stage (18/18/18/18) layer assignment, verified against the real downloaded `consolidated.safetensors.index.json`
- [ ] `tools/tekken_to_tokenizer.py`: tekken.json → tokenizer.json; round-trip tests (vocab 262,144)
- [ ] Mistral chat template module + golden tests
- [ ] `cargo check --workspace` + `cargo test` green; GLM path untouched

### Phase 1 — GPU integration (needs maintenance window)
- [ ] GDP recurrence kernels (port KDA skeleton: conv1d + chunked scan + recurrent decode)
- [ ] DSA-MQA adaptation (head geometry, KV sharing pattern)
- [ ] Wire 72-layer PP4 pipeline; load real weights; greedy parity checks
- [ ] Context cap per KV VRAM budget; measure tok/s vs GLM baseline

### Phase 2 — perf & extras
- [ ] Packed-MXFP4 grouped expert kernels (Marlin-style)
- [ ] MTP speculative decoding (1-layer MoE drafter)
- [ ] FP8 KV cache + indexer; vision encoder; CUDA graphs

## 7. Risks

- GDP kernel numerics (softplus decay + householder) — mitigate with per-layer reference checks.
- DSA `sharing` pattern semantics (which layers share which KV) — read carefully from params.json
  `dsa.sharing` list (`off`×5,`full`,…); verify against vLLM PR #75326 implementation when in doubt.
- MXFP4 pack layout assumptions — verify against actual shard bytes early in Phase 0.
- Disk headroom for Phase 1 build artifacts (~5-10GB) — clean as we go.
- License: Mistral 5 Ecosystem Open-Weight License — review before any external/commercial serving.
