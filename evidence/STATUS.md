# Status

## Current State — Qwen4-35B-A3B on RTX 5090 (sm_120) — 2026-12-13

**Status: WORKING — production-quality single-GPU engine with lossless speculative decoding.**

> **⚠️ CHECKPOINT PROVENANCE (2026-12-14):** the Hub repo `asf0/Qwen4-35B-A3B-GPTQ-Int4` was
> deprecated on 2026-12-13 with its weights REMOVED — the local copy `./models/Qwen4-35B-A3B-GPTQ-Int4`
> is now the only known copy in existence (treat as irreplaceable; back it up).
> Details, successor analysis, and migration scope: [notes/qwen4/CHECKPOINT_PROVENANCE.md](../notes/qwen4/CHECKPOINT_PROVENANCE.md).

- **What works:** full qwen4-35b-a3b W4A16 inference on 1× RTX 5090 (`sm_120`): 40 layers
  (30 GDN + 10 QSA interval 4), 256-expert MoE (top-8 + 1 shared), PLE n-gram embedding at
  layer idx 1 (19.07 GiB pinned host RAM, zero-copy UVA); loads in ~18 s (22.12 GiB VRAM)
  from `./models/Qwen4-35B-A3B-GPTQ-Int4` (43 GB, `mtp.*` tensors included). OpenAI-compatible
  server + CLI with family-aware model ids (`qwen4-35b-a3b`), config-driven dashboard dims
  (40×256), and both speculative drafters wired end-to-end.
- **Performance (700-token server completions, temp 0, RTX 5090, final decode-perf campaign
  state DP2c, r3):** plain 118.5 tok/s; DFlash2 K=3 141.6 (1.19x); MTP K=1 133.2 (1.12x);
  **MTP K=2 141.4 (1.19x) — recommended default** (`--drafter mtp --mtp-k 2`, loads from the
  main checkpoint, no extra dir); MTP K=3 130.5 (1.10x). Full table + acceptance stats +
  per-stage sweep history: [mtp/sweep/SUMMARY.md](mtp/sweep/SUMMARY.md).
- **Decode-perf campaign BANKED (DP1 → DP2a → DP2b → DP2c, plain decode 67.5 → 83.2 → 116.7 →
  118.5 tok/s = 1.76x, step time 14.3 → 8.40 ms):** DP1 = sync-free doorbell decode loop
  (structural, throughput-neutral at batch 1); DP2a = MoE M=1 GEMV + QSA topk parallel
  rank-count (plain 83.2; qsa_topk 2.360 → 0.206 ms, moe_routed 2.067 → 1.638 ms); DP2b =
  grouped MoE GEMV + QSA decode attention restructure (plain 116.7; qsa_attn 2.726 → 1.073 ms,
  moe_routed 1.638 → 1.140 ms); DP2c = grouped GDN in-projections default-ON (plain 118.5;
  gdn_proj 1.200 → 1.056 ms, bitwise). DP2c candidates that FAILED their perf gates and stay
  env-gated OFF: hc-fused mix chain (custom GEMV 1.86 vs cuBLAS chain 0.89 ms at 8192×2048 —
  needs fusion into NEIGHBORING ops, `GLM5_HC_FUSED=1`) and fast lm_head GEMV (0.911 vs
  0.905 ms — sinv mma already at the bandwidth floor, `GLM5_HEAD_FAST=1`). Current step
  dominators (8.40 ms): attn_gdn 1.92 | moe total ~2.14 (routed 1.14 + shared + router) |
  HC chains 1.78 | qsa_attn 1.03 | lm_head 0.90.
- **Next stages:** ranked levers, basalt reference files, failed-candidate evidence, gates
  recipe, and env-flag inventory live in [notes/qwen4/PERF_ROADMAP.md](../notes/qwen4/PERF_ROADMAP.md)
  (top lever: moe_routed persistent/batched-expert kernel — 1.14 ms, ~15x off its bandwidth
  floor).
- **Validation status:** 67 tests pass (`cargo test --release -p glm5-engine -p
  glm5-kernels`), incl. per-kernel-family CPU-reference parity suites + 7 MTP parity tests +
  3 DP2c kernel parity tests.
  Losslessness verified: server-path byte-identical outputs across plain/dfk3/mtp1/2/3 at
  temp 0 (`tools/spec_losslessness_server.sh` PASS), CLI generate cmp byte-identical,
  forced-reject path (`GLM5_SPEC_REJECT_ALL=1`) byte-identical. M4 transformers logit parity:
  max diff 0.0191/0.0162 ≤ 2e-2 (`tools/convert_m4.py`, `notes/qwen4/M4_TRANSFORMERS_PARITY.md`).
- **Known issues (documented, untouched):** qwen4 vision rejected (checkpoint ships no vision
  weights — serve with `--no-vision`); max_seq capped at 16384 tokens/slot (QSA indexer static
  shared-memory table, `QSA_MAX_BLOCKS 4096` × compress ratio 4); MTP K≥3 verify cost
  ~1.5 ms/extra position (chunked-verify is a future option); the two `qwen4_layer_trace`
  full-checkpoint tests are VRAM-mutex-serialized (concurrent 22 GiB loads OOM a 32 GiB card).

---

## Historical — GLM-5.3-Flash Native SM80 Engine (4× CMP 170HX)

- **Timestamp (UTC):** 2026-12-08T22:10:00Z
- **Workdir:** `/home/chleba/glm53f-sm80/`
- **Operator-Approved Scope:** Local W4A16 INT4 (`compressed-tensors`, symmetric group-128) target checkpoint `/home/chleba/models/GLM-5.3-Flash-W4A16-MTP` (45 text layers = `162.80 GiB` + 24-layer BF16 `glm5_next_vision` ViT = `1.05 GiB`, 100% HBM-resident across 4× unlocked 64 GiB CMP 170HX GPUs) + native `sm_80` **DFlash2** block-diffusion speculative drafter `/home/chleba/models/GLM-5.3-Flash-DFlash2` (`K=7`, `block_size=8`, 5 layers on GPU 3).
- **Overall Status:** **Stages 0–6 + Native SM80 Vision PASS (v7 Multimodal Production Engine + Portable Community Installer)** — native `sm_80` ELF cubin verified (`glm53f-sm80.1.sm_80.cubin`), embedded CUDA `RUNPATH` (zero `LD_LIBRARY_PATH` required), all 5 real-weight text CPU-oracle gates PASS, native `glm5_next_vision` PyTorch oracle parity verified (`PATCHES max_abs_err=0.0`, full 24-layer ViT `15.2 ms` on GPU 0, `cos=0.9908` vs FP32 matching HF BF16 `0.9943`), live 4-GPU single- & multi-image `/v1/chat/completions` verified (shapes, colors, OCR, cross-image reasoning) with **zero KV capacity loss** (`3,342,336` KV tokens at `util=0.95`, full **1M `1,048,576` context window** × 3 slots).

## Stage & Gate Summary

| Stage | Deliverable | Status | Key Measured Evidence |
|---|---|---|---|
| 0 Inventory + Metadata | `evidence/host-inventory.txt`, `evidence/hardware.json`, `evidence/manifest-inputs.json` | `PASS` | 4× CMP 170HX (`sm_80`, 65,536 MiB reported), i7-5930K, 62 GiB RAM, `nvcc` 13.2.86, `rustc` 1.100.1. Exact `config.json` verified: 45 layers (34 KDA + 11 DSA), `num_attention_heads=64`, `index_n_heads=32`, `linear_num_heads=64`, 288 experts, top-8 + 1 shared. |
| 1 Hardware Probe | `evidence/probe-report.json`, `tools/gpu_probe` (`sm_80` ELF) | `PASS` | All 4 cards: 74 SMs, `63.40 GiB` usable HBM, **0 errors** on `60.0 GiB` high-address integrity test, pairwise P2P `can_access=false` (`1.60 GB/s` via host; physical link counters `UNAVAILABLE`). |
| 2 CPU Oracle + Synthetic Fixture | `crates/engine/src/cpu_oracle.rs`, `crates/profiler/src/lib.rs` | `PASS` | Deterministic FP32 CPU reference oracle matching `modeling_glm5_next.py`; `cargo test --release` passes Stage 5 synthetic profiler fixture. |
| 3 Native `sm_80` Kernels + Gates | `cuda/glm5_kernels.cu`, `evidence/kernel-gates.json` | `PASS` | Verified `glm53f-sm80.1.sm_80.cubin` via `cuobjdump --list-elf`. All 5 real-weight gates PASS: `mHC` (`0.0`, cos `1.000000`; `mhc_pre_norm` `S=2048` `14.9×` faster, `cos=0.999996`), `dense MLP` (`4.88e-4`, cos `0.9999999`), `KDA` (`3.05e-5`, cos `0.999999`; 256-thread decode `2.71×` faster), `DSA FlashMLA-TC BK=32 + 128-pool ldmatrix Indexer` (`7.81e-3`, cos `0.999993`; 128K prefill `25.75 ms/layer`, `cos=0.999992`; 1M-position PASS at `2.06 ms/layer`), `Marlin W4A16 MoE` (`2.44e-4`, cos `0.999998`, **`1,502 GB/s`** decode; `Marlin64` `cos=1.000000`, `0.000e0`). |
| 4–5 Rust 4-GPU Pipelined Engine | `target/release/glm53f-sm80`, `crates/engine/src/pipeline.rs` | `PASS` | `13/11/11/10` partition (`40.6 / 41.6 / 41.6 / 39.0 GiB` weights), auto-VRAM KV (`3,342,336` tokens = `836K`×4 or `1M`×3 at `util=0.95`), dedicated async PCIe transfer streams, side-stream shared-expert overlap, fused GPU-3 verify+ingest+draft, 5-depth calibrated v6 adaptive-K CUDA Graphs (`S=4..8`), per-pair `ForwardBatch` CUDA Graphs, OpenAI `/v1/models`, `/v1/chat/completions`, `/v1/completions` SSE. |
| 6 Head-to-Head Benchmark (`v7` vs `vLLM PP4`) | `evidence/compare-glm53f-sm80-v7.json`, `evidence/engine-comparison.md` | `PASS` | Cold startup **412.6 s** (`2.09×` faster than vLLM's 864 s); KV pool **3.34M tok** (`1.74×` vLLM, full 1M ctx); `ctx_64k` prefill **6,270 tok/s** (**beats vLLM's 6,219**); `ctx_128k` prefill **6,687 tok/s** (`19.4 s`, ties vLLM's `6,742`) / **118.03 tok/s decode** (`needle=True`); `short_code_400` **88.99 tok/s** (`0.96×` vLLM); `2u` concurrency **186.48 tok/s** (**`+21.8%` faster than vLLM's 153.12**) with **132.5 ms TTFT** (`2.88×` faster); `4u` concurrency **266.77 tok/s** (**`+3.0%` faster than vLLM's 258.95**) with **164.2 ms TTFT** (`2.97×` faster). |

## Launching With Full 1M Context Window

```bash
# Full 1M (1,048,576) context x 3 concurrent slots (3,145,728 total KV tokens — no LD_LIBRARY_PATH needed!):
./target/release/glm53f-sm80 serve \
  --model-dir /path/to/GLM-5.3-Flash-W4A16-MTP \
  --host 0.0.0.0 --port 8000 \
  --gpu-memory-utilization 0.95 \
  --max-seq-len 1048576 \
  --max-num-seqs 3 \
  --max-chunk-tokens 2048

# Maximum 4-slot throughput (835,584 ctx x 4 slots = 3,342,336 total KV tokens):
./target/release/glm53f-sm80 serve \
  --model-dir /path/to/GLM-5.3-Flash-W4A16-MTP \
  --host 0.0.0.0 --port 8000 \
  --gpu-memory-utilization 0.95 \
  --max-seq-len 0 \
  --max-num-seqs 4 \
  --max-chunk-tokens 2048
```

## Evidence & Artifacts

- [engine-comparison.md](file:///home/chleba/glm53f-sm80/evidence/engine-comparison.md)
- [compare-glm53f-sm80-v7.json](file:///home/chleba/glm53f-sm80/evidence/compare-glm53f-sm80-v7.json)
- [compare-glm53f-sm80-v6.json](file:///home/chleba/glm53f-sm80/evidence/compare-glm53f-sm80-v6.json)
- [compare-glm53f-sm80-v5.json](file:///home/chleba/glm53f-sm80/evidence/compare-glm53f-sm80-v5.json)
- [compare-vllm-pp4.json](file:///home/chleba/glm53f-sm80/evidence/compare-vllm-pp4.json)
- [kernel-gates.json](file:///home/chleba/glm53f-sm80/evidence/kernel-gates.json)
- [probe-report.json](file:///home/chleba/glm53f-sm80/evidence/probe-report.json)
- [bench-report.json](file:///home/chleba/glm53f-sm80/evidence/bench-report.json)
