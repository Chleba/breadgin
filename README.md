# `glm53f-sm80` — Native Rust + CUDA Inference Engine (GLM-5.3-Flash · Qwen4-35B-A3B · NemoChonk-Nano-95B)

A zero-Python, native **Rust + CUDA** multimodal inference engine built from scratch for three model families:

- **GLM-5.3-Flash** (W4A16 INT4 MoE + Hybrid KDA/DSA + mHC + Native Vision ViT + DFlash2 block-diffusion speculative decoding) on multi-GPU Ampere rigs — `sm_80`, tested on **4× NVIDIA CMP 170HX 64 GiB** (PCIe Gen2 ×4, P2P disabled).
- **Qwen4-35B-A3B** (W4A16 INT4 MoE + GDN/QSA hybrid attention + PLE n-gram embeddings + native MTP/DFlash2 speculative drafters) on single Blackwell consumer GPUs — `sm_120`, tested on **1× RTX 5090** (see the [Qwen4-35B-A3B section](#qwen4-35b-a3b-sm_120--rtx-5090) below; design docs in [notes/qwen4/](notes/qwen4/README.md)).
- **Mistral 5 Nano / `NemoChonk-Nano-95B-A7B-Preview`** (95.2B total / 6.7B active, native **MXFP4 E2M1 + UE8M0** 512-expert MoE + Hybrid 3-Householder GDP/DSA + WideResidual + 30-layer **Pixtral Vision ViT** + native **MTP-3** speculative decoding) on multi-GPU Ampere rigs — `sm_80`, tested on **4× NVIDIA CMP 170HX 64 GiB**.

Auto-detects the model architecture from `--model-dir` with zero configuration.

<p align="center">
  <a href="docs/dashboard.gif"><img src="docs/dashboard.gif" alt="glm53f-sm80 Live Neural Engine Dashboard — live recording" width="640"></a>
  <br>
  <em>Live Neural Engine Dashboard (<code>/dashboard</code>) — 4-GPU pipeline, MoE routed-expert matrix &amp; real-time telemetry (14 s live recording)</em>
</p>

## Highlights

- **Zero Python runtime:** Single compiled Rust + native `sm_80` SASS binary (`glm53f-sm80`) serving an OpenAI-compatible multimodal + tool-calling HTTP/SSE API (`/v1/models`, `/v1/chat/completions` with text, `image_url`, `tools`/`tool_choice`/`tool_calls`/`role: "tool"`, `/v1/completions`) plus a real-time animated web dashboard at `/dashboard` (`/api/telemetry`).
- **4-Tier Test-Time Intelligence Engine (Coding-Agent & Verifier Ready, Selectable via OpenAI `model` Name):**
  - **`glm-5.3-flash`:** Fast single-pass DFlash2 `K=7` (`90–118 tok/s`) with **Adaptive Thinking-Budget Controller** (scales up to 12K–20K thinking tokens on `high`/`max` while reserving code output room + always-on spiral-loop detector).
  - **`glm-5.3-flash-think`:** **2-Pass Self-Verify & Refine** — solves at high reasoning effort, then reuses the `Live` KV cache (~100 ms) to critically audit edge cases & refine the solution.
  - **`glm-5.3-flash-pro`** (aliases: `-deep`, `-ultra`, `-neon`): **2-Path Parallel Differential Synthesis + Live-KV Cross-Examining Judge** — prefills once, broadcasts exact DSA KV + KDA state to a sibling slot in `< 0.5 ms` GPU-local D2D (`CloneSlot`), runs two diverse reasoning trajectories in parallel across all 4 GPUs (with semantic `\boxed{}`/code/tool consensus fast-path skip + zero-contamination agent anti-loop selection), and cross-examines divergent solutions on the `Live` KV cache.
  - **`glm-5.3-flash-verify`** (and structured **`POST /v1/code/verify`**): **Kernel-Hardened Execution-in-the-Loop Verifier & Self-Debug Engine** — runs 2 parallel candidates, extracts Python/Rust code, executes them inside an unprivileged **Linux Landlock LSM (ABI v1–v4) + Seccomp-BPF + `setrlimit` + `killpg`** sandbox (blocks host filesystem reads/writes outside temp workdir and blocks all network sockets/syscalls; configurable via `--sandbox auto|strict|off`), and feeds exact compiler errors / failing test diffs / TLEs into Live-KV prefix-cached self-debug repair rounds (up to `max_rounds`).
  - **Reusable Engine-Agnostic Crate (`crates/infer-kit`):** All test-time compute (`-think`, `-pro`, `-verify`), adaptive think budgeting, semantic consensus, kernel-hardened sandboxing, and lock-free real-time orchestration telemetry are cleanly factored into a zero-CUDA, model/hardware-agnostic crate (`infer_kit::InferenceBackend`) ready to drop into any future custom inference engine.
  - See [docs/INTELLIGENCE_ROADMAP.md](docs/INTELLIGENCE_ROADMAP.md) for the QLoRA + RLVR (GRPO), Mixed W8A16 precision, and Continual DFlash2 fine-tuning roadmap.
  - **Verified Intelligence Uplift (Official Benchmarks, full JSONs in [evidence/](evidence/)):**
    - **Official AIME 2025 (30 Olympiad math problems):** `glm-5.3-flash@high` **`24/30` (80.00%)** → **`glm-5.3-flash-pro@high` `28/30` (93.33%)** (**`+13.33%`**, +4 solved, 0 regressions; [tools/bench_aime25.py](tools/bench_aime25.py)).
    - **Official EvalPlus MBPP & MBPP+ v0.2.0 (378 tasks × ~35× tests):** `glm-5.3-flash@low` **`95.24%` MBPP / `81.48%` MBPP+** → `+ glm-5.3-flash-verify@high` (public prompt assert only) **`97.88%` MBPP / `85.98%` MBPP+** (**`+4.50%` / +17 tasks**; [tools/bench_mbpp_plus.py](tools/bench_mbpp_plus.py)).
    - **12-problem executable systems-coding suite** ([tools/bench_coding_iq.py](tools/bench_coding_iq.py)): unguarded `reasoning_effort=max` **`0/12` (0%)** → `glm-5.3-flash@low` **`6/12` (50.0%)** → **`glm-5.3-flash-pro` `8/12` (66.7%)**.
  - Full sampler & OpenAI parameter support: fast logit-space `min_p` (default `0.05` when `temp > 0`), `top_k`, `top_p`, `repetition_penalty`, deterministic `seed`, `stop` sequences, `n > 1` parallel choices, `S=1` sampling CUDA Graphs, and `reasoning_effort` (`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`).
- **Native OpenAI Tool Calling & Exact Multi-Turn Prefix Caching:**
  - Full GLM-5.3 `chat_template.jinja` parity (`# Tools`, `tool_choice`, `<tool_call>`/`<arg_key>`/`<arg_value>` XML schema-aware parser, consecutive `role: "tool"` grouping & `tool_call_id` reordering, zero-leak incremental SSE `delta.tool_calls` streaming with `finish_reason: "tool_calls"`).
  - Exact hybrid **DSA KV + KDA recurrent + DFlash2 ring-buffer** prefix caching across 3 levels per slot (`Live`, `Ckpt[0]` prompt-end snapshot so even thinking-stripped agent turns get ~99% hits, and `Ckpt[1]` system+tools preamble snapshot for instant hits on brand-new chats; reports `usage.prompt_tokens_details.cached_tokens`).
  - Verified on a 26K-token coding-agent loop: **`6,870 ms → 309 ms` TTFT (`22.2×` speedup)** on thinking-stripped tool follow-ups (`ckpt[0]` hit) and **`142.6 ms` TTFT (`48.2×` speedup)** on full-history follow-ups (`Live` hit).
- **Native SM80 Vision (`glm5_next_vision`, 24-layer BF16 ViT on GPU 0):**
  - Pure-Rust `Glm5NextImageProcessor` (bit-exact `smart_resize` + bicubic + CLIP normalize + block-major patchify; supports PNG/JPEG/WebP/GIF/BMP via `data:image/...;base64,...`, file paths, or `http(s)://` URLs; single- and multi-image prompts).
  - Register-pipelined Tensor Core FlashAttention-2 (`D=64`, bidirectional) + fused QKV/per-head RMSNorm/axial 2D RoPE + permuted Conv2d downsample + GELU/SwiGLU patch merger (`~15 ms` for `448×336` on GPU 0; `1.05 GiB` VRAM; optional `--no-vision`).
- **Full-VRAM Auto KV Sizing — up to Full 1M (`1,048,576`) Context Window:**
  - Auto-sizes KV cache to fill `--gpu-memory-utilization` (`3.21M` KV tokens at `util=0.95` with Vision + DFlash2 + prefix-cache snapshots on 4× 64 GiB = `802,816` ctx × 4 slots, or **full 1M context × 3 concurrent slots**).
- **Custom Native `sm_80` Tensor Core Kernels (`cuda/glm5_kernels.cu`):**
  - **Paired-Warp `PERM_X` + Direct-Atomic Marlin W4A16 MoE Decode:** **`1,502 GB/s`** cold HBM on real weights (**98.6%** of the 1,524 GB/s physical HBM2e ceiling), plus zero-spill `Marlin64` / `Marlin32` prefill.
  - **Hybrid KDA Linear Attention:** 256-thread register-resident ping-pong-smem decode recurrence + Chunkwise Tensor Core (`C=32`) exact WY prefill.
  - **DeepSeek Sparse Attention (DSA):** 128-pool `cp.async + ldmatrix` Tensor Core indexer + 4-pass parallel radix top-512 selector (supports >1M context), Tensor Core `mla_absorb_q` / `mla_unabsorb_v` (`1,500 GB/s`), and strided Split-K `FlashMLA-TC BK=32`.
  - **Fused mHC + RMSNorm:** Tensor Core `mhc_fused_proj_sumsq_mma` + single-launch fused `Sinkhorn + collapse + RMSNorm` for decode, and cuBLAS Tensor Core `glm5_mhc_pre_norm` for prefill.
  - **Native DFlash2 Drafter (`K=7`, `block_size=8`):** CUDA-Graphed `FlashGQA-TC`, fused `conv + add + rmsnorm`, fused context KV RoPE ring-store, single-pass register Top-K + 1-warp selector walk, fused directly with GPU-3 greedy verification.
- **Zero-Sync Event-Chained 4-GPU Pipeline:** Optimal `13/11/11/10` layer split, cross-device `CudaEvent` chaining (zero mid-pipeline host syncs), dedicated async PCIe transfer streams with background `aux_tap` overlap, per-stage side-stream shared-expert overlap, unbiased geometric-MLE adaptive-K CUDA Graphs (`S=4..8`), and 2-user `ForwardBatch` CUDA Graphs under load.

## Benchmarks (4× CMP 170HX 64 GiB vs `vLLM PP4 + DFlash2`)

Measured with the identical OpenAI SSE suite ([tools/compare_engines.py](tools/compare_engines.py), greedy `temperature=0.0`, full raw JSONs in [evidence/](evidence/)):

| Metric | `vLLM PP4` | **`glm53f-sm80` v7** | Result |
|---|---:|---:|---|
| **Cold Startup** | 864 s | **412.6 s** | **`2.09×` faster (WIN)** |
| **Auto KV Pool (`util=0.95`)** | 1.92M tok (`262K` ctx) | **3.34M tok (`836K`×4 / `1M`×3)** | **`1.74×` larger / Full 1M ctx (WIN)** |
| **`ctx_64k` Prefill (`needle=True`)** | 6,219 tok/s | **6,270 tok/s** | **`+0.8%` faster (WIN)** |
| **`ctx_128k` Prefill (`needle=True`)** | 6,742 tok/s (19.3 s) | **6,687 tok/s (19.4 s)** | **Tie (`0.992×`)** |
| **`2u` Concurrency Aggregate / TTFT** | 153.12 tok/s / 381 ms | **186.48 tok/s / 132.5 ms** | **`+21.8%` agg / `2.88×` TTFT (WIN)** |
| **`4u` Concurrency Aggregate / TTFT** | 258.95 tok/s / 487 ms | **266.77 tok/s / 164.2 ms** | **`+3.0%` agg / `2.97×` TTFT (WIN)** |
| **Short Decode (prose / code / JSON)** | 97.6 / 93.0 / 117.0 tok/s | **81.5 / 89.0 / 104.7 tok/s** | `0.84–0.96×` |
| **Long Decode (16K / 64K / 128K)** | 135.4 / 120.5 / 138.8 tok/s | **112.3 / 104.1 / 118.0 tok/s** | `0.83–0.86×` (`needle=True`) |

## Qwen4-35B-A3B (`sm_120` / RTX 5090)

The same engine also targets **Qwen4-35B-A3B** on Blackwell consumer GPUs (tested on **1× RTX 5090, `sm_120`**): 40 layers (30 GDN linear-attention + 10 QSA at interval 4), hidden 2048, vocab 248320, MoE with 256 experts (top-8 + 1 shared), a PLE n-gram embedding block at layer 1 (19.07 GiB in pinned host RAM, zero-copy UVA), and native **MTP / DFlash2 speculative decoding**. Single-GPU load in ~18 s (22.12 GiB VRAM). Model provenance: checkpoint [asf0/Qwen4-35B-A3B-GPTQ-Int4](https://huggingface.co/asf0/Qwen4-35B-A3B-GPTQ-Int4) (43 GB W4A16 GPTQ; includes the native MTP draft head + BF16 vision tower; local `./models/Qwen4-35B-A3B-GPTQ-Int4`), base model [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), optional DFlash2 drafter [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (local `./models/Qwen4-35B-A3B-Dflash2`). Deep-dive design docs: [notes/qwen4/README.md](notes/qwen4/README.md).

### Build (`sm_120`)

```bash
CUDA_ARCH=sm_120 CUDA_HOME=/opt/cuda ./install.sh
# or manually: CUDA_ARCH=sm_120 CUDA_HOME=/opt/cuda make -C cuda all && cargo build --release --bin glm53f-sm80
```

Multi-arch builds produce arch-tagged static libs (`libglm5_sm80.a` / `libglm5_sm120.a`); the `verify_elf` make target enforces real SASS (no PTX-only fallback).

### Serve & Generate

```bash
# Recommended: native MTP speculative decoding (K=2) — 141.4 tok/s vs plain 118.5 (1.19x);
glm53f-sm80 serve \
  --model-dir ./models/Qwen4-35B-A3B-GPTQ-Int4 \
  --drafter mtp --mtp-k 2 \
  --no-vision --port 8000

# Alternative: DFlash2 drafter (K=3 via GLM5_DFLASH2_K=3), needs ./models/Qwen4-35B-A3B-Dflash2:
glm53f-sm80 serve --model-dir ./models/Qwen4-35B-A3B-GPTQ-Int4 --drafter dflash2 --no-vision

# CLI generation with the MTP drafter:
glm53f-sm80 generate --model-dir ./models/Qwen4-35B-A3B-GPTQ-Int4 \
  --drafter mtp --mtp-k 2 --chat --prompt "Explain GDN linear attention." --max-tokens 512
```

> The Qwen4 checkpoint ships its BF16 vision tower (`model.visual.*`, 333 tensors), but the engine's qwen4 vision path is **not implemented** (the loader is GLM-specific) — serve with `--no-vision`. Adding the tower is a scoped follow-up (see `notes/qwen4/`).

### Drafter throughput (RTX 5090, 700-token server completions, temp 0)

| mode | tok/s | vs plain |
|---|---:|---:|
| plain (`--drafter none`) | 118.5 | 1.00x |
| DFlash2 K=3 (`--drafter dflash2`, `GLM5_DFLASH2_K=3`) | 141.6 | 1.19x |
| MTP K=1 | 133.2 | 1.12x |
| **MTP K=2 (`--drafter mtp --mtp-k 2`) — recommended** | **141.4** | **1.19x** |
| MTP K=3 | 130.5 | 1.10x |

> Decode-perf campaign (DP1 → DP2a → DP2b → DP2c): plain decode went **67.5 → 118.5 tok/s
> (1.76x)** (step time 14.3 → 8.40 ms) via a sync-free doorbell decode loop (DP1, structural),
> grouped MoE GEMV + QSA indexer-topk/attention kernel restructures (DP2a/b), and grouped GDN
> in-projections (DP2c, bitwise) — per-step segment wins: qsa_topk 2.360 → 0.206 ms,
> qsa_attn 2.726 → 1.073 ms, moe_routed 2.067 → 1.140 ms, gdn_proj 1.200 → 1.056 ms.
> The ratios above are drafted-vs-plain on the *current* binary, so they look smaller than the
> historical 1.66x (which was vs the old 67.5 plain baseline). Next-stage levers (moe_routed
> persistent/batched-expert kernel, HC-chain fusion into neighboring ops, GDN recurrence):
> [notes/qwen4/PERF_ROADMAP.md](notes/qwen4/PERF_ROADMAP.md).

Full table, acceptance stats, and the QSA drafter-phase profile: [evidence/mtp/sweep/SUMMARY.md](evidence/mtp/sweep/SUMMARY.md).

**Losslessness:** speculative decoding is lossless — `choices[0].text` is byte-identical to plain decoding at temp 0 across all drafter modes (server and CLI verified; the forced-reject debug path `GLM5_SPEC_REJECT_ALL=1` is byte-identical too). Verify yourself with [tools/spec_losslessness_server.sh](tools/spec_losslessness_server.sh) (modes: `k3`, `adaptive`, `mtp1/2/3`).
## Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) Native SM80 Support

Point `glm53f-sm80 serve` or `glm53f-sm80 generate` at a [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) checkpoint (`params.json` + `consolidated.safetensors.index.json`) — the engine auto-switches to the isolated native NemoChonk runtime without affecting GLM-5.3-Flash:

- **Native MXFP4 Tensor Core & Register-LUT Kernels (`cuda/nemochonk_kernels.cu`):**
  - 1-register bit-table FP4 E2M1 decode (`0xC8643210u`) + IEEE UE8M0 scaling, zero-copy mmap H2D loader (`53.94 GiB` across 4 GPUs in `14.1 s` warm).
  - Single-launch GPU-bucketed BF16 WMMA `16×16×16` Tensor Core MXFP4 MoE (`S >= 8`, `48.1×` speedup, `cos=1.000000`), decode-once grouped unique-expert MXFP4 (`2 <= S <= 7`), 128-bit `uint4` vectorized `S=1`, barrier-free warp-independent 3-Householder GDP scan, shared-K multi-query DSA indexer (`4×–8×` less HBM traffic), Split-K Sparse MQA (`S <= 16`), vertically fused GDP/DSA input GEMMs, and side-stream shared-expert overlap.
- **Per-Slot CUDA Graphs + Fused GPU-3 Adaptive MTP + `__dp4a` INT8 Draft LM-Head:**
  - `S=1` decode & adaptive `K ∈ {3, 4}` verify CUDA Graphs with device-scalar `d_past_len` (0..1M ctx without re-capture) and `d_prev_accept` zero-roundtrip GDP rollback/commit; built-in `mtp_layers.0.*` drafter (`100%` graphed Step `0..K-1`) using a hardware **`__dp4a` INT8 `lm_head` + fused argmax** (`~0.55 ms`/draft) while target verification uses exact BF16 Tensor Core `lm_head` (**zero quality loss**).
  - Opportunistic **`B=2` continuous micro-batching CUDA Graphs** pair concurrent users into `S=8` WMMA passes (sharing all 40 blocks' BF16 weights + LM head across 2 users) with **zero B=1 overhead**, balanced across `[20, 18, 18, 16]` (`7.3–8.2 ms` per GPU).
- **Native 30-Layer Pixtral Vision ViT (`nemochonk/vision.rs`):**
  - Pure-Rust `mistral-common` preprocessor + 30L BF16 ViT on GPU 0 (`3.08 GiB`, `~61.6 ms` per 448×224 image), 2D RoPE, bidirectional MHA, `[D, 2, 2]` patch merger, OpenAI `image_url` & CLI `--image` support, per-slot isolated image embeddings for concurrent multimodal requests.
- **Concurrent 4-GPU Pipeline Overlap, Pipelined Prefill & Live Web `/dashboard`:**
  - Double-buffered pinned-host `XferLink` backpressure overlaps both independent requests and consecutive micro-chunks of long prompts across all 4 GPUs simultaneously; live `/dashboard` dynamically renders NemoChonk's `28 × 512` MoE expert heatmap, `MTP` tok/step, `Pixtral ViT` status, and 40-block `GDP`/`DSA` wave grid.
  - Full Tekken v15 chat format (`[MODEL_SETTINGS]`, `reasoning_effort`, `[THINK]`→`reasoning_content`, `[TOOL_CALLS]`/`[ARGS]`/`[TOOL_RESULTS]`).
- **Verified Benchmarks (4× CMP 170HX 64 GiB, full stack MXFP4+BF16 + Pixtral ViT + MTP + `__dp4a` INT8 draft):**

| Metric | Value | Notes |
|---|---|---|
| **B=1 Greedy Decode (MTP)** | **95.1 tok/s** | `60–73 tok/s` chat/code with reasoning; `48.9 tok/s` stochastic `temp=0.6` |
| **2 Concurrent Requests (`B=2`)** | **177.9 tok/s aggregate** | `93.8 + 89.0 tok/s` per stream (`1.87×` scaling via `B=2` CUDA Graphs) |
| **4 Concurrent Requests** | **288.6 tok/s aggregate** | `72.2–86.4 tok/s` per stream simultaneously (`3.03×` scaling) |
| **8 Concurrent Requests** | **301.4 tok/s aggregate** *(peak `341.4`)* | `37.7–44.0 tok/s` per stream across all 8 parallel users simultaneously |
| **3K-Token Pipelined Prefill / Short TTFT** | **3,382.9 tok/s** (`758 ms`) / **94.8 ms** | `47.6×` prefill speedup over naive baseline (`2.61×` over non-pipelined); `CHONK-4291` retrieved |
| **Auto KV Pool (`--max-num-seqs 8`)** | **8 × 1,048,576 (8.39M KV tok)** | Balanced `[20, 18, 18, 16]` VRAM: `43.1 / 40.0 / 40.0 / 50.2 GiB` (`15.3 GiB` headroom on GPU 3) |

See [docs/NEMOCHONK_ARCH_SPEC.md](docs/NEMOCHONK_ARCH_SPEC.md) and [docs/NEMOCHONK_PORT_PLAN.md](docs/NEMOCHONK_PORT_PLAN.md) for architecture details and full verification history.

## Requirements

- Linux x86_64 with NVIDIA GPU driver (`nvidia-smi`)
- **NVIDIA CUDA Toolkit 12.x or 13.x** (`nvcc`, `cuobjdump`, `libcudart`, `libcublas`)
- `make`, `g++`, `curl`
- Rust toolchain (auto-installed via `rustup` by `./install.sh` if not already present)
- 4× Ampere+ GPUs with ≥44 GiB VRAM each (for full HBM-resident GLM-5.3-Flash W4A16) — or 1× Blackwell (`sm_120`) GPU with ≥24 GiB VRAM for Qwen4-35B-A3B (22.12 GiB VRAM on an RTX 5090)
- Local model checkpoints (can be downloaded automatically by `./install.sh`):
  - **Target model (177.7 GiB, W4A16 INT4 + BF16 Vision):** [`canada-quant/GLM-5.3-Flash-W4A16-MTP`](https://huggingface.co/canada-quant/GLM-5.3-Flash-W4A16-MTP) (quantized from [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash))
  - **Speculative drafter (2.18 GiB, optional, strongly recommended):** [`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) (also compatible with [`canada-quant/GLM-5.3-Flash-DFlash2-G`](https://huggingface.co/canada-quant/GLM-5.3-Flash-DFlash2-G))
  - **Qwen4-35B-A3B (43 GB, W4A16 INT4, `mtp.*` draft tensors included):** [`asf0/Qwen4-35B-A3B-GPTQ-Int4`](https://huggingface.co/asf0/Qwen4-35B-A3B-GPTQ-Int4) → `./models/Qwen4-35B-A3B-GPTQ-Int4` — the native MTP drafter loads from this same checkpoint; the optional DFlash2 drafter [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) lives in `./models/Qwen4-35B-A3B-Dflash2`

## Quick Install & Model Download

```bash
git clone https://github.com/Chleba/glm5.3-flash-sm80 glm53f-sm80
cd glm53f-sm80
./install.sh
```

`install.sh` automatically:
1. Detects your GPU compute capability (`CUDA_ARCH`, default `sm_80`) and installed CUDA Toolkit (`CUDA_HOME` — works with CUDA 12.x & 13.x).
2. Installs Rust via `rustup` if missing.
3. Compiles native SASS CUDA kernels (`cuobjdump` verified) and builds `glm53f-sm80` with embedded CUDA `rpath` (no `LD_LIBRARY_PATH` required at runtime).
4. Installs the binary to `~/.local/bin/glm53f-sm80` (pass `--no-install` to keep it in `./target/release/glm53f-sm80` or `--prefix=/usr/local`).
5. Prompts interactively to download both HuggingFace model checkpoints (or pass `--download-models --models-dir=/path/to/models` to auto-download, or `--skip-models` to skip).

### Manual Model Download

```bash
# Install HuggingFace CLI if needed: pip install -U huggingface_hub
# GLM-5.3-Flash (W4A16 INT4 + DFlash2)
hf download canada-quant/GLM-5.3-Flash-W4A16-MTP --local-dir ./models/GLM-5.3-Flash-W4A16-MTP
hf download incoai/GLM-5.3-Flash-DFlash2          --local-dir ./models/GLM-5.3-Flash-DFlash2

# Mistral 5 Nano / NemoChonk-Nano-95B (MXFP4 + BF16 + Pixtral ViT + MTP-3 built in)
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./models/NemoChonk-Nano-95B-A7B-Preview
```

## Usage

### Start the OpenAI-Compatible Server

Pass your model checkpoint path via `--model-dir` (or `GLM5_MODEL_DIR`):

```bash
# Auto-size KV cache to 95% VRAM across 4 concurrent slots (e.g., 836K ctx x 4 slots):
glm53f-sm80 serve \
  --model-dir /path/to/GLM-5.3-Flash-W4A16-MTP \
  --dflash2-dir /path/to/GLM-5.3-Flash-DFlash2 \
  --gpu-memory-utilization 0.95 \
  --max-seq-len 0 \
  --max-num-seqs 4 \
  --port 8000

# Full 1M (1,048,576) context window x 3 concurrent slots (3.15M KV tokens):
glm53f-sm80 serve \
  --model-dir /path/to/GLM-5.3-Flash-W4A16-MTP \
  --dflash2-dir /path/to/GLM-5.3-Flash-DFlash2 \
  --gpu-memory-utilization 0.95 \
  --max-seq-len 1048576 \
  --max-num-seqs 3 \
  --port 8000

# Run without DFlash2 speculative decoding or without vision encoder:
glm53f-sm80 serve --model-dir /path/to/GLM-5.3-Flash-W4A16-MTP --no-dflash2 --no-vision

# Mistral 5 Nano (NemoChonk-Nano-95B): 8 parallel 1M-context slots (8.39M live KV tokens, ViT + MTP-3):
glm53f-sm80 serve \
  --model-dir /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --served-model-name nemochonk-nano-95b \
  --gpu-memory-utilization 0.95 \
  --max-seq-len 0 \
  --max-num-seqs 8 \
  --port 8000
```

> **Tip (Coding Agents, Dashboard & Multimodal):**
> - **Coding Agents (Cline, Roo Code, OpenCode, Continue.dev, Aider):** Point any OpenAI-compatible client at `http://<host>:8000/v1`, any dummy API key, and choose your intelligence tier by model name:
>   - `glm-5.3-flash` — fastest everyday edits (`90–118 tok/s`, full `K=7` DFlash2)
>   - `glm-5.3-flash-think` — 2-pass Self-Verify & Refine for bug-sensitive code
>   - `glm-5.3-flash-pro` — hardest debugging, architecture & tricky algorithms (parallel synthesis + cross-examining judge + deep thinking budgets)
>   - `glm-5.3-flash-verify` — execution-in-the-loop verified Python/Rust solver (auto-runs sample tests & compiles, repairs failures via Live-KV self-debug; also available as `POST /v1/code/verify`)
> - **Live Animated Dashboard:** Open `http://<host>:8000/dashboard` to watch real-time decode/prefill `tok/s`, 4-GPU 45-layer activation waves, live `42×288` MoE expert heatmap, prefix-cache hits, and Deep-Synthesis metrics.
> - **Vision:** `model.visual.*` is loaded automatically on GPU 0 when present in the checkpoint. Send images via standard OpenAI `image_url` blocks (`data:image/png;base64,...`, local paths, or `http(s)://` URLs) to `/v1/chat/completions` (up to 64 MiB request payload).
> - **`GET /v1/models` canonical `capabilities` metadata:** Both `main.rs` (GLM-5.3-Flash / Qwen4) and `nemochonk_server.rs` (NemoChonk-Nano-95B) advertise a canonical `capabilities` object (`context_window`, `max_output_tokens`, `reasoning`, `reasoning_efforts`, `thinking_format: "openai"`, `vision`, `tools`, and `recommended_sampling` on NemoChonk) alongside top-level OpenAI-compatible fields (`max_model_len`, `reasoning`, `reasoning_efforts`, `vision_enabled`, `tool_calling_enabled`). Family efforts are `["none","low","medium","high","max"]` for GLM-5.3, `["none","low","high","xhigh"]` for Qwen4, and `["none","low","high","max"]` for NemoChonk, so gateways (`chd-gateway`) and harnesses (`pi`) discover thinking levels, context, vision, and sampling dynamically regardless of `--served-model-name`.
> - **DFlash2 auto-discovery:** If `GLM-5.3-Flash-DFlash2` sits next to your target model directory (same parent folder), `glm53f-sm80` automatically discovers it even if `--dflash2-dir` is omitted.

Or use the wrapper script:
```bash
MODEL_DIR=/path/to/GLM-5.3-Flash-W4A16-MTP MAX_SEQ_LEN=1048576 MAX_NUM_SEQS=3 ./serve.sh
```

### Verify Real-Weight Kernel Accuracy Gates (Single GPU)

```bash
glm53f-sm80 verify-gates --model-dir /path/to/GLM-5.3-Flash-W4A16-MTP --device 0
```

### CLI Single-Prompt Generation (Text or Multimodal)

```bash
# Text
glm53f-sm80 generate \
  --model-dir /path/to/GLM-5.3-Flash-W4A16-MTP \
  --chat --prompt "Explain how SM80 tensor cores work." --max-tokens 256

# Multimodal (one or more --image flags)
glm53f-sm80 generate \
  --model-dir /path/to/GLM-5.3-Flash-W4A16-MTP \
  --image /path/to/photo.png \
  --prompt "Describe this image in detail." --max-tokens 256
```

## Project Layout

```text
glm53f-sm80/
├── install.sh              # One-command dependency check, CUDA/Rust build & installer
├── serve.sh                # Convenient server launcher script
├── Cargo.toml              # Rust workspace
├── cuda/
│   ├── Makefile            # Auto-detecting nvcc + cuobjdump native cubin build
│   ├── glm5_kernels.cu     # Native sm_80 CUDA kernels (Marlin MoE, KDA, DSA, FlashMLA, mHC, DFlash2)
│   ├── nemochonk_kernels.cu # Native sm_80 NemoChonk kernels (WMMA MXFP4 MoE, GDP, DSA-MQA, Pixtral ViT)
│   └── glm5_kernels.h      # C FFI header
├── crates/
│   ├── infer-kit/          # Reusable model/HW-agnostic test-time compute, Landlock+Seccomp sandbox & live orchestrator
│   ├── kernels/            # Rust FFI bindings + auto-CUDA build.rs
│   ├── engine/             # Model loaders, 4-GPU pipelines, CUDA Graphs, DFlash2/MTP-3, Vision, CPU oracles (`nemochonk/` isolated)
│   ├── profiler/           # Zero-overhead op profiler & HTML dashboard exporter
│   └── server/             # CLI + Axum OpenAI SSE servers (`main.rs`, `nemochonk_server.rs`) + live `/dashboard`
├── docs/                   # Architecture specs (`NEMOCHONK_ARCH_SPEC.md`, `NEMOCHONK_PORT_PLAN.md`, `INTELLIGENCE_ROADMAP.md`)
├── tools/
│   ├── compare_engines.py  # Matched SSE prefill/decode/128K/concurrency benchmark suite
│   ├── k_sweep.sh          # qwen4 5-mode drafter perf sweep (plain/dfk3/mtp1/2/3)
│   ├── spec_losslessness_server.sh # Spec-decode byte-identity gate (k3/adaptive/mtp1/2/3)
│   ├── mtp_shapes.py       # MTP drafter tensor-shape reference
│   ├── convert_m4.py       # M4 transformers logit-parity converter
│   ├── tekken_to_tokenizer.py # Mistral Tekken v15 → HF tokenizer.json converter
│   ├── gpu_probe.cu        # Hardware HBM & P2P probe
│   └── profile_ops.cu      # Microbenchmark helper
├── notes/qwen4/            # Qwen4 design docs (GDN/QSA/PLE/MTP math, parity recipes, golden artifacts)
└── evidence/               # Verified benchmark JSONs, kernel gate reports & comparison tables (incl. evidence/mtp/)
```
