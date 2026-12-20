# BreadGin

**Inference engine for Ampere architecture.** A zero-Python, native **Rust + CUDA** multimodal
inference engine for three model families — one binary, auto-detected from `--model-dir`:

| Family | Architecture | Tested hardware |
|---|---|---|
| **GLM-5.3-Flash** | W4A16 INT4 MoE · hybrid KDA/DSA · mHC · native vision ViT · DFlash2 block-diffusion speculative decoding | 4× NVIDIA CMP 170HX 64 GiB (`sm_80`, PCIe Gen2 ×4) |
| **Qwen4-35B-A3B** | W4A16 INT4 MoE · GDN/QSA hybrid attention · PLE n-gram embeddings · native MTP/DFlash2 drafters | 1× RTX 5090 (`sm_120`) |
| **NemoChonk-Nano-95B** | 95.2B/6.7B-active MXFP4 E2M1 512-expert MoE · GDP/DSA · Pixtral vision ViT · MTP-3 | 4× NVIDIA CMP 170HX 64 GiB (`sm_80`) |

<p align="center">
  <img src="assets/breadgin_banner.png" alt="BreadGin — Inference engine for Ampere architecture" width="960">
</p>

## Highlights

- **Zero Python runtime** — a single compiled `breadgin` binary with native SASS kernels
  (`sm_80` / `sm_120`, no PTX fallback) serving an OpenAI-compatible HTTP/SSE API
  (`/v1/models`, `/v1/chat/completions` with text, `image_url`, and tool calling,
  `/v1/completions`) plus a live web dashboard at `/dashboard`.
- **4-tier test-time intelligence** (GLM, selectable via the OpenAI `model` name):
  `glm-5.3-flash` (fast single-pass DFlash2 `K=7`, 90–118 tok/s) ·
  `-think` (2-pass self-verify & refine) ·
  `-pro` (2-path parallel differential synthesis + Live-KV cross-examining judge) ·
  `-verify` (kernel-hardened Landlock/Seccomp execution-in-the-loop self-debug,
  also `POST /v1/code/verify`). Roadmap: [docs/INTELLIGENCE_ROADMAP.md](docs/INTELLIGENCE_ROADMAP.md).
- **Verified intelligence uplift** (raw JSONs in [evidence/](evidence/)):
  AIME 2025 `24/30 → 28/30` with `-pro` (+13.33%);
  MBPP `95.24% → 97.88%` and MBPP+ `81.48% → 85.98%` with `-verify` (+17 tasks).
- **Native OpenAI tool calling** with exact multi-turn prefix caching
  (DSA KV + KDA recurrent + DFlash2 ring-buffer, 3 levels per slot):
  on a 26K-token coding-agent loop, TTFT `6,870 ms → 309 ms` (22.2×) on tool follow-ups.
- **Native `sm_80` vision** — 24-layer BF16 ViT on GPU 0, ~15 ms per 448×336 image,
  1.05 GiB VRAM, multi-image prompts (`--no-vision` to disable).
- **Full-VRAM auto KV sizing** — up to a full 1,048,576-token context window
  (3.34M KV tokens at `util=0.95` on 4× 64 GiB).
- **Custom tensor-core kernels** — Marlin W4A16 MoE decode at 1,502 GB/s (98.6% of the
  HBM2e ceiling), chunkwise KDA prefill, DSA sparse attention (>1M ctx), fused mHC+RMSNorm,
  CUDA-Graphed DFlash2 drafter, and a zero-sync event-chained 4-GPU pipeline.
- **Lossless speculative decoding** — byte-identical outputs vs plain decoding at temp 0
  across all drafter modes (server + CLI verified).

## Benchmarks (4× CMP 170HX vs `vLLM PP4 + DFlash2`)

Identical OpenAI SSE suite ([tools/compare_engines.py](tools/compare_engines.py), greedy,
raw JSONs in [evidence/](evidence/)):

| Metric | `vLLM PP4` | **BreadGin** | Result |
|---|---:|---:|---|
| Cold startup | 864 s | **412.6 s** | **2.09× faster** |
| Auto KV pool (`util=0.95`) | 1.92M tok | **3.34M tok (1M ctx × 3 slots)** | **1.74× larger** |
| 64K prefill (needle) | 6,219 tok/s | **6,270 tok/s** | +0.8% |
| 2-user aggregate / TTFT | 153.1 tok/s / 381 ms | **186.5 tok/s / 132.5 ms** | +21.8% / 2.88× TTFT |
| 4-user aggregate / TTFT | 259.0 tok/s / 487 ms | **266.8 tok/s / 164.2 ms** | +3.0% / 2.97× TTFT |

## Qwen4-35B-A3B (`sm_120` / RTX 5090)

40 layers (30 GDN + 10 QSA), 256-expert top-8 MoE, PLE n-gram embedding (19.07 GiB pinned
host RAM, zero-copy UVA), native MTP/DFlash2 drafters. Single-GPU load ~18 s (22.12 GiB VRAM).
Design docs: [notes/qwen4/README.md](notes/qwen4/README.md).

```bash
# Build
CUDA_ARCH=sm_120 CUDA_HOME=/opt/cuda ./install.sh

# Serve — recommended: native MTP drafter (K=2), 141.4 tok/s vs 118.5 plain (1.19×)
breadgin serve \
  --model-dir ./models/Qwen4-35B-A3B-GPTQ-Int4 \
  --drafter mtp --mtp-k 2 \
  --no-vision --port 8000

# Alternative: DFlash2 drafter (K=3 via BREADGIN_DFLASH2_K=3)
breadgin serve --model-dir ./models/Qwen4-35B-A3B-GPTQ-Int4 --drafter dflash2 --no-vision
```

| Drafter mode | tok/s | vs plain |
|---|---:|---:|
| plain (`--drafter none`) | 118.5 | 1.00× |
| DFlash2 K=3 | 141.6 | 1.19× |
| MTP K=1 | 133.2 | 1.12× |
| **MTP K=2 — recommended** | **141.4** | **1.19×** |
| MTP K=3 | 130.5 | 1.10× |

Full sweep + acceptance stats: [evidence/mtp/sweep/SUMMARY.md](evidence/mtp/sweep/SUMMARY.md).
Verify losslessness yourself: [tools/spec_losslessness_server.sh](tools/spec_losslessness_server.sh).

## NemoChonk-Nano-95B (Mistral 5 Nano)

Point `breadgin serve` at a `mistralai/NemoChonk-Nano-95B-A7B-Preview` checkpoint and the
engine auto-switches to the isolated native runtime: MXFP4 WMMA tensor-core MoE, `__dp4a`
INT8 draft LM-head, per-slot CUDA graphs, 30-layer Pixtral ViT, and 8× 1M-context slots
(8.39M live KV tokens). 95.1 tok/s single-stream, 301.4 tok/s at 8 concurrent users.
Specs: [docs/NEMOCHONK_ARCH_SPEC.md](docs/NEMOCHONK_ARCH_SPEC.md).

## Live dashboard

Real-time decode/prefill tok/s, 4-GPU layer activation waves, MoE expert heatmap,
prefix-cache hits, and test-time-compute orchestration at `/dashboard`
(browser polls `/api/telemetry` every 500 ms — all in-memory, nothing persists to disk).

## Requirements

- Linux x86_64 + NVIDIA driver, **CUDA Toolkit 12.x/13.x**, `make`, `g++`
- Rust toolchain (auto-installed by `./install.sh`)
- 4× Ampere GPUs ≥44 GiB (GLM-5.3-Flash / NemoChonk) or 1× `sm_120` GPU ≥24 GiB (Qwen4)
- Checkpoints (downloadable via `./install.sh`):
  [`canada-quant/GLM-5.3-Flash-W4A16-MTP`](https://huggingface.co/canada-quant/GLM-5.3-Flash-W4A16-MTP)
  (+ optional [`incoai/GLM-5.3-Flash-DFlash2`](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)),
  [`asf0/Qwen4-35B-A3B-GPTQ-Int4`](https://huggingface.co/asf0/Qwen4-35B-A3B-GPTQ-Int4),
  [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)

## Install

```bash
git clone https://github.com/Chleba/glm5.3-flash-sm80 breadgin
cd breadgin
./install.sh          # detects CUDA_ARCH + toolkit, builds native SASS, installs to ~/.local/bin
```

Manual: `make -C cuda all && cargo build --release --bin breadgin`.
Tests: `cargo test --release` (kernel parity suites + MTP parity).

## Usage

```bash
# Server — auto-size KV to fill VRAM (GLM-5.3-Flash + DFlash2 + vision)
breadgin serve \
  --model-dir ./models/GLM-5.3-Flash-W4A16-MTP \
  --dflash2-dir ./models/GLM-5.3-Flash-DFlash2 \
  --gpu-memory-utilization 0.95 --max-seq-len 0 --max-num-seqs 4 --port 8000

# Full 1M context × 3 slots
breadgin serve --model-dir ./models/GLM-5.3-Flash-W4A16-MTP --max-seq-len 1048576 --max-num-seqs 3

# CLI generation (text or multimodal)
breadgin generate --model-dir ./models/GLM-5.3-Flash-W4A16-MTP \
  --chat --prompt "Explain how SM80 tensor cores work." --max-tokens 256

# Real-weight kernel accuracy gates
breadgin verify-gates --model-dir ./models/GLM-5.3-Flash-W4A16-MTP --device 0
```

Wrapper: `MODEL_DIR=/path/to/models ./serve.sh`. Key env vars: `BREADGIN_MODEL_DIR`,
`BREADGIN_DFLASH2_K`, `BREADGIN_SPEC_PROFILE`, `BREADGIN_DECODE_PROFILE`.
Point any OpenAI-compatible client at `http://<host>:8000/v1` — see
[docs/](docs/) for architecture specs and the intelligence roadmap.

## Project layout

```text
breadgin/
├── install.sh / serve.sh      # one-command installer + server wrapper
├── cuda/                      # native sm_80/sm_120 kernels + FFI header
├── crates/
│   ├── kernels/               # breadgin-kernels — FFI bindings, auto-detecting build.rs
│   ├── engine/                # breadgin-engine — loaders, pipelines, drafters, vision, CPU oracles
│   ├── infer-kit/             # infer-kit — model/HW-agnostic test-time compute + sandbox
│   ├── profiler/              # breadgin-profiler — op profiler + HTML dashboard exporter
│   └── server/                # breadgin — CLI + Axum OpenAI servers + live /dashboard
├── docs/                      # architecture specs & roadmap
├── tools/                     # benchmark + losslessness + perf-sweep suites
├── notes/qwen4/               # Qwen4 design docs (GDN/QSA/PLE/MTP math)
└── evidence/                  # verified benchmark JSONs & sweep artifacts
```