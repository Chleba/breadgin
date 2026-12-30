# BreadGin

**Native Rust + CUDA inference engine for Ampere (`sm_80`) & Blackwell (`sm_120`).**
Zero-Python, single compiled `breadgin` binary with native SASS kernels (no PTX fallback) supporting **four model families** — auto-detected from `--model-dir` with zero configuration:

| Family | Architecture | Tested Hardware | Peak Decode / Concurrency |
|---|---|---|---|
| **GLM-5.3-Flash** | 45L W4A16 INT4 Marlin MoE (288E) · 34 KDA / 11 DSA · 4-stream mHC · 24L Vision ViT · DFlash2 `K=7` | 4× NVIDIA CMP 170HX 64 GiB (`sm_80`, PCIe Gen2 ×4) | **118.0 tok/s** (128K) · **266.8 tok/s** (4u agg) |
| **NemoChonk-Nano-95B** *(Mistral 5 Nano)* | 95.2B / 6.7B active · 40-block **MXFP4 E2M1** Shortcut-MoE (512E) · 32 GDP / 8 DSA · 30L Pixtral ViT · MTP-3 + W4 Draft · **`2× PP2` / `PP4` / `4× DP1`** · Live PEFT LoRA | 4× NVIDIA CMP 170HX 64 GiB (`sm_80`, PCIe Gen2 ×4) | **126.9–141.7 tok/s** (B=1) · **435.1 tok/s** (4u agg, `2× PP2`) |
| **Qwen4-35B-A3B** | 35B / 3B active · 40L W4A16 MoE (256E) · 30 GDN / 10 QSA · 19.07 GiB Pin-RAM UVA PLE · Native MTP / DFlash2 | 1× NVIDIA RTX 5090 32 GiB (`sm_120`) | **141.4 tok/s** (MTP `K=2`) · **141.6 tok/s** (DFlash2 `K=3`) |
| **NVIDIA Dory 2.0-4B** *(`Breadory2.0-4B` · Looped)* | 4.12B dense BF16 · 14 in + `24 × k` (`k=1..4`) + 14 out (`52–124` virtual L) · GDP + Mamba-2 + GQA · **Safetensors + GGUF v3** · **`4× DP1`** · Live Native Rust+CUDA Trainer | 4× NVIDIA CMP 170HX 64 GiB (`sm_80`, PCIe Gen2 ×4) | **140.5 / 101.1 / 64.1 tok/s** (1 GPU) · **551.8 / 398.7 / 253.8 tok/s** (`4× DP1`, `k=1/2/4`) |

<p align="center">
  <img src="assets/breadgin_banner.png" alt="BreadGin — Native Rust + CUDA Inference Engine" width="960">
</p>

## Highlights

- **Zero Python runtime:** A single compiled `breadgin` binary with native `sm_80` / `sm_120` SASS cubins (`cuobjdump` verified) serving an OpenAI-compatible HTTP/SSE API (`/v1/models` with canonical `capabilities`, `/v1/chat/completions` with text, `image_url`, reasoning effort, dynamic `num_loops`, and streaming tool calls, `/v1/completions`, `/v1/lora/*`, `/v1/train/*`, `/v1/code/verify`).
- **Interactive Terminal Launcher (`breadgin`):** Running `breadgin` with no arguments opens a zero-bloat terminal wizard that probes local GPUs/VRAM/RAM/CUDA SASS compatibility, scans disk in ~15 ms for compatible models (GLM-5.3-Flash, NemoChonk/BreadChonk-Nano-95B, Qwen4-35B-A3B, NVIDIA Dory 2.0 / Breadory2.0-4B Safetensors & GGUF) plus companion DFlash2 drafters, PEFT LoRAs, and Latent JEPA heads, pre-fills optimal options for your hardware, and launches directly or prints the exact CLI command.
- **Native Multi-Family Training Acceleration (`Stage 2A` `breadgin_train_ops` + `Stage 2B` Live `4× DP` Rust+CUDA Trainer):** Shared SM80/SM120 Tensor-Core Chunked-WY GDP (`21×–36.5×` faster GDP) & BF16 WMMA MXFP4 MoE (`14.9×`) PyTorch ops deliver **`9.4×–9.5×`** end-to-end speedup on Dory 2.0-4B (`~13×` w/ DPO ref-cache), **`~9×`** on NemoChonk-95B (`3.02s/trace` PP2), and **`10×`** on Qwen4 GDN — plus a zero-restart native Rust+CUDA `4× DP` LoRA trainer directly inside `breadgin serve` (`/v1/train/*`, `1.13s / 1.63s / 2.67s` at `S=2048 k=1/2/4` on 1 GPU, `4× DP` parallel).
- **Live Web Dashboard + Interactive 3D Neural Engine Atlas (`/dashboard`):** Zero-CDN self-contained real-time telemetry studio featuring an interactive 3D architecture viewer for every model family & topology (`2× PP2`, `PP4`, `4× DP1`, `1× GPU`), live GPU stage activation waves, MoE routed-expert heatmaps (256E / 288E / 512E), live PEFT LoRA hot-swap monitor, concurrent KV & prefix-cache inspector, and request orchestrator.
- **Lossless speculative decoding across all three families:** `DFlash2 K=7` (GLM), `MTP-3 + W4 Group-32 __dp4a Draft LM Head` with exact GPU Leviathan rejection sampling (NemoChonk), and native `MTP K=2` / `DFlash2 K=3` (Qwen4) — byte-identical greedy output vs plain decoding.
- **Full-VRAM auto KV sizing up to 1M (`1,048,576`) context:** Auto-sizes per-slot KV capacity via `--gpu-memory-utilization` (e.g. `3.34M` KV tokens on GLM, `4× 1M` on NemoChonk `2× PP2` or `8× 1M = 8.39M` KV tokens on `PP4`).
- **Exact multi-turn & multimodal prefix caching:** Preserves linear-attention recurrent states + sparse KV + image hash keys across turns (`22.2×–48.2×` TTFT speedup on coding-agent loops; `0` ViT re-encodes on multi-turn image chats).
- **4-tier test-time intelligence (GLM, via `crates/infer-kit`):** Selectable via OpenAI `model` name (`glm-5.3-flash`, `-think`, `-pro`, `-verify`) with `<0.5 ms` GPU KV cloning and Linux Landlock + Seccomp-BPF execution sandboxing.

---

## Live Dashboard & 3D Neural Engine Atlas

Open `http://<host>:8000/dashboard` (or `http://<host>:8000/`) on any running BreadGin server for:

- **Interactive 3D Neural Engine Atlas:** Orbit, pan, zoom, spread layers, run the Guided Tour, or switch between **Live Engine** and 3D architecture previews (`NemoChonk 2×PP2`, `NemoChonk PP4`, `GLM-5.3 PP4`, `Qwen4 1×GPU`) with live glowing activation pulses, GPU stage enclosures, intra-replica PCIe photon bridges, MoE constellations, Vision ViT prisms, Host-RAM PLE bank, golden LoRA ribbons, and SVG laser-tethered hover cards.
- **Replica-Aware Multi-GPU Pipeline:** Cleanly groups `2× PP2`, `4× DP1`, `PP4`, and `1× GPU` stages with per-GPU VRAM, utilization, temperature, power draw, step latency, and animated layer tiles.
- **Live MoE Expert Matrix, Throughput History, KV Slots & Request Orchestrator:** Polls `/api/telemetry` every 500 ms (all in-memory, zero hot-path overhead when idle).

<p align="center">
  <a href="docs/dashboard.gif"><img src="docs/dashboard.gif" alt="BreadGin Live Neural Engine Dashboard demo" width="560"></a>
</p>

---

## Requirements & Quick Install

- Linux x86_64 + NVIDIA GPU driver (`nvidia-smi`)
- **NVIDIA CUDA Toolkit 12.x or 13.x** (`nvcc`, `cuobjdump`, `libcudart`, `libcublas`)
- `make`, `g++`, `curl`
- Rust toolchain (auto-installed via `rustup` by `./install.sh`)
- **Hardware:**
  - **GLM-5.3-Flash / NemoChonk-Nano-95B:** 4× Ampere GPUs with ≥44 GiB VRAM (64 GiB CMP 170HX unlocks `2× PP2` & multi-slot 1M ctx)
  - **Qwen4-35B-A3B:** 1× Blackwell (`sm_120`) GPU with ≥24 GiB VRAM (22.12 GiB VRAM on RTX 5090)

```bash
git clone https://github.com/Chleba/breadgine.git
cd breadgine
./install.sh                  # auto-detects CUDA_ARCH + toolkit, builds native SASS, installs ~/.local/bin/breadgin
```

For Blackwell (`sm_120` / RTX 5090):
```bash
CUDA_ARCH=sm_120 CUDA_HOME=/opt/cuda ./install.sh
```

Manual build & tests:
```bash
make -C cuda all && cargo build --release --bin breadgin
cargo test --release -p breadgin-engine -p breadgin-kernels
```

> **Tip:** After switching git commits/branches, run `touch cuda/breadgin_kernels.cu crates/kernels/src/lib.rs` before rebuilding so Cargo re-links the static CUDA archive.

---

## Interactive CLI Launcher

Start `breadgin` in any terminal with no arguments to launch the built-in interactive setup wizard:

```bash
breadgin                                    # opens interactive wizard (when attached to a TTY)
breadgin interactive --search-dir /mnt/llm  # include extra folders to scan (aliases: ui, wizard, launch)
breadgin interactive --scan-only            # print hardware report & discovered models non-interactively
```

What the launcher does automatically:
- **Hardware & SASS check:** Probes NVIDIA GPUs, free/total VRAM, compute capability (`sm_XX`), host RAM, driver, and sandbox support, verifying that your GPU matches the binary's compiled native SASS architecture.
- **Fast disk discovery (~15 ms):** Scans `./models`, `~/models`, `~/.cache/huggingface/hub`, project `models/`/`checkpoints/`/`hf/` folders, `/models`, `/data`, `/mnt`, and env paths for compatible **GLM-5.3-Flash**, **NemoChonk / BreadChonk-Nano-95B**, and **Qwen4-35B-A3B** checkpoints alongside matching **DFlash2** drafters, **PEFT LoRA** adapters, and **Latent JEPA** heads (plus interactive `Scan another directory` and `Enter model path manually` options).
- **Guided 3-step flow (`Model › Mode › Options & Launch`):** Ranks models by hardware fit, pre-fills optimal defaults (drafter/MTP depth, `dp2-pp2`/`pp4` topology, vision, VRAM KV sizing, auto `breadchonk-nano-95b` model ID), shows a live CLI command preview, and lets you launch immediately (`Enter` or `r`) or print the generated command (`p`) for scripts/tmux.

---

## Model 1: GLM-5.3-Flash (`sm_80` · 4× CMP 170HX)

45 layers (`13/11/11/10` PP4 split: 3 dense + 42 sparse MoE; 34 KDA linear attention + 11 DSA sparse MLA), 288 routed experts (top-8 + 1 shared) in W4A16 INT4 Marlin (`1,502 GB/s`, 98.6% of HBM2e ceiling), 4-stream mHC, 24-layer BF16 Vision ViT on GPU 0 (`~15 ms`/image, `1.05 GiB`), CUDA-Graphed DFlash2 `K=7` drafter, exact 3-level prefix caching (`Live` / `Ckpt[0]` / `Ckpt[1]`), and 4-tier test-time intelligence (`glm-5.3-flash`, `-think`, `-pro`, `-verify`).

### Benchmarks — GLM-5.3-Flash (4× CMP 170HX vs `vLLM PP4 + DFlash2`)

Matched OpenAI SSE suite ([tools/compare_engines.py](tools/compare_engines.py), greedy `temperature=0.0`, raw JSONs in [evidence/](evidence/)):

| Metric | `vLLM PP4` | **BreadGin** | Result |
|---|---:|---:|---|
| **Cold Startup** | 864 s | **412.6 s** | **2.09× faster** |
| **Auto KV Pool (`util=0.95`)** | 1.92M tok (`262K` ctx) | **3.34M tok (`836K`×4 / `1M`×3)** | **1.74× larger / Full 1M ctx** |
| **64K Prefill (`needle=True`)** | 6,219 tok/s | **6,270 tok/s** | **+0.8%** |
| **128K Prefill (`needle=True`)** | 6,742 tok/s (19.3 s) | **6,687 tok/s (19.4 s)** | Tie (`0.992×`) |
| **2-User Aggregate / TTFT** | 153.1 tok/s / 381 ms | **186.5 tok/s / 132.5 ms** | **+21.8% agg / 2.88× TTFT** |
| **4-User Aggregate / TTFT** | 259.0 tok/s / 487 ms | **266.8 tok/s / 164.2 ms** | **+3.0% agg / 2.97× TTFT** |
| **Short Decode (prose / code / JSON)** | 97.6 / 93.0 / 117.0 tok/s | **81.5 / 89.0 / 104.7 tok/s** | `0.84–0.96×` |
| **Long Decode (16K / 64K / 128K)** | 135.4 / 120.5 / 138.8 tok/s | **112.3 / 104.1 / 118.0 tok/s** | `0.83–0.86×` (`needle=True`) |

**Verified Test-Time Intelligence & Prefix-Cache Uplift** (raw reports in [evidence/](evidence/), roadmap in [docs/INTELLIGENCE_ROADMAP.md](docs/INTELLIGENCE_ROADMAP.md)):

| Benchmark / Workload | Base (`glm-5.3-flash`) | Upgraded Tier | Uplift |
|---|---:|---:|---|
| **AIME 2025** (30 Olympiad math) | `24/30` (80.00%) `@high` | **`28/30` (93.33%)** `-pro@high` | **+13.33% (+4 solved, 0 reg.)** |
| **EvalPlus MBPP / MBPP+ v0.2.0** (378 tasks) | `95.24% / 81.48%` `@low` | **`97.88% / 85.98%`** `-verify@high` | **+4.50% MBPP+ (+17 tasks)** |
| **Systems-Coding IQ Suite** (12 tasks) | `6/12` (50.0%) `@low` | **`8/12` (66.7%)** `-pro` | **+16.7%** *(unguarded `max`: 0/12)* |
| **26K Coding-Agent Prefix Cache TTFT** | `6,870 ms` (cold) | **`309 ms`** (`Ckpt[0]`) / **`142.6 ms`** (`Live`) | **22.2× / 48.2× faster TTFT** |

### Examples — GLM-5.3-Flash

```bash
# 1. Download checkpoints
hf download canada-quant/GLM-5.3-Flash-W4A16-MTP --local-dir ./models/GLM-5.3-Flash-W4A16-MTP
hf download incoai/GLM-5.3-Flash-DFlash2          --local-dir ./models/GLM-5.3-Flash-DFlash2

# 2. Serve with auto-sized VRAM KV pool (836K ctx x 4 slots) + DFlash2 + Vision
breadgin serve \
  --model-dir ./models/GLM-5.3-Flash-W4A16-MTP \
  --dflash2-dir ./models/GLM-5.3-Flash-DFlash2 \
  --gpu-memory-utilization 0.95 --max-seq-len 0 --max-num-seqs 4 --port 8000

# 3. Serve full 1M (1,048,576) context x 3 concurrent slots
breadgin serve \
  --model-dir ./models/GLM-5.3-Flash-W4A16-MTP \
  --max-seq-len 1048576 --max-num-seqs 3 --gpu-memory-utilization 0.95 --port 8000

# 4. CLI generation (text & multimodal) + real-weight kernel accuracy gates
breadgin generate --model-dir ./models/GLM-5.3-Flash-W4A16-MTP \
  --chat --prompt "Explain how SM80 tensor cores work." --max-tokens 256
breadgin generate --model-dir ./models/GLM-5.3-Flash-W4A16-MTP \
  --image ./photo.png --prompt "Describe this image in detail." --max-tokens 256
breadgin verify-gates --model-dir ./models/GLM-5.3-Flash-W4A16-MTP --device 0
```

OpenAI API examples (selectable intelligence tier via `model`):
```bash
# Fast single-pass DFlash2 K=7
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "glm-5.3-flash",
  "messages": [{"role": "user", "content": "Write a lock-free SPSC ring buffer in Rust."}],
  "temperature": 0.0, "max_tokens": 1024
}'

# Parallel Differential Synthesis + Live-KV Cross-Examining Judge (-pro)
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "glm-5.3-flash-pro",
  "reasoning_effort": "high",
  "messages": [{"role": "user", "content": "Prove that there are infinitely many primes congruent to 3 mod 4."}]
}'

# Kernel-hardened Landlock+Seccomp Execution-in-the-Loop Verifier (-verify)
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "glm-5.3-flash-verify",
  "messages": [{"role": "user", "content": "Write Python function `merge_intervals(intervals)` and pass `assert merge_intervals([[1,3],[2,6],[8,10]]) == [[1,6],[8,10]]`."}]
}'
```

---

## Model 2: NemoChonk-Nano-95B / Mistral 5 Nano (`sm_80` · 4× CMP 170HX)

95.2B total / 6.7B active parameters (`53.94 GiB` native MXFP4+BF16), 40 decoder blocks across 72 slots (32 3-Householder **GDP** linear-attention + 8 Global **DSA** sparse MQA, 4 dense FFNs + 28 **512-expert MXFP4 E2M1 + UE8M0 Shortcut-MoE** overlapped on `side_stream` with mixers), 30-layer **Pixtral Vision ViT**, built-in **MTP-3 + W4 Group-32 `__dp4a` Draft LM Head** (`1,500 GB/s`, 98.4% of HBM2e) with exact GPU Leviathan rejection sampling, **Chunkwise WY Tensor-Core GDP prefill**, **262K+ multi-block parallel radix DSA top-K**, multimodal prefix caching, disconnect cancellation, incremental Tekken v15 `[TOOL_CALLS]` SSE streaming, and **reversible live PEFT LoRA hot-swapping**.

Supports **`--parallel auto|dp2-pp2|pp4|dp4`**: on 4× 64 GiB GPUs, `auto` launches the **`2× PP2` replica pool** (`GPUs [0,1]` + `GPUs [2,3]`) with prefix-cache-aware + least-loaded routing — cutting PCIe hops from `3 → 1`, isolating prefills from decodes across replicas, and delivering **435 tok/s** 4-user aggregate while keeping **4× 1M-context slots** live (`[50.6, 49.8, 50.6, 49.8] GiB` VRAM).

Design & plans: [docs/NEMOCHONK_ARCH_SPEC.md](docs/NEMOCHONK_ARCH_SPEC.md) · [docs/NEMOCHONK_PERF_PLAN.md](docs/NEMOCHONK_PERF_PLAN.md) · [docs/NEMOCHONK_PHASE2_PLAN.md](docs/NEMOCHONK_PHASE2_PLAN.md) · [docs/NEMOCHONK_LORA.md](docs/NEMOCHONK_LORA.md).

### Benchmarks — NemoChonk-Nano-95B (4× CMP 170HX 64 GiB)

Verified end-to-end server benchmarks ([tools/bench_nemochonk_perf.py](tools/bench_nemochonk_perf.py), warm CUDA Graphs, full stack MXFP4 + BF16 + Pixtral ViT + MTP-3 + W4 Draft LM):

| Workload / Metric | Initial `PP4` Baseline | Phase 1 `PP4` | **Phase 2 `2× PP2` (Default)** | Notes |
|---|---:|---:|---:|---|
| **Single-Stream Greedy (`temp=0`)** | 62.8–66.1 tok/s | 116.8–121.3 tok/s | **126.9–141.7 tok/s** | **2.14×** speedup · byte-identical MD5 (`18ff132d40b5`) |
| **Single-Stream Sampled (`temp=0.6..1.0`)** | 34.4–45.8 tok/s | 89.6–102.5 tok/s | **110.8–118.6 tok/s** | **2.59×–3.45×** · GPU Leviathan rejection sampling |
| **4× Concurrent Greedy (`conc_4u_t0`)** | 215.5 tok/s agg | 298.2 tok/s agg | **396.4 tok/s agg** | **1.84×** vs baseline across 2 independent PP2 replicas |
| **4× Concurrent Sampled (`conc_4u_t6`)** | 142.0 tok/s agg | 329.9 tok/s agg | **435.1 tok/s agg** | **3.06×** vs baseline · `B=2` CUDA Graphs per replica |
| **8× Concurrent (`PP4`, `--max-num-seqs 8`)** | — | **301.4 tok/s** *(peak 341.4)* | — | 8× **1M-ctx** slots (`8.39M` live KV tokens) |
| **Long-Context Decode (`128K` ctx)** | ~33 tok/s | — | **122.7 tok/s** | **3.7×** faster via 32-CTA parallel radix DSA Top-K |
| **Cold Prefill (`16K` / `64K` ctx)** | — | — | **3,425 / 3,214 tok/s** *(1 replica)* | **~6.4K tok/s** rig aggregate · Chunkwise WY + PRMT WMMA |
| **262K DSA Top-K Latency (`S=1` / `S=4`)** | ~2,400 / ~9,000+ µs | — | **410 / 835 µs** | Exact top-2048 parity verified at `past = 262,144` |
| **VRAM Footprint (`2× PP2`, 4× 1M slots)** | — | — | **`[50.6, 49.8, 50.6, 49.8] GiB`** | Balanced `[38, 34]` split + ViT on GPUs 0 & 2 |

### Examples — NemoChonk-Nano-95B

```bash
# 1. Download checkpoint (MXFP4 + BF16 + 30L Pixtral ViT + MTP-3 all included)
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./models/NemoChonk-Nano-95B-A7B-Preview

# 2. Serve in recommended 2x PP2 replica pool (--parallel auto selects 2x PP2 on 4x 64 GiB)
breadgin serve \
  --model-dir ./models/NemoChonk-Nano-95B-A7B-Preview \
  --served-model-name nemochonk-nano-95b \
  --parallel auto \
  --gpu-memory-utilization 0.95 \
  --max-num-seqs 4 \
  --port 8000

# 3. Alternative topologies: PP4 (up to 8x 1M-ctx slots = 8.39M KV) or 4x DP1 (0 PCIe hops)
breadgin serve --model-dir ./models/NemoChonk-Nano-95B-A7B-Preview --parallel pp4 --max-num-seqs 8 --gpu-memory-utilization 0.95
breadgin serve --model-dir ./models/NemoChonk-Nano-95B-A7B-Preview --parallel dp4 --max-num-seqs 4 --gpu-memory-utilization 0.95

# 4. Serve with an initial HuggingFace PEFT LoRA adapter
breadgin serve --model-dir ./models/NemoChonk-Nano-95B-A7B-Preview --lora-dir ./checkpoints/my_lora --port 8000

# 5. CLI generation (reasoning + multimodal Pixtral ViT + optional LoRA)
breadgin generate --model-dir ./models/NemoChonk-Nano-95B-A7B-Preview \
  --chat --thinking --prompt "Derive the optimal split-K tile size for Ampere HBM2e." --max-tokens 512
breadgin generate --model-dir ./models/NemoChonk-Nano-95B-A7B-Preview \
  --image ./diagram.png --prompt "Analyze this architecture diagram." --max-tokens 512
```

OpenAI API & Live LoRA Hot-Swap examples:
```bash
# Chat completion with reasoning_effort ("none" | "low" | "high" | "max") + streaming
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "nemochonk-nano-95b",
  "reasoning_effort": "high",
  "temperature": 0.6, "min_p": 0.05, "max_tokens": 1024, "stream": true,
  "messages": [{"role": "user", "content": "Compare 2x PP2 vs PP4 on PCIe Gen2 x4."}]
}'

# Multimodal Pixtral ViT image_url request (multi-turn images hit multimodal prefix cache!)
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "nemochonk-nano-95b",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "file:///path/to/photo.png"}},
    {"type": "text", "text": "What is shown in this image?"}
  ]}]
}'

# Zero-restart live PEFT LoRA hot-swap across all replicas (atomic rollback on error)
curl -s http://127.0.0.1:8000/v1/lora/status
curl -s -X POST http://127.0.0.1:8000/v1/lora/load -H 'Content-Type: application/json' \
  -d '{"adapter_dir": "/path/to/peft_lora_adapter"}'
curl -s -X POST http://127.0.0.1:8000/v1/lora/unload

# vLLM-compatible aliases also supported:
curl -s -X POST http://127.0.0.1:8000/v1/load_lora_adapter -H 'Content-Type: application/json' \
  -d '{"lora_name": "cycle_001", "lora_path": "/path/to/peft_lora_adapter"}'
```

---

## Model 3: Qwen4-35B-A3B (`sm_120` · 1× RTX 5090)

35B total / 3B active parameters, 40 layers (30 **GDN** Gated DeltaNet linear attention + 10 **QSA** sparse attention at interval 4), hidden 2048, vocab 248,320, 256-expert top-8 + 1 shared W4A16 INT4 MoE, **19.07 GiB FP8 PLE n-gram embedding table** in pinned host RAM (zero-copy UVA at Layer 1, 0 GiB VRAM), sync-free doorbell decode loop, and lossless native **MTP (`K=1..3`)** / **DFlash2 (`K=3`)** drafters. Loads on 1 GPU in `~18 s` (`22.12 GiB` VRAM).

Design docs & performance roadmap: [notes/qwen4/README.md](notes/qwen4/README.md) · [notes/qwen4/PERF_ROADMAP.md](notes/qwen4/PERF_ROADMAP.md) · [evidence/mtp/sweep/SUMMARY.md](evidence/mtp/sweep/SUMMARY.md).

### Benchmarks — Qwen4-35B-A3B (1× RTX 5090 `sm_120`, 700-token server completions, temp 0)

| Mode | Decode Throughput | vs Current Plain | Notes |
|---|---:|---:|---|
| Plain (`--drafter none`) | **118.5 tok/s** | `1.00×` | **1.76×** over initial 67.5 tok/s baseline (`14.3 → 8.40 ms/step`) |
| DFlash2 `K=3` (`--drafter dflash2`, `BREADGIN_DFLASH2_K=3`) | **141.6 tok/s** | **1.19×** | Separate 5-layer sliding-attn drafter |
| MTP `K=1` (`--drafter mtp --mtp-k 1`) | **133.2 tok/s** | `1.12×` | Native checkpoint `mtp.*` head |
| **MTP `K=2` (`--drafter mtp --mtp-k 2`) — Recommended** | **141.4 tok/s** | **1.19×** | **Zero extra weights** (loads from main checkpoint), lossless |
| MTP `K=3` (`--drafter mtp --mtp-k 3`) | **130.5 tok/s** | `1.10×` | Higher verify overhead (`~1.5 ms`/pos) |

Per-step decode-perf campaign wins (`DP1 → DP2a → DP2b → DP2c`): `qsa_topk` `2.360 → 0.206 ms` (**11.5×**), `qsa_attn` `2.726 → 1.073 ms` (**2.54×**), `moe_routed` `2.067 → 1.140 ms` (**1.81×**), `gdn_proj` `1.200 → 1.056 ms` (**1.14×**). Losslessness verified byte-identical vs plain decode via [tools/spec_losslessness_server.sh](tools/spec_losslessness_server.sh); M4 Transformers logit parity max diff `0.0162–0.0191 ≤ 2e-2` ([notes/qwen4/M4_TRANSFORMERS_PARITY.md](notes/qwen4/M4_TRANSFORMERS_PARITY.md)).

### Examples — Qwen4-35B-A3B

```bash
# 1. Build for Blackwell RTX 5090 (sm_120)
CUDA_ARCH=sm_120 CUDA_HOME=/opt/cuda ./install.sh

# 2. Serve — recommended native MTP K=2 drafter (141.4 tok/s, lossless)
breadgin serve \
  --model-dir ./models/Qwen4-35B-A3B-GPTQ-Int4 \
  --drafter mtp --mtp-k 2 \
  --no-vision --port 8000

# 3. Serve — alternative DFlash2 K=3 drafter (requires ./models/Qwen4-35B-A3B-Dflash2)
BREADGIN_DFLASH2_K=3 breadgin serve \
  --model-dir ./models/Qwen4-35B-A3B-GPTQ-Int4 \
  --drafter dflash2 --no-vision --port 8000

# 4. CLI generation with native MTP K=2
breadgin generate \
  --model-dir ./models/Qwen4-35B-A3B-GPTQ-Int4 \
  --drafter mtp --mtp-k 2 --no-vision \
  --chat --prompt "Explain Gated DeltaNet linear attention." --max-tokens 512

# 5. OpenAI chat completion (efforts: "none" | "low" | "high" | "xhigh")
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b",
  "reasoning_effort": "high",
  "temperature": 0.0, "max_tokens": 700,
  "messages": [{"role": "user", "content": "Implement a binary indexed tree in Rust."}]
}'

# 6. Verify speculative decoding losslessness & run 5-mode K-sweep
./tools/spec_losslessness_server.sh
./tools/k_sweep.sh
```

> Note: The Qwen4 checkpoint includes BF16 vision tensors (`model.visual.*`), while the engine's Qwen4 vision path is not yet wired — serve with `--no-vision`. See [notes/qwen4/CHECKPOINT_PROVENANCE.md](notes/qwen4/CHECKPOINT_PROVENANCE.md) for checkpoint details.

---

## Model 4: NVIDIA Dory 2.0-4B / `Breadory2.0-4B` (`sm_80` · 4× CMP 170HX)

4.12B dense BF16 **Looped Transformer** (`14` input + `24` recurrent × `k` + `14` output = **`52 / 76 / 100 / 124` virtual layers** for `k = 1..4`) combining **3-Householder GDP** linear attention, **Mamba-2 SSD**, **GQA**, and **SwiGLU**, with zero-config auto-detection for both **HuggingFace Safetensors** (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`, [`chleba/Breadory2.0-4B`](https://huggingface.co/chleba/Breadory2.0-4B)) and **GGUF v3** (`Q4_K_M`, `Q8_0`, `BF16`, `F16`).

Runs `4× DP1` (one full independent replica per GPU, zero PCIe hops) with `S==1` CUDA Graphs, per-request dynamic `"num_loops": 1..4`, `per_loop` / `shared` KV cache modes, opt-in `loop_draft` speculative decoding (using `k=1` early exit to draft for `k>1`), per-loop JEPA hidden-state taps + adaptive halting, live `/dashboard` + 3D Atlas looped-core visualization, and live native Rust+CUDA LoRA training (`/v1/train/*`).

### Benchmarks — Dory 2.0-4B / `Breadory2.0-4B` (4× CMP 170HX `sm_80`, CUDA Graphs ON)

| Loop Depth `k` (Virtual Layers) | 1 GPU Decode (`S=1`) | **`4× DP1` Aggregate** | Notes |
|---|---:|---:|---|
| **`k = 1`** (`52` layers) | **140.5 tok/s** | **551.8 tok/s** | Fastest single-pass depth |
| **`k = 2`** (`76` layers · default) | **101.1 tok/s** | **398.7 tok/s** | Default reasoning depth |
| **`k = 4`** (`124` layers) | **64.1 tok/s** | **253.8 tok/s** | Deepest recurrent pass (`+40%` rel canary lift on `Breadory2.0-4B`) |

### Examples — Dory 2.0-4B / `Breadory2.0-4B`

```bash
# 1. Serve Breadory2.0-4B (Safetensors or GGUF) in 4x DP1 mode with CUDA Graphs
hf download chleba/Breadory2.0-4B --local-dir ./models/Breadory2.0-4B
breadgin serve \
  --model-dir ./models/Breadory2.0-4B \
  --served-model-name Breadory2.0-4B \
  --parallel dp4 \
  --dory2-loops 2 \
  --dory2-kv-mode per_loop \
  --max-seq-len 32768 \
  --host 0.0.0.0 --port 8000

# 2. Override loop depth dynamically per request (k = 1..4)
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Breadory2.0-4B",
  "num_loops": 4,
  "temperature": 0.6, "max_tokens": 2048,
  "messages": [{"role": "user", "content": "Prove that sqrt(2) is irrational and formalize each step."}]
}'
```

---

## Native Training Acceleration (`Stage 2A` `breadgin_train_ops` + `Stage 2B` Live `4× DP` Rust Trainer)

BreadGin also exposes its native SM80/SM120 Tensor-Core CUDA kernels for **high-speed LoRA post-training** across all supported architectures — both as a drop-in PyTorch C++ extension (**Stage 2A**) and as a zero-restart Rust+CUDA live trainer directly inside `breadgin serve` (**Stage 2B**):

| Stage & Component | Covered Families | Verified Speedup & Parity |
|---|---|---|
| **Stage 2A — `breadgin_train_ops` (`cuda/gdp_train_kernels.cu` + `cuda/nemochonk_kernels.cu`)** | **Dory 2.0-4B** (`HH=3, DK=64, DV=32`), **NemoChonk-95B** (`HH=3, DK=128, DV=64` + 512E MXFP4 MoE), **Qwen4-35B** (`HH=1, DK=128, DV=128` GDN) | **`21×–36.5×`** GDP fwd+bwd · **`14.9×`** BF16 WMMA MXFP4 MoE · **`9.4×–9.5×`** Dory 2.0 end-to-end (`S=2048`: `1.05s / 1.60s / 2.77s` at `k=1/2/4`, `~13×` w/ DPO ref-cache) · **`~9×`** NemoChonk-95B (`3.02s/trace` PP2, `~6s/step` `2×PP2` DDP) · **`10×`** Qwen4 GDN · `7/7` `T1-GDP` + `7/7` `T1` MXFP4 gradchecks (`cos = 0.99999+`, 100% bit-deterministic) |
| **Stage 2B — Live Native Rust+CUDA `4× DP` Trainer (`cuda/train_bwd_kernels.cu` + `crates/engine/src/dory2/trainer.rs`)** | **Dory 2.0-4B** (`70` BF16 `attn_mlp` LoRA targets, shared backward kernel library reusable for NemoChonk/Qwen4) | **`8.8×–9.8×`** faster on 1 GPU (`T2-RUST` `S=2048`: **`1.13s / 1.63s / 2.67s`** at `k=1/2/4`) · **`4× DP`** parallel across 4 GPUs · **zero-restart** live weight merge (`100%` bit-exact) · **`11/11`** `T2-BWD` gradchecks (`cos = 0.999998–1.000000`) · exports standard HuggingFace PEFT `rsLoRA` (`"task_type": "CAUSAL_LM"`) |

```bash
# Build & verify Stage 2A PyTorch ops (sm_80 or sm_120)
CUDA_HOME=/usr/local/cuda-13.2 make -C cuda all CUDA_ARCH=sm_80
cd crates/train-ops && BREADGIN_CUDA_ARCH=sm_80 python setup.py build_ext --inplace
python tools/train_ops_gradcheck.py && python tools/gdp_train_gradcheck.py && python tools/train_bwd_gradcheck.py

# Stage 2B live zero-restart Rust+CUDA LoRA training on a running breadgin Dory 2.0 server
curl -s -X POST http://127.0.0.1:8000/v1/train/init_lora -H 'Content-Type: application/json' \
  -d '{"rank": 24, "alpha": 48.0, "lr": 3e-5, "recurrent_lr_scale": 0.5}'
curl -s http://127.0.0.1:8000/v1/train/status
curl -s -X POST http://127.0.0.1:8000/v1/train/save_lora -H 'Content-Type: application/json' \
  -d '{"output_dir": "./checkpoints/dory2_live_lora"}'
```

---

## Wrapper Script, Endpoints & Key Environment Variables

Convenience wrapper (`./serve.sh` auto-detects model family when `SERVED_MODEL_NAME` is unset):
```bash
MODEL_DIR=./models/NemoChonk-Nano-95B-A7B-Preview PARALLEL=auto MAX_NUM_SEQS=4 ./serve.sh
MODEL_DIR=./models/GLM-5.3-Flash-W4A16-MTP MAX_SEQ_LEN=1048576 MAX_NUM_SEQS=3 ./serve.sh
```

**HTTP Endpoints:**
- `GET /dashboard` (and `GET /`) — Live Neural Engine Dashboard & 3D Atlas
- `GET /api/telemetry` · `POST /api/telemetry/reset` — Live JSON telemetry snapshot & counter reset
- `GET /health` · `GET /v1/models` — Health & canonical `capabilities` metadata
- `POST /v1/chat/completions` · `POST /v1/completions` — OpenAI-compatible text, vision (`image_url`), reasoning & streaming tool calling
- `GET /v1/lora/status` · `POST /v1/lora/load` · `POST /v1/lora/unload` (plus vLLM aliases `/v1/load_lora_adapter`, `/v1/unload_lora_adapter`) — Live NemoChonk PEFT LoRA hot-swap
- `POST /v1/train/init_lora` · `POST /v1/train/rft_step` · `POST /v1/train/save_lora` · `GET /v1/train/status` — Live zero-restart native Rust+CUDA `4× DP` LoRA trainer (Dory 2.0)
- `POST /v1/code/verify` · `GET /v1/profiler/dashboard` — GLM execution verifier & op profiler

**Key Environment Variables:**
- `CUDA_ARCH` (`sm_80` / `sm_120`), `CUDA_HOME` — build-time target SASS architecture & CUDA toolkit
- `BREADGIN_MODEL_DIR`, `BREADGIN_DFLASH2_DIR`, `BREADGIN_SANDBOX` (`auto|strict|off`)
- `NEMOCHONK_PARALLEL` (`auto|dp2-pp2|pp4|dp4`), `NEMOCHONK_LORA_DIR`, `NEMOCHONK_NO_VISION=1`, `NEMOCHONK_NO_MTP=1`
- `BREADGIN_DFLASH2_K`, `BREADGIN_DECODE_PROFILE`, `BREADGIN_SPEC_PROFILE`, `BREADGIN_NO_GRAPH`

---

## Project Layout

```text
breadgine/
├── install.sh / serve.sh      # one-command installer + multi-family server wrapper
├── assets/                    # branding banner
├── cuda/
│   ├── Makefile               # auto-detecting nvcc + cuobjdump native SASS build
│   ├── breadgin_kernels.cu    # native sm_80/sm_120 kernels (Marlin MoE, KDA, DSA, GDN, QSA, PLE, mHC, DFlash2, MTP)
│   ├── nemochonk_kernels.cu   # native sm_80 NemoChonk kernels (MXFP4 PRMT/WMMA MoE, WY GDP, DSA-MQA, W4 draft, Pixtral ViT)
│   ├── dory2_kernels.cu       # native sm_80 Dory 2.0 looped-transformer kernels (Mamba-2 SSD, GDP, GQA, GGUF dequant)
│   ├── gdp_train_kernels.cu   # Stage 2A multi-family SM80/SM120 Tensor-Core Chunked-WY GDP fwd+bwd (Dory2/NemoChonk/Qwen4)
│   ├── train_bwd_kernels.cu   # Stage 2B shared SM80/SM120 backward kernel library (RMSNorm, RoPE, SwiGLU, FlashGQA, Mamba-2, AdamW, LoRA merge)
│   └── breadgin_kernels.h     # C FFI header
├── crates/
│   ├── infer-kit/             # model/HW-agnostic test-time compute, Landlock+Seccomp sandbox & live orchestrator
│   ├── kernels/               # breadgin-kernels — Rust FFI bindings + auto-CUDA build.rs
│   ├── train-ops/             # breadgin_train_ops — PyTorch C++ extension exposing MXFP4 MoE, GDP & backward kernels + gradchecks
│   ├── engine/                # breadgin-engine — loaders, pipelines, replica pools, CUDA Graphs, drafters, vision, native Stage 2B trainer
│   ├── profiler/              # breadgin-profiler — zero-overhead op profiler & HTML exporter
│   └── server/                # breadgin — CLI + interactive launcher + Axum OpenAI/Train servers + live /dashboard & 3D Atlas
├── docs/                      # NemoChonk specs/plans/LoRA + intelligence roadmap + dashboard.gif
├── notes/qwen4/               # Qwen4 design docs (GDN/QSA/PLE/MTP math, parity recipes, perf roadmap)
├── tools/                     # benchmark suites (compare_engines.py, bench_nemochonk_perf.py, k_sweep.sh, losslessness)
└── evidence/                  # verified benchmark JSONs, sweep summaries & kernel gate reports
```

---

## Where to find us

- **Website:** [chdata.cz](https://chdata.cz) (CHD-Data)
- **LinkedIn:** [Lukas Franek (Chleba)](https://www.linkedin.com/in/lukas-franek-82120423/)
- **GitHub:** [github.com/Chleba](https://github.com/Chleba)
- **Hugging Face:** [huggingface.co/chleba](https://huggingface.co/chleba)

**Need even more efficiency or dedicated on-premise deployment?** The open release is production-ready. Our enterprise versions at [**CHD-Data**](https://chdata.cz) go further — custom CUDA/Rust inference optimization, Latent JEPA runtime steering and online adaptation tuned to your exact workload, and turn-key local AI deployment so your data never leaves your network. Built for AI labs, inference providers, and enterprises running models at scale. Deployed on your infrastructure, or in the cloud and region you choose. [**Talk to our team → info@chdata.cz**](mailto:info@chdata.cz)

## License

Released under **Apache 2.0** (full text in [LICENSE](LICENSE)).

## Citation

If you use BreadGin in your work, please cite:

```bibtex
@misc{breadgin_chdata_2026,
  title     = {BreadGin: Native Rust + CUDA Inference Engine with Latent JEPA},
  author    = {Lukas Franek and {CHD-Data}},
  year      = {2026},
  url       = {https://github.com/Chleba/breadgin},
}
```
