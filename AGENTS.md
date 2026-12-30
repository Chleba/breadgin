# AGENTS.md

Version: v0.1.0 (see CHANGELOG.md). This is the official release version; the Cargo workspace version (`version = "0.1.0"` under `[workspace.package]` in Cargo.toml) is already aligned.

Project: `breadgin` — native Rust + CUDA inference & live LoRA training engine for FOUR model families (`GLM-5.3-Flash`, `Qwen4-35B-A3B`, `NemoChonk-Nano-95B`, and `NVIDIA Dory 2.0-4B`). Zero-Python.
OpenAI-compatible HTTP/SSE server + live web dashboard & 3D Neural Engine Atlas.

- **GLM-5.3-Flash** (sm_80, 4× CMP 170HX 64 GiB, PCIe Gen2 ×4, P2P disabled): W4A16 INT4 MoE +
  hybrid KDA/DSA + mHC + native vision ViT + DFlash2 block-diffusion speculative decoding,
  4-GPU pipeline.
- **Qwen4-35B-A3B** (sm_120, 1× RTX 5090): W4A16 INT4 MoE + GDN/QSA hybrid attention + PLE
  n-gram embeddings + native MTP/DFlash2 speculative drafters, single-GPU. Design docs in
  `notes/qwen4/`.

## Workspace layout

- `crates/kernels` (`breadgin-kernels`): Rust FFI bindings to native CUDA kernels; `build.rs`
  auto-detects `CUDA_HOME`/`nvcc`, links the arch-tagged archive (`cuda/libbreadgin_sm80.a` or
  `cuda/libbreadgin_sm120.a` per `CUDA_ARCH`).
- `crates/engine` (`breadgin-engine`): model loader (safetensors mmap), GLM 4-GPU pipeline +
  qwen4 single-GPU pipeline, DFlash2 + MTP drafters, CPU oracle, vision. Modules: `chat`,
  `config`, `cpu_oracle`, `dflash2`, `gates`, `mtp`, `model`, `pipeline`, `safetensors`,
  `vision`, `models/{glm5,qwen4}.rs` (per-family adapters).
- `crates/profiler` (`breadgin-profiler`): op profiler (`ProfilerLevel` Off/Counters/Sampled/Trace),
  constants `NUM_ROUTED_LAYERS=42`, `NUM_EXPERTS=288`; exports JSONL + offline HTML dashboard.
- `crates/server` (bin `breadgin`): clap CLI + Axum server. `main.rs` (routes, handlers),
  `dashboard.rs` — the entire dashboard is ONE Rust string constant `DASHBOARD_HTML`; edit
  JS/CSS there, there are no separate web assets.
- `cuda/`: `breadgin_kernels.cu` (~11.7k lines, all kernels), `breadgin_kernels.h` (C FFI),
  `Makefile` (`nvcc -arch=$CUDA_ARCH` → `libbreadgin_sm80.a` / `libbreadgin_sm120.a`; `verify_elf`
  target enforces real SASS, no PTX-only fallback).
- `tools/`: `compare_engines.py` (OpenAI SSE benchmark suite), `gpu_probe`, `profile_ops`,
  `k_sweep.sh` (qwen4 5-mode drafter perf sweep: plain/dfk3/mtp1/2/3),
  `spec_losslessness_server.sh` (spec-decode byte-identity gate: k3/adaptive/mtp1/2/3),
  `mtp_shapes.py` (MTP tensor-shape reference), `convert_m4.py` (M4 transformers
  logit-parity converter), plus bench scripts (`bench_aime25.py`, `bench_mbpp_plus.py`, …).
- `evidence/`: benchmark JSONs, profiler artifacts (`profiler-dashboard.html`,
  `profiler-trace.jsonl`), hardware reports; `evidence/mtp/` — qwen4 drafter sweep raw
  responses/wall-times + `sweep/SUMMARY.md` (K-sweep perf + losslessness results).
- `notes/qwen4/`: qwen4 design docs — `README.md` (index), `GDN_MATH.md`, `QSA_MATH.md`,
  `HC_PLE_ROUTER_MATH.md`, `PLE_LAYOUT.md`, `MTP_DESIGN.md`, `SPEC_COMMIT_DESIGN.md`,
  `M4_TRANSFORMERS_PARITY.md`, plus golden artifacts (`config.json`, `config_gptq.json`,
  `index_summary.txt`, `ple_hash_golden.json`, `tokenizer_golden.json`, HF reference
  `modeling_qwen4_moe.py` / `configuration_qwen4_moe.py`).
- `notes/reference_modeling/`: upstream HF modeling code snapshots for reference.
- `metadata/`: empty. `docs/`: `dashboard.gif`, `INTELLIGENCE_ROADMAP.md`,
  `expert-pruning-analysis.md`.
- `GLM-5.3-Flash-SM80-RUNBOOK.md`: PLAN-ONLY development runbook for a separate host workdir —
  describes gates/stages, NOT the current built state. Don't confuse it with reality.

## Model architecture (from RUNBOOK/config)

- 45 text layers: 3 dense + 42 sparse MoE (layers 3–44); 34 `linear_attention` (KDA) +
  11 `deepseek_sparse_attention` (DSA) at indices 3,7,…,43.
- MoE: 288 routed experts, top-8 + 1 shared expert; FP32 sigmoid `noaux_tc` routing with
  `e_score_correction_bias`; `norm_topk_prob=true`; `routed_scaling_factor=2.5`.
- Weights: `canada-quant/GLM-5.3-Flash-W4A16-MTP` (177.7 GiB, compressed-tensors symmetric
  group-128); router/gate weights BF16/F32 unquantized; per-expert W4A16 Marlin repack happens
  ON GPU at load time (`breadgin_repack_w4a16_marlin`).
- Optional DFlash2 drafter (~2.18 GiB, K=7, block_size=8); BF16 vision ViT on GPU 0
  (~1.05 GiB, ~15 ms per 448×336 image).

### Qwen4-35B-A3B family (sm_120, single GPU)

- `model_type qwen4_moe`: 40 layers (30 GDN linear-attention + 10 QSA at interval 4),
  hidden 2048, vocab 248320; MoE 256 experts top-8 + 1 shared; PLE n-gram embedding at
  layer idx 1 (19.07 GiB in pinned host RAM, zero-copy UVA).
- Checkpoint `./models/Qwen4-35B-A3B-GPTQ-Int4` (43 GB, compressed-tensors W4 group-128,
  `mtp.*` tensors included); loads on 1 GPU in ~18 s (22.12 GiB VRAM). The Hub repo is
  deprecated with weights removed (2026-12-13) and the local copy is the only known one —
  see `notes/qwen4/CHECKPOINT_PROVENANCE.md`.
- Drafters (lossless, byte-identical outputs vs no-drafter at temp 0):
  - `--drafter mtp --mtp-k 2` — RECOMMENDED default, 141.4 tok/s = 1.19x vs plain 118.5 on
    RTX 5090 (700-token server completions; plain decode itself gained 1.76x over the
    decode-perf campaign, 67.5 → 118.5, step 14.3 → 8.40 ms); MTP = the checkpoint's native 1-layer QSA draft
    head (`mtp.*` tensors, BF16, shared embed/lm_head), loads from the main checkpoint.
  - `--drafter dflash2` (K=3 via `BREADGIN_DFLASH2_K=3`) — 141.6 tok/s (1.19x), needs
    `./models/Qwen4-35B-A3B-Dflash2` (separate 5-layer sliding-attn drafter).
  - Full table + acceptance stats: `evidence/mtp/sweep/SUMMARY.md`.

## Build & run

- `CUDA_ARCH=sm_80` (default, 4× CMP 170HX rig) or `CUDA_ARCH=sm_120 CUDA_HOME=/opt/cuda`
  (RTX 5090). Multi-arch builds produce arch-tagged libs (`libbreadgin_sm80.a` /
  `libbreadgin_sm120.a`); `verify_elf` enforces real SASS.
- **GOTCHA (stale binary):** after ANY `git checkout`, force-rebuild:
  `touch cuda/breadgin_kernels.cu crates/kernels/src/lib.rs` — build.rs `rerun-if-changed` keys
  on the archive file, which a checkout may not change (documented in
  `crates/kernels/build.rs` comment).
- `./install.sh` — checks toolchain, detects `CUDA_ARCH` (default `sm_80`) + CUDA Toolkit
  12.x/13.x, runs `make -C cuda all` + `cargo build --release --bin breadgin`, verifies
  embedded SASS via `cuobjdump`. Flags: `--no-install`, `--test`, `--download-models`,
  `--models-dir=`, `--prefix=`.
- Manual: `make -C cuda all && cargo build --release --bin breadgin`. Tests:
  `cargo test --release` (67 tests in `cargo test --release -p breadgin-engine -p breadgin-kernels`,
  incl. per-kernel-family CPU-reference parity suites + 7 MTP parity tests + 3 DP2c kernel
  parity tests).
- `./serve.sh` — wrapper for `breadgin serve`. Env: `MODEL_DIR`
  (default `./models/GLM-5.3-Flash-W4A16-MTP`), `DFLASH2_DIR`, `HOST=0.0.0.0`, `PORT=8000`,
  `GPU_MEMORY_UTILIZATION=0.95`, `MAX_SEQ_LEN=0` (auto-size KV to fill VRAM, up to 1M ctx),
  `MAX_NUM_SEQS=4`, `PROFILER=off`; extra args pass through.
- CLI subcommands: `serve`, `generate` (`--chat/--prompt/--image/--max-tokens/--temperature`),
  `bench`, `verify-gates`. Important serve flags: `--model-dir`, `--dflash2-dir`, `--no-dflash2`,
  `--no-vision`, `--host`, `--port`, `--served-model-name`, `--max-seq-len`,
  `--gpu-memory-utilization`, `--max-num-seqs`, `--max-chunk-tokens`,
  `--profiler` (off|counters|sampled|trace), `--drafter` (mtp|dflash2|none),
  `--mtp-k` (1..=3, only with `--drafter mtp`).
- Key env vars: `BREADGIN_DFLASH2_K` (force draft K, qwen4), `BREADGIN_SPEC_PROFILE` (per-phase
  `[specprof]` timing), `BREADGIN_SPEC_REJECT_ALL` (debug: force all drafts rejected),
  `BREADGIN_SPEC_DEBUG` (past/seq_len drift log), `BREADGIN_DUMP_LOGITS` (logit dump for parity
  testing), `BREADGIN_MTP_PROFILE`, `BREADGIN_NO_GRAPH`, `BREADGIN_MOE_GEMV` (qwen4 decode: routed-expert
  GEMV for S<=8, default ON; `=0` opts out → Marlin everywhere), `BREADGIN_QSA_TOPK_PAR`
  (qwen4 decode S==1 parallel QSA indexer topk, default ON; `=0` opts out),
  `BREADGIN_QSA_ATTN_FAST` (qwen4 decode warp-per-index QSA attention, default ON; `=0` opts out
  → legacy serial kernel), `BREADGIN_DECODE_PROFILE` (qwen4 per-phase decode profiler; `=2` CUDA
  events, `=3` fine-grained phase accumulator).
- Server: family-aware `/v1/models` ids (`qwen4-35b-a3b` / `glm-5.3-flash`;
  `--served-model-name` overrides), config-driven dashboard dims (40×256 vs 42×288),
  topology-aware CLI about strings.
- Validation gates: `cargo test --release -p breadgin-engine -p breadgin-kernels` (67 tests);
  losslessness: CLI `generate` cmp + `tools/spec_losslessness_server.sh`; perf sweep:
  `tools/k_sweep.sh`; GLM golden regression (tok4715 recipe); M4 transformers logit parity
  (max diff 0.0191/0.0162 ≤ 2e-2; `tools/convert_m4.py` + `notes/qwen4/M4_TRANSFORMERS_PARITY.md`).
- Endpoints: `/v1/models`, `/v1/chat/completions` (text + `image_url` + tools/tool_calls),
  `/v1/completions`, `/dashboard`, `/api/telemetry` (GET), `/api/telemetry/reset` (POST),
  `/v1/profiler/dashboard`.

## Telemetry & MoE expert histogram (important for analytics work)

- Live telemetry: `LiveTelemetry` atomics in `crates/engine/src/pipeline.rs` (~lines 86–111),
  incremented inline in the request path; snapshot via `DashboardHub` in
  `crates/server/src/dashboard.rs`; browser polls `/api/telemetry` every 500 ms. ALL in-memory —
  nothing persists to disk.
- Per-expert activation counters ALREADY EXIST: `MoeWeights.d_expert_hist`: `DeviceBuf`
  (one u32 per expert, per MoE layer, allocated zeroed at `model.rs` ~line 380); CUDA kernel
  `moe_router_topk_kernel` does `atomicAdd(&expert_hist[chosen], 1)`
  (`cuda/breadgin_kernels.cu` ~lines 9993–10065, graph-safe); read via
  `PipelineEngine::read_expert_hist()` (`pipeline.rs` ~1091–1098, `StageMsg::ReadExpertHist`,
  ~11 KiB D2H per GPU); reset via `reset_telemetry()`/`StageMsg::ResetExpertHist`.
- Server aggregates into `ExpertMatrixSnapshot` (`dashboard.rs` ~470–540): cumulative + delta
  per `[layer][expert]`, `top_live`/`top_total` (12 entries each); dashboard renders 42×288
  heatmap canvas + "Top Active Experts (Live)" list.
- Profiler (trace level) additionally records per-step routed expert assignments:
  `prof.record_moe_step(...)` with `moe_topk_idx` (`model.rs` ~1073–1081); exports to
  `evidence/profiler-trace.jsonl` + `profiler-dashboard.html`.

## Hardcoded constants / gotchas

- Expert count 288 appears as floor/headroom in scratch sizing:
  `tc.n_routed_experts.max(288)` (`model.rs` ~522–524), `+288` tile headroom in
  `breadgin_moe_w4a16_marlin_gpu` (`breadgin_kernels.cu` ~4114–4176), shared-mem arrays sized 512 in
  router/dedup kernels. Config-driven elsewhere.
- No expert masking/disabling mechanism exists at inference time (verified by grep — no
  `expert_mask`/blacklist anywhere).
- sm_80/sm_120 native SASS only — no PTX fallback; CUDA toolkit required at build time.
- **Stale-binary checkout trap:** `git checkout` may leave a stale binary (see Build & run
  above) — always `touch cuda/breadgin_kernels.cu crates/kernels/src/lib.rs` after switching
  commits.
- **Test serialization:** the two `qwen4_layer_trace` full-checkpoint tests are serialized
  behind a static `VRAM_MUTEX` (`crates/engine/tests/qwen4_layer_trace.rs`) — concurrent
  22 GiB loads OOM a 32 GiB card.
- **qwen4 decode-perf defaults (DP2a/DP2b/DP2c):** routed-expert MoE uses the dequant-in-register
  GEMV for every decode/verify batch S<=8 (Marlin stays for prefill; `BREADGIN_MOE_GEMV=0` opts
  out), QSA indexer topk uses parallel stable rank-count at decode S==1 (`BREADGIN_QSA_TOPK_PAR=0`
  opts out), QSA decode attention uses the warp-per-index kernel (`BREADGIN_QSA_ATTN_FAST=0`
  opts out), and the four GDN in-projection GEMMs run as ONE grouped launch for S<=8
  (`BREADGIN_GDN_PROJ_GROUP=0` opts out; bit-identical per-row math, 1.20 -> 1.06 ms/step).
  Opt-in DP2c candidates that FAILED their perf gates and stay OFF — do NOT re-try them
  standalone: `BREADGIN_HC_FUSED=1` (fused HC mix chain — custom GEMV 1.86 vs cuBLAS chain
  0.89 ms at 8192×2048, ~2x slower; beating it needs fusion into NEIGHBORING projection
  epilogues/prologues, not a standalone kernel) and `BREADGIN_HEAD_FAST=1` (fast lm_head GEMV —
  0.911 vs 0.905 ms; sinv mma is already at the bandwidth floor). Numerics re-baselines, by
design: MoE GEMV changed
  accumulation order (CLI determinism baseline md5 `7c104e94…`), QSA attn restructure
  re-baselined again (sweep md5 `aff36907…`; CLI md5 `e62d0498…`, prompt not archived —
  fresh-prompt reference `e1b674f9…`). Drafter-vs-no-drafter losslessness holds
  byte-identical throughout. Server-path `BREADGIN_DECODE_PROFILE=3` graph-capture bug fixed
  in DP2c (pipeline.rs `use_graph_s1*` now mirrors the model.rs prof3/`BREADGIN_NO_GRAPH` guards).
  Next-stage decode-perf roadmap (ranked levers, basalt references, gates recipe):
  `notes/qwen4/PERF_ROADMAP.md`.
- **qwen4 max_seq cap:** 16384 tokens per slot — `family_max_seq_cap()`
  (`crates/engine/src/model.rs` ~2082): the QSA indexer kernel keeps its per-block score
  table in STATIC shared memory (`QSA_MAX_BLOCKS 4096` in `breadgin_kernels.cu`); with
  `indexer_compress_ratio 4` that bounds the addressable sequence at 4096×4 = 16384. GLM:
  uncapped.
- **qwen4 Marlin path is deterministic** (unlike GLM's atomic MoE kernel — see below).
- **Pre-existing GLM spec nondeterminism (documented, untouched):** GLM single-stage spec
  path (`model.rs`) is nondeterministic with drafter on synth-model; GLM 32-token generate
  nondeterminism (atomic MoE kernel).
- **qwen4 vision:** checkpoint ships no vision weights — serve with `--no-vision`.
- **MTP K≥3 verify cost:** ~1.5 ms/extra position (chunked-verify is a future option).
- Commit style: short conventional subjects, e.g. "README: add live dashboard screenshot",
  "feat: ...", "chore: ...".
- `.playwright-cli/` and `target/` are local tooling/build dirs — never commit them.

## When working in this repo

- Read `README.md` for benchmarks/highlights, RUNBOOK for GLM architecture detail (with the
  plan-only caveat), `evidence/STATUS.md` for current state, and `notes/qwen4/` (start at its
  `README.md` index) for qwen4 design docs (GDN/QSA/PLE/MTP math, spec-commit design, parity
  recipes). For decode-perf work, read `notes/qwen4/PERF_ROADMAP.md` first (banked state,
  failed-candidate evidence, ranked next levers, gates recipe).
- Which gates to run for which change:
  - Kernel changes → `cargo test --release -p breadgin-kernels` (CPU-reference parity suites).
  - Engine/model changes → `cargo test --release -p breadgin-engine` (+ qwen4 layer-trace tests
    for full-checkpoint paths; they need the real checkpoint and are VRAM-mutex-serialized).
  - Spec-decode changes → losslessness gates: CLI `generate` cmp +
    `tools/spec_losslessness_server.sh`; perf changes → `tools/k_sweep.sh`.
  - Logit/parity changes → `tools/convert_m4.py` recipe (`notes/qwen4/M4_TRANSFORMERS_PARITY.md`).
- Dashboard UI changes → edit the `DASHBOARD_HTML` string in `crates/server/src/dashboard.rs`
  (self-contained HTML/CSS/JS, zero CDN deps); dashboard dims are config-driven per family
  (40×256 qwen4 vs 42×288 GLM).
- Kernel changes → `cuda/breadgin_kernels.cu` + FFI decl in `crates/kernels/src/lib.rs` + header
  `cuda/breadgin_kernels.h`; rebuild with `make -C cuda all` (remember the checkout trap above).

---

## NemoChonk-Nano-95B, Native Latent JEPA v3 (`B1+B2+B3`), Online JEPA & `breadgin_train_ops` (`feat/nemochonk-jepa-v3`)

Added a third full model family (**NemoChonk-Nano-95B / `breadchonk-nano-95b`**, `mistral_large5`, 72-slot GDP+DSA+Shortcut Latent MXFP4 MoE, `dp2-pp2` across 4× CMP 170HX `sm_80`) plus **Native Latent JEPA v3**, Zero-Label Online JEPA (default OFF), upgraded `/dashboard` & 3D Atlas telemetry, and PyTorch training ops (`breadgin_train_ops`).

### Key Files & Endpoints
- **Inference & Native JEPA v3 (`crates/engine/src/nemochonk/` + `crates/server/src/dashboard.rs`):**
  - `jepa.rs`: Native FP32 Latent JEPA head tapping 3-stream Wide Residual collapsed states at **Slot 38 (`z_mid[3072]`)** & **Slot 71 (`z_fin[3072]`)** (`< 0.2 ms` overhead), `spiral_breaker` live `[/THINK]` injection, **`latent_rewind` (`B2`, 0 extra VRAM, bit-exact KV+GDP rollback to peak $t^*$ via `prefill_only`)**, parallel 2-replica `guarded_bo2`, live 64-tok **Step-PRM $\Delta U_k$ trajectory**, causal **B3 zero-label temporal physics** (`causal_tortuosity`, `causal_loop_sim`, `causal_vel`, `zero_label_spiral_index`), and `POST /v1/jepa/extract` (`~6,600 tok/s`).
  - `jepa_replay.rs` & `jepa_online.rs`: Privacy-preserving latent replay ring buffer (zero raw text!) + B3 zero-label temporal SSL fallback labels + shadow-gated online JEPA calibration (**17 Rust unit tests PASS**).
  - **Online JEPA is OFF by default (`--jepa-online-log` defaults to `false`).** Toggle live anytime via `POST /v1/jepa/online_log` `{"enabled": true|false}`, inspect via `GET /v1/jepa/replay/stats`, trigger manual shadow-gated update via `POST /v1/jepa/update_now`, or use `/dashboard` (live `Step-PRM U(t_k) / ΔU_k` sparkline, `B3` physics gauges, `LatentRewind` mode toggle, `Zero-Label SSL` counter, and 3D Atlas gold peak $t^*$ / red cliff overlay).
  - Full design docs: `docs/NEMOCHONK_ONLINE_JEPA_AND_TRAINING_PLAN.md` & `notes/nemochonk/ONLINE_JEPA_HANDOFF.md`.
- **Native SM80 Training Ops (`crates/train-ops/` + `cuda/nemochonk_kernels.cu`):**
  - Fused frozen-expert MXFP4 MoE forward (`nemochonk_mxfp4_grouped_gemm_fwd_bf16`, optional fused `clamped_relu2` outputting both `Y_act` & `H_pre` in 1 launch + zero-K-block skip) and backward (`nemochonk_mxfp4_grouped_gemm_dx_bf16`, optional fused `clamped_relu2` derivative + zero-K-block skip; all 512 routed experts frozen -> zero `dW`).
  - **CRITICAL NUMERICAL RULE:** Both training kernels MUST use **native SM80 BF16 WMMA Tensor Cores** (`__nv_bfloat16`), NOT FP16 `__half`! Real NemoChonk MXFP4 `weight_scale` bytes go down to `2^-64` and training gradients `dY` down to `1e-6`, which underflow IEEE FP16. Native BF16 WMMA delivers **`14.9×` faster per MoE layer** and **`0.99999` cosine** on real weights!
  - `crates/train-ops/src/lib.cpp` syncs PyTorch's active device & CUDA stream (`CUDAGuard` + `breadgin_set_stream`) so zero `torch.cuda.synchronize()` calls are needed across multi-GPU PP4 / `2× PP2` DDP.
  - **Portable build (PyTorch 2.11+ requires `-std=c++20` in `setup.py`):**
    ```bash
    CUDA_HOME=/usr/local/cuda-13.2 make -C cuda all CUDA_ARCH=sm_80   # or sm_120 on RTX 5090
    cd crates/train-ops && BREADGIN_CUDA_ARCH=sm_80 python setup.py build_ext --inplace
    python tools/train_ops_gradcheck.py   # Dry Test T1: 7/7 PASS (100% BF16 exact on W1/W2, 0.999999 cos)
    ```
  - **Validation gates:**
    - `CUDA_HOME=/usr/local/cuda-13.2 cargo test --release -p breadgin-engine jepa` (15/15 J1+J2 PASS)
    - `python crates/train-ops/tools/train_ops_gradcheck.py` (7/7 T1 PASS)

---

## NVIDIA Dory 2.0-4B (`dory2`), Stage 2A Multi-Family GDP Ops & Stage 2B Native Rust+CUDA `4×DP` Trainer (`feat/dory2-engine`)

Added a fourth full model family (**NVIDIA Dory 2.0-4B / `Breadory2.0-4B`**, `dory2`, 4.12B dense BF16 looped transformer `14 + 24×k + 14` = `52..124` virtual layers, GDP + Mamba-2 SSD + GQA + SwiGLU, Safetensors + GGUF v3, `4×DP1` on 4× CMP 170HX `sm_80`), **Stage 2A** multi-family Tensor-Core Chunked-WY GDP training kernels (`breadgin_train_ops`), and **Stage 2B** native Rust+CUDA `4×DP` live LoRA trainer directly inside `breadgin serve`.

### Key Files & Endpoints
- **Dory 2.0 Inference (`crates/engine/src/dory2/` + `cuda/dory2_kernels.cu` + `crates/server/src/dory2_server.rs`):**
  - `config.rs`, `gguf.rs`, `model.rs`, `pool.rs`: Auto-detects HuggingFace Safetensors and GGUF v3 (`Q4_K_M`/`Q8_0`/`BF16`/`F16`), runs `4×DP1` across 4 GPUs with `S==1` CUDA Graphs (`140.5 / 101.1 / 64.1 tok/s` on 1 GPU; **`551.8 / 398.7 / 253.8 tok/s` `4×DP1`** at `k=1/2/4`), supports per-request `"num_loops": 1..4`, `--dory2-kv-mode per_loop|shared`, opt-in `loop_draft` speculative decoding, per-loop JEPA hidden-state taps (`POST /v1/jepa/extract`), adaptive halting, and live `/dashboard` + 3D Atlas looped-core telemetry.
- **Stage 2A Multi-Family SM80/SM120 Training Ops (`cuda/gdp_train_kernels.cu` + `crates/train-ops/`):**
  - Templated `<HH, DK, DV>` Tensor-Core Chunked-WY GDP forward & backward (`nemochonk_gdp_chunked_wy_fwd_bf16`, `nemochonk_gdp_chunked_wy_bwd_bf16`) supporting **Dory 2.0** (`HH=3, DK=64, DV=32`), **NemoChonk-95B** (`HH=3, DK=128, DV=64`), **Qwen4-35B GDN** (`HH=1, DK=128, DV=128`), and `HH=2` configs.
  - **CRITICAL:** `crates/train-ops/setup.py` includes `depends=[os.path.join(CUDA_DIR, f"libbreadgin_{ARCH}.a")]` and `-std=c++20` so `breadgin_train_ops.so` always re-links when static CUDA archives change. Also check `/home/chleba/nemo-venv/lib/python*/site-packages/breadgin_train_ops.pth` points to `/home/chleba/breadgin/crates/train-ops`!
  - **Verified gains:** **`21×–36.5×`** GDP fwd+bwd; **`9.4×–9.5×`** Dory 2.0 end-to-end (`S=2048`: `1.05s / 1.60s / 2.77s` at `k=1/2/4`, `-2.4 GiB` VRAM, `70-LoRA grad_cos = 0.999701`); **`23.5×`** GDP + `12.2–14.9×` MXFP4 on NemoChonk-95B (`3.02s/trace` PP2 = `~6s/step` `2×PP2` DDP, `~9×` vs original PP4); **`10×`** Qwen4 GDN.
- **Stage 2B Shared Backward Kernels & Native Rust+CUDA `4×DP` Live Trainer (`cuda/train_bwd_kernels.cu` + `crates/engine/src/dory2/trainer.rs` + `pool.rs` + `dory2_server.rs`):**
  - `cuda/train_bwd_kernels.cu`: Shared SM80/SM120 backward kernel library (RMSNorm bwd, partial RoPE bwd, SwiGLU bwd, Conv1d+SiLU bwd, Flash GQA bwd, Mamba-2 SSD chunked bwd, Cross-Entropy + per-token weighted CE + DPO log-prob bwd, fused FP32 AdamW, bit-exact GPU LoRA merge/unmerge `breadgin_axpy_bf16`). Reusable for future NemoChonk/Qwen4 native Rust trainers.
  - `crates/engine/src/dory2/trainer.rs`: Full `rsLoRA` (`70` `attn_mlp` BF16 targets, `0.5×` recurrent-layer LR damping `L14..L37`), layer activation checkpointing across loops `k=1..4`, chunked LM-head CE, `4×DP` parallel `rft_step` (`std::thread::scope` across all 4 replicas + host-side FP32 grad all-reduce + broadcast), live weight merge/unmerge without server restart, and standard HuggingFace PEFT export (`"task_type": "CAUSAL_LM"`).
  - **Live HTTP Training Endpoints (`dory2_server.rs`):** `POST /v1/train/init_lora`, `POST /v1/train/rft_step` (RFT + optional DPO pairs + per-token weights), `POST /v1/train/save_lora`, `GET /v1/train/status`.
  - **Verified timings (`T2-RUST`, `S=2048` on 1 GPU):** **`1.13s / 1.63s / 2.67s`** at `k=1/2/4` (**`8.8×–9.8×`** faster than PyTorch baseline, `4×DP` parallel across 4 GPUs).

### Validation Gates (Dory 2.0 + Stage 2A + Stage 2B)
```bash
CUDA_HOME=/usr/local/cuda-13.2 make -C cuda all CUDA_ARCH=sm_80
cd crates/train-ops && BREADGIN_CUDA_ARCH=sm_80 python setup.py build_ext --inplace
python tools/train_ops_gradcheck.py     # Dry Test T1 (MXFP4 MoE): 7/7 PASS
python tools/gdp_train_gradcheck.py     # Dry Test T1-GDP (Dory2/NemoChonk/Qwen4): 7/7 PASS
python tools/train_bwd_gradcheck.py     # Dry Test T2-BWD (shared backward ops): 11/11 PASS
cd /home/chleba/breadgin
CUDA_HOME=/usr/local/cuda-13.2 cargo test --release -p breadgin-engine --test dory2_parity
CUDA_HOME=/usr/local/cuda-13.2 cargo test --release -p breadgin-engine jepa
CUDA_HOME=/usr/local/cuda-13.2 cargo test --release -p breadgin-engine --test dory2_stage2b_trainer -- --ignored --nocapture
```

---
Last verified: 2026-12-30 — updated with Dory 2.0-4B (`dory2`), Stage 2A multi-family GDP training ops (`breadgin_train_ops`), and Stage 2B native Rust+CUDA `4×DP` live trainer.
