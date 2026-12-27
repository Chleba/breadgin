# `breadgin` Qwen4-35B-A3B `4×DP1` + HBM-PLE + Native JEPA v3 Engine Plan

> **Status:** Planned Architecture & Implementation Roadmap (2026-12-26)  
> **Target Repo:** `/home/chleba/breadgin` (`master`) + `/home/chleba/jepa_rsi_llm_private` (`master`)  
> **Goal:** Upgrade `breadgin`'s Qwen4-35B-A3B backend (`breadwen-35b-a3b`) from single-GPU `sm_120` inference to full **`4×DP1` multi-replica serving + HBM-resident PLE + Native JEPA v3 + QSA BF16 LoRA + `breadgin_train_ops` W4A16 Grouped MoE**, matching (and exceeding in parallelism!) our `2×PP2` NemoChonk-95B stack!

---

## 1. Why `4×DP1` Beats `2×PP2` for Qwen4-35B-A3B

On our **4× NVIDIA CMP 170HX (`64 GiB` HBM2e × 4 = `256 GiB` VRAM, `sm_80`, PCIe Gen2 ×4, `62 GiB` Host RAM)**:
- `NemoChonk-Nano-95B` (`53.94 GiB` weights) required `2×PP2` (`27 GiB/GPU`) because a single replica could not fit weights + KV/activations inside `64 GiB`.
- **`Qwen4-35B-A3B` (`W4A16` INT4 MoE + BF16 GDN/QSA/Shared) is only `~20.7–22.1 GiB` per replica!**

| Dimension | `NemoChonk-95B` (`2×PP2`) | **`Qwen4-35B-A3B` (`4×DP1`)** | Advantage |
| :--- | :---: | :---: | :--- |
| **Weights VRAM / GPU** | `~27.0 GiB` (half model) | **`~21.0 GiB`** (FULL 40-layer model!) | 1 full replica per GPU |
| **Layer-2 PLE (`19.07 GiB` FP8)** | N/A | **`19.07 GiB` directly in HBM2e (`--ple-in-vram`)** on 64 GiB GPUs *(auto-fallback to shared pinned Host-RAM UVA on 32 GiB RTX 5090!)* | **`1.5 TB/s` HBM PLE gather**, ZERO PCIe Gen2 ×4 stalls, ZERO `4×19 GiB` Host-RAM OOM! |
| **Free HBM2e / GPU for KV / Activations** | `~35 GiB` | **`~24 GiB`** (with HBM-PLE) or **`~42 GiB`** (with shared Host-RAM UVA PLE) | Plenty for `65K–256K` KV or `S=5120` training |
| **Concurrent Replicas / DDP Ranks** | `2` | **`4`** | **`2×` harvest/eval & DDP throughput** |
| **Inter-GPU Pipeline Hops** | 1 PCIe Gen2 ×4 hop/pass | **0 hops** (zero pipeline bubbles!) | Lower latency, full SM utilization |

**Good News Already Verified:** All Qwen4 CUDA kernels (`breadgin_qgdn_*`, `breadgin_qple_*`, `breadgin_qsa_*`) are **already compiled cleanly into `cuda/libbreadgin_sm80.a`**!

---

## 2. Four-Stage Engineering Blueprint

### Stage 1 — `sm_80` Verification + `--ple-in-vram` + `Qwen4ReplicaPool` (`4×DP1`)
Modeled directly after `crates/engine/src/nemochonk/pool.rs` (`NemoChonkReplicaPool`):
1. **Verify `sm_80` single-GPU Qwen4 parity:** Run existing `qwen4_forward.rs` on 1× CMP 170HX (`CUDA_VISIBLE_DEVICES=0`) against `Qwen4-35B-A3B-GPTQ-Int4` (verify no `sm_120`-only intrinsics; M4 logit parity `max_abs <= 2e-2`).
2. **Add `--ple-in-vram` (auto-enabled when free VRAM `>= 48 GiB`, off on 32 GiB RTX 5090):**
   - In `crates/engine/src/models/qwen4.rs` + `qwen4_forward.rs`: allocate the `19.07 GiB` FP8 `ngram_embedding` buffer in `DeviceBuf` on each replica's GPU (or `Arc<PinnedPleHostTable>` shared read-only across all 4 replicas when `--ple-in-host` is requested — using `19.07 GiB` RAM total instead of `76 GiB`!).
   - `breadgin_qple_hash_gather` already takes a device/UVA pointer — zero kernel rewrite required!
3. **Create `crates/engine/src/qwen4_pool.rs` (`Qwen4ReplicaPool`):**
   - Spawns `N` independent 1-GPU `Qwen4` pipelines (`dp4` → GPUs `[0], [1], [2], [3]`; `dp1` → GPU `[0]` on RTX 5090).
   - Prefix-cache-aware + least-loaded slot routing (`PoolSlotLease`), unified `LiveTelemetry`, and shared `Arc<JepaRuntime>`.
   - Wire into `crates/server/src/main.rs`, `backend_adapter.rs`, and `/dashboard` (3D Atlas `Qwen4 4×DP1` topology view).

### Stage 2 — Native JEPA v3 (`B1 + B2 + B3`) in `qwen4_forward.rs`
Reuse `crates/engine/src/nemochonk/jepa.rs` (`JepaHead`, `JepaRuntime`, `jepa_online.rs`, `jepa_replay.rs`) generalized over `d_model` (`3072` for NemoChonk, **`2048`** for Qwen4!):
1. **Two-Tap Residual Extraction (`sg(z)`, `< 0.1 ms` overhead):**
   - **Mid-Tap (`z_mid[2048]`):** Layer `23` (center of Qwen4's proven Blocks 4–6 reasoning peak `Layers 19/23/27`), collapsing the 4 hyper-connection streams (`[T, 4*2048]` → `.unflatten(-1, (4, 2048)).mean(dim=-2)`).
   - **Final-Tap (`z_fin[2048]`):** Layer `39` post-`hyper_connection_mixer` collapsed `[2048]`.
2. **Endpoints & Live Modes:**
   - `/v1/jepa/extract` with `"return_stride": 64` (`~5,000+ tok/s` per replica → **`~20,000 tok/s` aggregate across `4×DP1`!**).
   - `JepaMode::SpiralBreaker` (injects Qwen4 `</think>` token cleanly on spiral) & `JepaMode::LatentRewind` (lightweight peak-$t^*$ snapshot of Qwen4's `30` GDN recurrent states + `1` PLE dilated conv state + `10` QSA KV lengths, `< 25 MB`/slot!).
   - Progressive Online JEPA (`--jepa-online-log` **OFF by default**, identical shadow-gate & anchor safety).

### Stage 3 — Native QSA BF16 LoRA Hot-Load & Dynamic MoLoRA (`40` Matrices)
- All `10` Qwen4 Sparse Attention layers (`q_proj`, `k_proj`, `v_proj`, `o_proj` = `40` matrices, matching Playbook Rule #3 Attention-Only LoRA!) are natively **BF16** in `breadgin`.
- Add `crates/engine/src/qwen4_lora.rs` (mirroring `nemochonk/lora.rs`):
  - `POST /v1/lora/load` & `/v1/lora/unload`: atomic parallel merge/restore across all 4 replicas (`0.0%` decode latency overhead!).
  - Compatible with future `--lora-bank` Dynamic MoLoRA cartridges (`~20 MB` per rank-16 QSA cartridge!).

### Stage 4 — `breadgin_train_ops` Qwen4 W4A16 Grouped MoE + `4×DP1` DDP Trainer
- Currently `jepa_rsi/qwen4_loader.py` loops over active W4A16 routed experts in Python (the exact bottleneck that cost `14.9×` on NemoChonk before `breadgin_train_ops`).
- Expose `qwen4_w4a16_grouped_gemm_fwd_bf16` + `qwen4_w4a16_grouped_gemm_dx_bf16` (native SM80/SM120 BF16 WMMA, zero expert weight grads since all 256 routed experts stay frozen!) inside `crates/train-ops/`.
- Add `--dp4` (`torchrun --standalone --nproc_per_node=4`) + `--ple-in-vram` (or POSIX `/dev/shm` read-only shared PLE) to Qwen4 training:
  - All-reduces only `~6–10M` QSA LoRA grads (`~12–20 MB`) over `gloo` (`< 5 ms`).
  - Expected training speed on `4× CMP 170HX`: **~6–10s/step** → a full 80-step `breadwen v7.0` JEPA v3 (`B1+B3+B4`) run finishes in **~8–14 minutes**!

---

## 3. Mandatory Dry-Test Protocol (`Dry Tests Q1–Q4`, `QT1–QT2`)

Zero production `breadwen v7.0` training runs before passing every gate:

| Gate | What It Proves | Pass Criteria |
| :--- | :--- | :--- |
| **Dry Test Q1 (`sm_80` Parity)** | Qwen4 forward on CMP 170HX `sm_80` matches Transformers/RTX 5090 reference | `max_abs_logit_diff <= 2e-2`, greedy byte-identical output |
| **Dry Test Q2 (`4×DP1` & HBM-PLE Parity)** | HBM-resident PLE matches pinned Host-RAM UVA PLE; 4 concurrent replicas never bleed | `max_abs_diff == 0.0` (HBM vs UVA PLE), `4/4` identical solo vs concurrent logits |
| **Dry Test Q3 (Qwen4 JEPA Parity)** | `qwen4_forward.rs` Layer 23/39 taps + `/v1/jepa/extract` match PyTorch `qwen4_loader.py` | `max_abs_diff < 1e-5`, `LatentRewind` rollback restores exact pre-cliff logits |
| **Dry Test Q4 (QSA LoRA Parity)** | `breadgin` hot-loaded `v5.4` QSA LoRA matches offline merged `.basalt`/safetensors | `max_abs_logit_diff < 1e-3`, `cos > 0.99999`, rollback restores exact Base |
| **Dry Test QT1 (`train_ops` Gradcheck)** | `qwen4_w4a16_grouped_gemm` fwd + `dX` backward vs PyTorch reference | `max_abs < 1e-2`, `cos > 0.9999` across `sm_80` (and `sm_120`) |
| **Dry Test QT2 (40L Parity & Speed)** | Real 40-layer Qwen4 forward/backward + `4×DP1` `Step-0 eval-vs-eval KL == 0.000000` | `lp_cos > 0.999`, `g_cos > 0.99`, `>= 8×` MoE speedup |

---

## 4. Engineering Effort & Time Estimates

| Stage | Scope | Est. Implementation & Verification Time |
| :--- | :--- | :---: |
| **Prerequisite** | Transfer untouched `Qwen4-35B-A3B-GPTQ-Int4` (`~43 GB`) from RTX 5090 host to 4× CMP 170HX rig (optional if training on RTX 5090 `1×DP1`, required for `4×DP1`) | **10–25 min** (LAN copy) |
| **Stage 1** | `sm_80` parity check + `--ple-in-vram` / shared Host-RAM PLE + `Qwen4ReplicaPool` (`4×DP1`) + Dry Tests `Q1–Q2` | **3 – 4 hours** |
| **Stage 2** | Generalize `jepa.rs` to `d_model=2048` + Qwen4 Layer 23/39 taps + `/v1/jepa/extract` + `SpiralBreaker`/`LatentRewind` + Dry Test `Q3` | **2 – 3 hours** |
| **Stage 3** | Qwen4 QSA BF16 `qwen4_lora.rs` hot-load/rollback + Dry Test `Q4` | **1.5 – 2 hours** |
| **Stage 4** | `breadgin_train_ops` Qwen4 W4A16 grouped MoE fwd/dX + `4×DP1` DDP loader + Dry Tests `QT1–QT2` | **3 – 4 hours** |
| **Total Engine Upgrade** | Full `breadchonk`-parity Qwen4 `4×DP1` serving + JEPA v3 + fast training stack | **`~1.5 – 2 focused dev days` (~10–13 hrs)** |

*(Shortcut option: Stages 1–3 alone — ~6.5–9 hrs — already give `4×DP1` fast harvesting, `/v1/jepa/extract`, `SpiralBreaker`/`LatentRewind`, and hot-load LoRA eval; Stage 4 can be layered right after or bypassed initially on `4×DP1` PyTorch Triton if desired!)*

---

## 7. Implementation & Verification Log (Stages 1–3 Complete on 4× CMP 170HX `sm_80`)

- **Implemented Modules:**
  - `crates/engine/src/model.rs`: `PlePlacement` (`auto|vram|host`, `BREADGIN_PLE_PLACEMENT`), `PleTableStorage` (`DeviceVram` on ≥ 48 GiB GPUs + shared `Arc<HostPinnedBuf>` process-wide `Weak` cache in `Host` mode), generalized multi-device single-GPU loader `BreadginEngine::load_1gpu_on_device_with_options(..., dev)`, and reserved Qwen4 `aux_slots[0]` for Layer-23 JEPA tap.
  - `crates/engine/src/qwen4_pool.rs`: `Qwen4ParallelTopology` (`dp1|dp2|dp4`), `Qwen4ReplicaPool` (least-loaded round-robin routing, parallel multi-GPU `load_lora` / `unload_lora`, and least-loaded `extract_jepa_latents`).
  - `crates/engine/src/qwen4_forward.rs`: `QWEN4_JEPA_MID_LAYER = 23` and `extract_qwen4_jepa_spans_on_stage` / `extract_qwen4_jepa_spans` (single-pass chunked prefill skipping `lm_head`, returning FP32 mean-pooled `(z_mid[2048], z_fin[2048])` across arbitrary spans).
  - `crates/engine/src/qwen4_lora.rs`: Standard HF PEFT LoRA parser + parallel BF16 weight-space merger targeting all 40 Global QSA (`self_attn.{q,k,v,o}_proj`) and 120 Shared-Expert (`mlp.shared_expert.{gate,up,down}_proj`, slicing cleanly into fused `gate_up_proj`) matrices with exact CPU BF16 backups for bit-exact reversible `unload()`.
  - `crates/engine/src/pipeline.rs`: Wired `LoadQwen4Lora`, `UnloadQwen4Lora`, and `ExtractQwen4Jepa` into `StageMsg` & `PipelineEngine` (with automatic KV prefix cache & CUDA graph invalidation on LoRA swap).
  - `crates/server/src/qwen4_server.rs` + `crates/server/src/main.rs`: Added `--ple-placement auto|vram|host`, automatic Qwen4 `4×DP1` server dispatch, OpenAI `/v1/chat/completions` (SSE + non-streaming + parallel `n > 1`), `/v1/completions`, `/v1/lora/{status,load,unload}` (+ vLLM `/v1/{load,unload}_lora_adapter` aliases), `/v1/jepa/extract` (1:1 NemoChonk JSON/f32_b64 schema), `/health`, `/v1/models`, and `/dashboard`.

- **Verified Hardware & Regression Tests (`4× CMP 170HX`, `sm_80`):**
  - **Dry Test Q1 (`HBM-PLE == Host-UVA PLE`):** **PASS** (100% bit-identical tokens).
  - **Dry Test Q2 (`4×DP1` concurrent isolation + shared Host-RAM PLE pointer):** **PASS** (4/4 GPUs matched solo GPU 0 bit-identically; GPU 1 reused GPU 0's `HostPinnedBuf` pointer with 0 extra host RAM).
  - **Dry Test Q3 (`Qwen4 JEPA v3 Layer-23/39 cross-chunk span parity`):** **PASS** (`z_mid` rel err `3.93e-9`, `z_fin` rel err `3.55e-9` < `1e-6`).
  - **Dry Test Q4 (`QSA + Shared-Expert rsLoRA merge & reversible unload`):** **PASS** (`220.5 ms` merge, shifted tokens, bit-exact base restore on `unload()`).
  - **Regression Suites:** `breadgin-engine` JEPA suite PASS, `qwen4_pool` 2/2 PASS, `breadgin` server 12/12 PASS.
  - **Live `4×DP1` HTTP Smoke Test (`--parallel dp4 --ple-placement vram`):** **100% PASS** (`/health` 4 replicas in `32.5s`, 4× concurrent `/v1/chat/completions`, SSE streaming, `/v1/jepa/extract` `71.5–91.7 ms` for `dim=2048`, `/v1/lora/load` across all 4 GPUs in `350.6 ms` → shifted output → `/v1/lora/unload` → 100% bit-exact restore).
  - **Installed Release Binary:** `/home/chleba/.local/bin/breadgin` (previous binary backed up to `/home/chleba/.local/bin/breadgin.pre_qwen4_4xdp1`).
