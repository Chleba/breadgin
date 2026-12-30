# Dory 2.0-4B Implementation Plan — SM80 (`4× CMP 170HX`)

**Scope:** Native `breadgin` inference engine support (Safetensors + BF16 GGUF v3) + `jepa_rsi` post-training integration for **`NVIDIA-Nemotron-Labs-Dory2.0-4B`** on **this machine: 4× NVIDIA CMP 170HX (`sm_80`, 64 GiB HBM2e × 4 = 256 GiB VRAM, 1.56 TB/s/GPU, 98 SMs/GPU, PCIe Gen2 ×4, CUDA 13.2)**.

> **Deferred Note (`sm_120`):** Porting/tuning for `sm_120` (1× RTX 5090 on a separate machine, plus optional `NVFP4-GGUF` / Blackwell-specific paths) is **out of scope for now** and will be handled later on that machine. We simply keep our new SM80 CUDA kernels cleanly isolated in `cuda/dory2_kernels.cu` using standard BF16 WMMA + cuBLAS (and modest shared memory ≤ 48 KiB/block) so a future `sm_120` build will be painless when the time comes.

---

## 1. Why This Architecture Fits Our SM80 Rig Cleanly

| Property | Dory 2.0-4B | Why It's Ideal on 4× CMP 170HX (`sm_80`) |
|---|---|---|
| Parameters / BF16 footprint | **4.12B** / **8.24 GiB** (774 tensors, pure dense) | Only **12.9%** of one 64 GiB GPU → runs **4× DP1 (`dp4`)** with **~54 GiB free/GPU** and **zero PCIe Gen2 ×4 cross-GPU traffic**! |
| Quantization needed? | **None** (`Dory2.0-4B-BF16` & `Dory2.0-4B-BF16.gguf` are both pure BF16) | Zero MXFP4/INT4/K-quant kernels needed. Bit-exact BF16 weight merges in `jepa_rsi`. |
| Hidden dim (`d`) | **`3072`** | Exact match to NemoChonk-95B → reuses `breadgin`'s existing `nemochonk/jepa.rs` (`NemoChonkJepaHead`, `MoJEPA v5`, `jepa_replay.rs`, `jepa_online.rs`) **unchanged**! |
| Layer topology (`52` physical) | **14 Input** + **24 Recurrent** ($k \in \{1..4\}$ loops) + **14 Output** | Single-op Nemotron-H layers: 23 GDP + 23 ReLU² MLP + **only 6 full attention** (`5, 12, 19, 26, 33, 42`). |
| Linear attention (`23` layers) | **3-Householder Gated DeltaProduct (GDP)**: `hk=8, d_k=64` (12× → `hv=96, d_v=32`), `conv_k=4` | Same math as NemoChonk's GDP (`num_householder=3`), and `96` heads maps almost 1:1 to CMP 170HX's **98 SMs** with only `8 KiB` state/head! |
| Full attention (`6` layers) | Dense **GQA NoPE** (`24` Q / `8` KV, `hd=128`, **no RoPE**) | Simplest possible attention (no RoPE, no sparse indexer). Supports `per_loop` (up to 15 KV layers @ $k=4$) and `last_loop` (6 KV layers). |
| MLP (`23` layers) | Dense `3072 → 12288 → 3072`, `relu(x)^2` | Pure cuBLAS BF16 GEMMs + trivial `relu2` kernel (no MoE routing, no `breadgin_train_ops` needed). |
| Chat & Thinking tokens | ChatML: `<\|im_start\|>` (10), `<\|im_end\|>` (11), **`<think>` (12)**, **`</think>` (13)**, `<tool_call>` (14/15) | Direct 1-to-1 fit for `spiral_breaker` (inject `</think>` ID 13) and conditional exit upweighting (`--think-exit-min-tokens 900`). |

---

## 2. Format Strategy: Safetensors + Tier-1 GGUF v3 (`BF16/F16/F32`)

Inspection of NVIDIA's Hugging Face repos shows:
- `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` contains **only one file**: `NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf` (8.24 GB, GGUF v3, 774 tensors, 49 KV entries, pure BF16).
- `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` contains the **exact same 774 BF16 tensors** across 2 safetensors shards (8.23 GB) + `config.json`, `tokenizer.json`, `chat_template.jinja`.

**Design:**
1. **`breadgin` loads BOTH formats transparently** via a unified `TensorSource` trait:
   - `SafetensorsSource` (reuses [crates/engine/src/safetensors.rs](../crates/engine/src/safetensors.rs))
   - `GgufSource` (new `crates/engine/src/gguf.rs`, ~400 LOC): mmap GGUF v3 reader for `BF16` / `F16` / `F32` tensors, full KV metadata parsing (`dory2.*` hparams), and embedded GPT-2 BPE tokenizer reconstruction (`tokenizer.ggml.tokens` / `merges`).
   - Tensor-name & transform normalizer in `dory2/weights.rs` handles the two exact differences from `shan18/llama.cpp/conversion/dory2.py`:
     - `A_log` (safetensors) → precompute `neg_exp_a = -exp(A_log)` once at load; `ssm_a` (GGUF) is already `-exp(A_log)`.
     - `conv1d.weight`: `[11264, 1, 4]` (safetensors) vs `[4, 11264]` (GGUF) — identical contiguous `[11264, 4]` bytes.
2. **`jepa_rsi` post-training always works on `Dory2.0-4B-BF16` safetensors** (for bit-exact PyTorch `rsLoRA` + BF16 ULP merge gates), and exports the final merged checkpoint back to BF16 GGUF via `conversion/dory2.py` in ~10 seconds if desired.

---

## 3. Codebase Layout (Zero-Regression Isolation)

```
breadgin/
├── cuda/
│   ├── Makefile                    # Add DORY2_OBJ = dory2_kernels_$(ARCH_TAG).o
│   ├── breadgin_kernels.h          # Add extern "C" dory2_* declarations
│   └── dory2_kernels.cu            # NEW (~850–950 LOC): SM80 CUDA kernels for Dory 2.0
├── crates/kernels/
│   ├── build.rs                    # Add rerun-if-changed for dory2_kernels.cu
│   ├── src/lib.rs                  # Add safe Rust FFI wrappers for dory2_*
│   └── tests/dory2_parity.rs       # NEW (~450 LOC): per-kernel CPU-f64 reference parity tests
├── crates/engine/src/
│   ├── gguf.rs                     # NEW (~400 LOC): GGUF v3 mmap reader (BF16/F16/F32 + KV + BPE)
│   ├── tensor_source.rs            # NEW (~100 LOC): unified TensorSource trait (Safetensors | Gguf)
│   ├── dory2/
│   │   ├── mod.rs                  # Module exports + 52-layer canonical pattern check
│   │   ├── config.rs               # (~250 LOC) Dory2Config from config.json OR GGUF KV
│   │   ├── weights.rs              # (~450 LOC) Name map, GPU load, fused in_proj/qkv_proj, 14-row cond tables
│   │   ├── chat.rs                 # (~250 LOC) Exact Dory 2.0 ChatML renderer (<think>=12, </think>=13, effort)
│   │   ├── cpu_oracle.rs           # (~450 LOC) Exact f32 CPU reference forward (k=1..4, per_loop & last_loop)
│   │   ├── model.rs                # (~1,100 LOC) Single-GPU SM80 forward, KV/GDP state, JEPA taps, prefill/decode
│   │   ├── lora.rs                 # (~300 LOC) BF16 weight-space PEFT LoRA load/merge/hot-swap (attn+mlp+opt)
│   │   └── pool.rs                 # (~450 LOC) 4x DP1 (dp4) replica pool + existing JEPA v3 runtime hookup
│   └── models/mod.rs               # Detect model_type=="dory2" (config.json) OR arch=="dory2" (.gguf)
└── crates/server/src/
    └── main.rs                     # Wire Dory2Pool into serve/generate/bench + --dory2-loops / num_loops

jepa_rsi_llm_private/
└── jepa_rsi/
    ├── dory2_loader.py             # NEW (~450 LOC): Pure PyTorch Dory 2.0 + LoRA + detached (z_mid, z_fin) hooks
    ├── stage0_5_dory2_jepa_rft.py  # NEW (~450 LOC): 4x DDP RFT + B1 Step-PRM + B2 DPO + B4 Dual-Probe + multi-k KL
    └── merge_dory2_safetensors.py  # NEW (~150 LOC): Bit-exact 2-shard BF16 merge + optional GGUF export helper
```

---

## 4. SM80 CUDA Kernel Design (`cuda/dory2_kernels.cu`)

### Reused Directly (Zero New Code)
- `breadgin_rmsnorm_bf16` (layer RMSNorm, `entry_norm`, `norm_f`, `eps=1e-5`)
- `nemochonk_rmsnorm_gated_mamba2_bf16` (GDP post-gate group RMSNorm: `num_heads=8, head_dim=384, eps=1e-5`)
- `cublasGemmEx` BF16→BF16 (`CUBLAS_COMPUTE_32F`) for all linear layers, with load-time weight fusions:
  - GDP `in_proj`: fuse `z[3072], v[9216], k[1536], q[512], b[288], a[96]` → **1 GEMM `[14720, 3072]`** (6× fewer launches)
  - GQA `qkv_proj`: fuse `q[3072], k[1024], v[1024]` → **1 GEMM `[5120, 3072]`** (3× fewer launches)
  - Precompute all 14 conditioning rows (`k ∈ {1..4}`, each loop + output block) once at weight load time
- Existing GPU sampler & `nemochonk/jepa.rs` FP32 head (`in_dim = 3072`).

### New Kernels in `cuda/dory2_kernels.cu`
1. **`dory2_gdp_gates_f32`**: `g[S, 96] = neg_exp_a[h] * softplus(a_raw + dt_bias)`, `beta[S, 96, 3] = sigmoid(b_raw)`.
2. **`dory2_causal_conv1d_silu_k4_bf16`**: Channel-general `C = 11264` causal 4-tap depthwise conv + SiLU (`S==1` in-place state shift + `S>1` prefill).
3. **`dory2_gdp_l2norm_split_bf16`**: Splits conv output `[S, 11264]` into `v[S, 3, 96, 32]`, L2-normed `k[S, 3, 8, 64]`, and L2-normed + `1/sqrt(64)`-scaled `q[S, 8, 64]`. No 12× head materialization in memory — GDP kernels index `hk = hv / 12` directly!
4. **`dory2_gdp_recurrent_dk64_dv32_bf16`** (Decode + tail):
   - Grid `dim3(96)`, Block `128` threads (4 warps) → maps 96 blocks directly across CMP 170HX's **98 SMs**.
   - Each thread holds **16 FP32 state elements** (`32×64 / 128`) in registers; executes all 3 Householder updates + `o = S @ q` in registers with 1 read & 1 write of the `8 KiB` state per head (~100% HBM2e bandwidth).
5. **`dory2_gdp_wy_prep_dk64_dv32` + `dory2_gdp_wy_scan_dk64_dv32`** (Prefill):
   - Chunk `C = 16` real tokens → `M = 48` virtual sub-steps (exact multiple of 16 for SM80 BF16 WMMA `16×16×16`).
   - `wy_prep` (`grid(96, n_chunks)`, 128 threads, ~29 KiB SMEM): builds `48×48` WY triangular inverse $T=(I+A)^{-1}$ + `W[48,64]`, `U[48,32]`.
   - `wy_scan` (`grid(96)`, 128 threads, ~31 KiB SMEM): holds entire `s_S_f32[32][64]` (`8 KiB`) in **one block per head**, scans chunks via BF16 WMMA.
6. **`dory2_gqa_nope_prefill_bf16` + `dory2_gqa_nope_decode_bf16`** (6 physical layers):
   - `24` Q / `8` KV heads, `head_dim = 128`, scale `1/sqrt(128)`, **NoPE**.
   - Prefill: tiled causal FlashAttention-2 with BF16 WMMA (`Br=32, Bc=32`, ~28 KiB SMEM).
   - Decode: Split-K warp-per-head online softmax (`24 × n_splits` blocks saturates all 98 SMs even at `B=1`), supports `per_loop` (15 caches @ $k=4$) and `last_loop` (6 caches).
7. **Loop Recurrence & MLP Elementwise Kernels (~150 LOC):**
   - `dory2_relu2_bf16` (`max(x, 0)^2`)
   - `dory2_rmsnorm_film_bf16` (`RMSNorm(x, w) * scale + shift`)
   - `dory2_residual_gate_add_bf16` (`residual + x * gate`)
   - `dory2_seam_entry_bf16` (`RMSNorm(state + h_in) * entry_scale + entry_shift + input_mix * h_in`)
   - `dory2_state_update_exit_bf16` (fused `state_update` + `exit_gate` blend)
   - `dory2_vec_mul_bf16` (`adapter_gate[256]` scaling between `down_proj` and `up_proj`)

---

## 5. Step-by-Step Implementation Plan, Verification Gates & Effort Estimates

### Step 0 — Branch Setup & Untouched Base Checkpoints (~0.5 hour)
- Create isolated branches: `feat/dory2-engine` (in `/home/chleba/breadgin`) and `feat/dory2-jepa-rsi` (in `/home/chleba/jepa_rsi_llm_private`).
- Download both official read-only base checkpoints:
  - `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` (8.23 GB safetensors)
  - `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` (`NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf`, 8.24 GB)

### Step 1 — Unified `TensorSource` + GGUF v3 Reader + `dory2` CPU Foundations (~0.5–1 day | ~1,750 LOC Rust)
- Implement `crates/engine/src/gguf.rs`, `tensor_source.rs`, and `crates/engine/src/dory2/{mod,config,weights,chat,cpu_oracle}.rs`.
- **Verification Gate G0 (CPU-only):**
  - `cargo test --release -p breadgin-engine gguf` (synthetic GGUF v3 round-trip + KV parsing + alignment).
  - `cargo test --release -p breadgin-engine dory2` (config validation, 14-row conditioning table math, ChatML rendering parity against `chat_template.jinja`, CPU oracle synthetic forward at $k=1..4$).
  - **Real-checkpoint Dual-Format Identity Test:** Load all 774 tensors from `Dory2.0-4B-BF16` (safetensors) AND `Dory2.0-4B-BF16.gguf` (GGUF) and assert **bit-for-bit identical normalized tensors** (`max_abs_diff == 0.0` on all BF16 weights, `< 1e-6` on `neg_exp_a` F32).

### Step 2 — SM80 CUDA Kernels & Kernel Parity Suite (~1–1.5 days | ~900 LOC CUDA + ~450 LOC tests)
- Write `cuda/dory2_kernels.cu`, wire into `cuda/Makefile`, `cuda/breadgin_kernels.h`, `crates/kernels/build.rs`, `crates/kernels/src/lib.rs`.
- Write `crates/kernels/tests/dory2_parity.rs` testing every single kernel against an f64/f32 CPU reference on realistic Dory 2.0 shapes.
- **Verification Gate G1 (SM80 Kernel Parity):**
  - `CUDA_HOME=/usr/local/cuda-13.2 CUDA_ARCH=sm_80 make -C cuda all` (passes `cuobjdump` native `sm_80.cubin` check).
  - `CUDA_HOME=/usr/local/cuda-13.2 cargo test --release -p breadgin-kernels dory2`:
    - Every kernel: `max_abs < 2e-2` (BF16), `cos > 0.9999`.
    - `dory2_gdp_wy` prefill (`S=1..256`) vs step-by-step `dory2_gdp_recurrent_dk64_dv32_bf16` decode: `max_abs < 5e-3`.
    - `dory2_gqa_nope_prefill` vs naive causal attention + `decode` split-K vs serial: `max_abs < 5e-3`.

### Step 3 — Single-GPU `Dory2Model` + PyTorch Reference Loader + Logit Parity (~1 day | ~1,100 LOC Rust + ~450 LOC Python)
- Implement `crates/engine/src/dory2/model.rs` (load fused weights onto GPU, allocate GDP + KV caches, prefill + decode loop for $k \in \{1..4\}$, `per_loop` & `last_loop` modes, detached `(z_mid, z_fin)` capture).
- Implement `jepa_rsi/dory2_loader.py` (~450 LOC pure PyTorch reference loader in `jepa_rsi_llm_private`, reusing `gdp_chunked_wy` with `hk=8 → hv=96` repeat-interleave).
- **Verification Gate G2 (End-to-End Logit Parity):**
  - Compare `breadgin` GPU forward vs PyTorch `dory2_loader.py` on real `Dory2.0-4B-BF16` weights at **$k = 1, 2, 3, 4$** in both `per_loop` and `last_loop` modes:
    - Logit `max_abs < 2e-2`, `cos > 0.9999`, identical top-1 greedy 64-token continuation.
  - Assert **exact identical generation** when `breadgin` loads **Safetensors** vs **BF16 GGUF**.
  - Sanity-check against `shan18/llama.cpp@nemotron-academia` or `fladhak/vllm` on 1–2 prompts to confirm 100% upstream fidelity.

### Step 4 — `4× DP1` Pool + Server + Native JEPA v3 + BF16 LoRA Hot-Swap (~1 day | ~900 LOC Rust)
- Implement `dory2/pool.rs` (`4× DP1` across GPUs `0..3` on this machine, `auto` → `dp4`) and `dory2/lora.rs` (PEFT BF16 LoRA weight-space merge/hot-swap across `attn` + `mlp` + optional `gdp`/`loop_cond`).
- Wire `Dory2Pool` into `crates/server/src/main.rs` (`serve`, `generate`, `bench`), exposing:
  - CLI flags `--dory2-loops 2` (default 2, range `1..=4`) and `--dory2-kv-mode per_loop|last_loop`.
  - Per-request `num_loops` override in `/v1/chat/completions` & `/v1/completions`.
  - Existing native JEPA v3 endpoints: `POST /v1/jepa/extract` (tapping `z_mid = state_k[3072]` & `z_fin = norm_f[3072]`), `spiral_breaker` (injecting `</think>` ID 13), `latent_rewind` (`B2` bit-exact rollback via `prefill_only`), `guarded_bo2`, and `POST /v1/lora/load`.
- **Verification Gate G3 (Server & Throughput):**
  - `breadgin serve --model-dir ...` on 4× CMP 170HX (`dp4`) passes concurrent multi-request stress test, `/v1/jepa/extract`, `/v1/lora/load` round-trip, and `cargo test --release -p breadgin-engine dory2`.
  - Record SM80 benchmark numbers (single-stream & batched tok/s at $k=1, 2, 4$, expected ~95–120 tok/s/GPU at $k=2$ single-stream and ~1,800–2,600 tok/s batched across 4 GPUs).

### Step 5 — `jepa_rsi` Post-Training Integration & Mandatory Dry Tests (`4× DDP`) (~1–1.5 days | ~600 LOC Python)
- Implement `jepa_rsi/stage0_5_dory2_jepa_rft.py` (`torchrun --standalone --nproc_per_node=4`, pure **4× DDP**, zero PP splitting needed!) + `merge_dory2_safetensors.py` + harvest/eval adapters.
- **Model-Specific `jepa_rsi` Configuration (calibrated for Looped Architecture):**
  - **Target LoRA Subspace:** `attn + mlp` (**70 BF16 matrices**: 24 full-attention `q/k/v/o` + 46 dense MLP `up/down`), `rsLoRA(r=16..32, alpha=32..64)`. Avoid attention-only (24 matrices is too narrow).
  - **Recurrent-Block Amplification Guard:** Measure `true_eval_KL` at **both $k=2$ and $k=4$** (optionally apply `0.5×` LR scale on recurrent layers `14..37` if Dry Test B shows disproportionate $k=4$ KL growth).
  - **Thinking & Multi-Turn Parity:** `--think-exit-weight 2.5 --think-exit-min-tokens 900` on `</think>` ID `13`; test `truncate_history_thinking=False` vs `True` on `TB21-Eval-24` before harvesting multi-turn agentic traces.
  - **GDP Training Speed:** Per-layer GDP gradient checkpointing in `dory2_loader.py` (fits 55 GiB/GPU easily even at `S=3840, k=4`); optionally plug in `flash-linear-attention` (`fla`) Triton backward if installed in `/home/chleba/nemo-venv`.
- **Verification Gate G4 (Dry Tests A & B + Baseline):**
  - Analytical BF16 ULP **Dry Test A** (`bf16_changed >= 75%`, `rel_dW ∈ [0.4%, 8.0%]`).
  - 10-step Micro-GPU **Dry Test B** (`Step-0 TRUE eval()-vs-eval() KL == 0.000000`, `true_eval_KL ∈ [0.015, 0.045]` at both $k=2$ and $k=4$, non-zero grads across input/recurrent/output blocks).
  - Baseline eval of untouched `Dory2.0-4B-BF16` on Matilda-24 + TB21-Eval-24 at $k=2$ and $k=4$.
  - Confirm post-training merge round-trip: `rsLoRA` → bit-exact 2-shard BF16 safetensors (`max_abs_diff = 0.0`) → optional `conversion/dory2.py` BF16 GGUF export → loads back cleanly in `breadgin`!

### Step 6 (Optional Fast Follow-Up) — Native `loop_draft` Self-Speculative Decoding (~1 day)
- Draft $K=3$ tokens at $k=1$ loop, verify in one batched pass at $k=2..4$ using `breadgin`'s existing stochastic rejection sampling + speculative GDP state commit (`1.5–2×` decode speedup at $k=2..4$, 100% lossless).

---

## 6. Total Effort Summary (SM80 Machine Only)

| Milestone | Deliverable | Est. Code | Est. Effort |
|---|---|---|---|
| **Step 0** | Branches + download BF16 safetensors & BF16 GGUF | — | **~0.5 hr** |
| **Step 1** | `gguf.rs` + `tensor_source.rs` + `dory2` CPU foundations + Gate G0 | ~1,750 LOC Rust | **0.5–1 day** |
| **Step 2** | `cuda/dory2_kernels.cu` + FFI + Gate G1 kernel parity | ~900 LOC CUDA + ~450 LOC Rust | **1–1.5 days** |
| **Step 3** | `dory2/model.rs` + `dory2_loader.py` + Gate G2 logit parity (`k=1..4`) | ~1,100 LOC Rust + ~450 LOC Py | **1 day** |
| **Step 4** | `4× DP1` pool + server + native JEPA v3 + LoRA + Gate G3 | ~900 LOC Rust | **1 day** |
| **Step 5** | `jepa_rsi` 4× DDP trainer + Dry Tests A/B + baseline evals (Gate G4) | ~600 LOC Python | **1–1.5 days** |
| **Total (Steps 0–5)** | **Full SM80 `breadgin` (Safetensors + BF16 GGUF + DP4 + JEPA v3) + `jepa_rsi` ready to train** | **~4,200 Rust / ~900 CUDA / ~1,050 Py** | **~4.5–6 days** |
| **Step 6 (Optional)** | `loop_draft` self-speculative decoding ($k=1 \to k=2..4$) | ~400 LOC Rust + ~250 LOC CUDA | **+1 day** |

*(For scale: this is roughly **1/4 the code volume** of the NemoChonk-95B port because Dory 2.0 is dense BF16, single-GPU per replica, has no MoE/MXFP4/PP2/DSA/ViT, and directly reuses `breadgin`'s existing `d=3072` JEPA v3 stack.)*
