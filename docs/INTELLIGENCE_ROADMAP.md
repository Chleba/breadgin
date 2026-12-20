# GLM-5.3-Flash Intelligence Upgrade Roadmap (`breadgin`)

This document records the concrete architecture, hardware budgets, and implementation plans for pushing local **GLM-5.3-Flash (320B MoE / 18B active)** coding intelligence further on a **4× NVIDIA CMP 170HX (256 GiB total HBM2e, `sm_80`, PCIe Gen2 ×4, P2P disabled)** rig once additional disk space (`>= 60–80 GiB` free) is available.

---

## Status Summary

| Upgrade | Status | Expected Impact | Disk Needed |
|---|---|---|---|
| **1. Higher Adaptive Thinking Budgets + Always-On Spiral Guard** | **Implemented** | `+5–15%` on Hard competitive/math coding | `0 GiB` |
| **2. Execution-in-the-Loop Verifier (`glm-5.3-flash-verify` & `/v1/code/verify`)** | **Implemented** | `+10–25%` on verifiable Python/Rust coding | `0 GiB` |
| **3. QLoRA + RLVR (GRPO) Coding Post-Training + Native LoRA Loader** | **Planned (awaiting disk space)** | `+8–18%` on target stack (Rust/Python/agentic workflows) | `~60–80 GiB` |
| **4. Mixed W8A16 Precision for Sensitive Layers (using ~78 GiB free HBM)** | **Planned** | Reduced quant drift on long-chain math/logic | `~20–40 GiB` (temp) |
| **5. Continual DFlash2 Drafter Fine-Tuning on On-Policy W4A16 Traces** | **Planned** | `+25–40%` decode speed (unlocks deeper test-time compute) | `~15–25 GiB` |

---

## 1. QLoRA + RLVR (GRPO) Coding Post-Training (Once Disk Space Is Freed)

### Why QLoRA + RLVR Works Especially Well on GLM-5.3-Flash
- **GLM-5.3-Flash** has 320B total parameters but only **~18B active parameters per token** (`KDA`/`DSA` attention + shared expert + top-8 routed experts out of 288).
- Full fine-tuning is unnecessary and infeasible over PCIe Gen2 ×4 without P2P. Instead, **rank-16 / rank-32 LoRA adapters** on the dense active projections + shared expert + MoE router capture almost all domain & reasoning gains with **< 0.6 GiB of trainable BF16 weights** and minimal cross-GPU gradient traffic!
- Even better than plain SFT: **RLVR (Reinforcement Learning with Verifiable Rewards via GRPO)** uses real compiler & test-suite execution (`cargo check`, `cargo test`, `pytest`, LiveCodeBench/SWE-style sandboxes) as the reward signal — rewarding trajectories that actually compile, pass hidden tests, and finish cleanly without tool loops!

### Disk Space & Hardware Budget
Before starting training, free **`>= 60–80 GiB`** on the storage volume (currently `~23 GiB` free):
- `~15–25 GiB`: Training environment (PyTorch CUDA 12.x/13.x, `peft`/`bitsandbytes` or custom Triton W4A16 backward, `datasets`)
- `~10–20 GiB`: Coding SFT + verifiable RLVR problem/test datasets & on-policy rollouts
- `~15–30 GiB`: Adapter checkpoints (`rank=32` BF16 adapters are `~400–800 MiB` each; AdamW optimizer states + activation checkpoints during training)

**VRAM Budget on 4× 64 GiB CMP 170HX (`256 GiB` total HBM2e):**
- Frozen W4A16 base model: **`~178 GiB`** across 4 GPUs (~`44.5 GiB`/GPU)
- Remaining free HBM2e: **`~78 GiB`** (~`19.5 GiB`/GPU) — plenty of room for:
  - Rank-32 BF16 LoRA weights + AdamW FP32 moments (`< 3.5 GiB` total, `< 1 GiB`/GPU!)
  - Gradient checkpointing + micro-batch `B=1–2` activations (`~6–10 GiB`/GPU)
  - Zero weight offloading required!

### Recommended LoRA Target Modules for GLM-5.3-Flash
Do **NOT** put LoRA on all 288 routed experts initially (huge parameter count, sparse gradients, poor sample efficiency). Target the **100%-active dense backbone**:
1. **Attention / Hybrid Recurrence Projections (all 45 layers):**
   - KDA layers (30 layers): `q_proj`, `k_proj`, `v_proj`, `g_proj`, `o_proj` (and decay/beta projections if helpful)
   - DSA / MLA layers (15 layers): `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj`
2. **Dense Shared Expert MLP (layers 3..45) & Dense MLP (layers 0..2):**
   - `gate_proj`, `up_proj`, `down_proj` (captures general coding knowledge & syntax across every token!)
3. **MoE Router (`mlp.gate`):**
   - Updating the tiny `[288, H]` router linear layer (full rank or LoRA) teaches the model *which existing pretrained coding experts to activate* for your stack (Rust/CUDA/systems/agentic tool calls) — massive leverage per parameter!

### Two-Stage Training Recipe
#### Stage A — Targeted SFT Warmup (Optional, 1–2 epochs, ~2K–5K curated examples)
- **Dataset:** High-signal Rust/Python systems coding, verified competitive solutions, and clean multi-turn tool-calling traces (specifically curated to show concise `<think>` -> clean edit -> `cargo test` -> fix -> done, zero duplicate tool calls).
- **Hyperparams:** `r = 32`, `alpha = 64`, `lr = 1e-4` (cosine decay), `seq_len = 8192–16384`, gradient checkpointing, pipeline-parallel across 4 GPUs (keeping backward activations on-device; only `[S, H]` hidden gradients cross PCIe — tiny!).

#### Stage B — Online RLVR via GRPO (Biggest Intelligence Gain!)
- **Rollout Generator:** Use **`breadgin` itself** (`n=4` parallel `CloneSlot` trajectories at `temp=0.7, min_p=0.05`!) to generate 4 candidate solutions per coding problem at **~260 tok/s aggregate**!
- **Verifiable Reward Function (`R(y) ∈ [0.0, 1.0]`):**
  - `+0.10`: Cleanly closes `</think>` without looping and emits valid fenced code / valid tool JSON
  - `+0.20`: Compiles cleanly (`rustc --edition 2021` / `python3 -m py_compile`)
  - `+0.70 × (passed_tests / total_tests)`: Fraction of sandboxed unit/hidden tests passed within timeout
  - `-0.10`: Penalty for degenerate repetition or duplicate tool calls
- **GRPO Update:** Compute group-relative advantage `A_i = (R_i - mean(R)) / (std(R) + eps)` over the 4 rollouts, run clipped policy-gradient + small KL penalty (`beta = 0.01–0.04`) updating ONLY the LoRA weights!
- **Why this fits your hardware:** Because `breadgin` already runs at `260+ tok/s` for 4-way rollouts and sandboxed execution takes `< 0.5s`, rollout generation is super fast and training stays completely local!

### Native LoRA Inference Integration in `breadgin`
When an adapter (`adapter_model.safetensors` + `adapter_config.json`) is ready, we add `--lora-dir /path/to/adapter` to `breadgin serve`:
1. **Zero-overhead path for BF16 layers (`KDA`/`DSA` attention, router, dense layers):**
   - For layers stored in BF16/FP16 on GPU, **merge directly at startup**: `W_merged = W_base + (alpha / r) * (B @ A)` -> literally **0.0% runtime latency overhead** and 100% CUDA-Graph compatible!
2. **Low-rank side-branch path for W4A16 quantized layers (shared expert / Marlin INT4 weights):**
   - Keep `A [r, in_dim]` and `B [out_dim, r]` in BF16 on GPU (`r <= 32`, tiny < 2 MiB/layer).
   - Compute `y = MarlinW4A16(x, W_q) + (alpha / r) * ((x @ A^T) @ B^T)` using two tiny cuBLAS / fused warp GEMVs (`< 15 us` per layer, fully CUDA-Graph capturable!).
3. **Optional hot-swap / multi-LoRA:** Selectable via OpenAI `model` name (e.g. `glm-5.3-flash:rust-lora`).

---

## 2. Mixed W8A16 Precision for Sensitive Layers (Using ~78 GiB Free HBM2e)

Currently, the W4A16 checkpoint uses **`~178 GiB / 256 GiB`** HBM2e across your 4× 64 GiB GPUs, leaving **`~78 GiB` free** (currently used for 3.21M KV tokens).
- If you cap KV pool to **~1M–1.5M tokens** (still massive for 4 slots at 256K–384K ctx each!), **~40–50 GiB of HBM2e** becomes available to store the most quantization-sensitive tensors in **W8A16 (INT8/FP8) or BF16**:
  1. First 3 dense layers (`layers 0..2`) — already small, high leverage on representation quality.
  2. All 45 layers' **KDA/DSA attention projections** and **shared experts** (touched on 100% of tokens!).
  3. Final 4–6 layers (`layers 39..44`) where logit calibration & code syntax precision concentrate.
- Requires repacking those selected tensors from `zai-org/GLM-5.3-Flash` (BF16/FP8) and adding an `INT8` Marlin/dequant GEMV path in `cuda/breadgin_kernels.cu`.

---

## 3. Continual DFlash2 Drafter Fine-Tuning (Faster Deep Thinking)

- **Why:** DFlash2 (`2.18 GiB`, 5 layers on GPU 3) was trained on the BF16 base model. Fine-tuning it for 1–2 hours on **on-policy greedy outputs generated by your exact W4A16 target model** (especially Rust/Python coding + `<think>` traces) aligns its draft distribution to W4A16 quantization shifts.
- **Expected gain:** Raises mean accepted tokens/step from `~3.8–4.5` to `~5.0–5.8` on code (`+25–40%` decode `tok/s`), which directly slashes the wall-clock cost of 12K–20K thinking budgets and multi-round verification!
- **Hardware fit:** Fits easily on a single 64 GiB CMP 170HX (`2.18 GiB` weights!).
