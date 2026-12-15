# Engineering Runbook: Latent-Space JEPA + Verifiable Recursive Self-Improvement (RSI) on `Qwen/Qwen4-35B-A3B` (Single RTX 5090)

## 1. Architectural Fit: Why `Qwen/Qwen4-35B-A3B` Excels Here

[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) is a **40-layer hybrid linear-attention MoE model** (**3B active parameters** per token, 35B MoE parameters, **built-in 20B / 10M-row bigram & trigram embedding table injected at Layer 2**, and a **2B Multi-Token Prediction [MTP] head**). Its 40 layers are organized as **10 uniform blocks of `3 × Gated DeltaNet (linear attention) + 1 × Qwen Sparse Attention`**.

Using `Qwen4-35B-A3B` gives two major structural advantages for **Latent JEPA + Verifiable RSI** on a single RTX 5090:
1. **Built-In 20B N-Gram Memory & Stronger Frontier Ceiling:** You get the pretrained Layer-2 n-gram memory table out of the box plus native `reasoning_effort` (`low` / `high` / `xhigh`), starting your RSI loop at a much higher initial `pass@K` on hard coding, terminal, and reasoning tasks.
2. **Block-Level Tangent-Delta JEPA + Ultra-Fast MTP Rollouts:** Rather than looping weights, we attach a lightweight `BlockLatentDeltaPredictor` across the **10 Sparse Attention block boundaries** (layers `3, 7, 11, ..., 39`) trained with **Linear CKA + Cosine + Pairwise-Delta + SIGReg loss**, while using Qwen4's native **MTP speculative head** to generate GRPO rollouts 2–3× faster per hour on a 5090.

---

## 2. Single RTX 5090 (32 GB VRAM) Memory & Offload Budget

Because `Qwen4-35B-A3B` has 55B+ total parameters (35B MoE + 20B n-gram table + 2B MTP), fitting comfortably inside **32 GB VRAM** requires **NVFP4 quantization + CPU RAM pinning for the 20B Layer-2 n-gram table**:

| Component | Precision / Location | Memory Footprint | Notes |
| :--- | :--- | :--- | :--- |
| **MoE + Attention + MTP Backbone** | NVFP4 ([`RedHatAI/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RedHatAI/Qwen4-35B-A3B-NVFP4)) | ~20.5 GB VRAM | Native Blackwell FP4 tensor-core execution on RTX 5090 |
| **20B Layer-2 N-Gram Table (`10M rows`)** | BF16 / FP16 (**Pinned Host CPU RAM**) | **0 GB VRAM** (~40 GB RAM) | Indexed once at Layer 2 per token; <0.1 ms PCIe 5.0 lookup |
| **LoRA Adapters (10 Sparse Attn Layers)** | BF16 (GPU VRAM) | ~0.5 GB VRAM | Rank `r=16`, `lora_alpha=32` on `q/k/v/o_proj` of layers `3,7,...,39` |
| **Block JEPA Delta Predictor + Verifier** | BF16 (GPU VRAM) | ~0.2 GB VRAM | Shared low-rank delta predictor across the 10 block exits |
| **Activations & Rollout KV Cache** | BF16 (GPU VRAM) | ~6.5 GB VRAM | Linear Gated DeltaNet keeps KV cache tiny across long contexts |
| **Total Peak VRAM** | **RTX 5090 (32 GB)** | **~27.7 GB** | Leaves ~4.3 GB safety margin on 32 GB card |
| **Host System RAM** | CPU RAM | **64 GB+** | Holds 40 GB pinned Layer-2 n-gram table + 8-bit optimizer states |

---

## 3. Core PyTorch Implementation (`qwen4_block_jepa.py`)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


def linear_cka_loss(z_pred: torch.Tensor, z_target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Linear CKA loss (open_solved_jepa) preserving relational structure across hybrid blocks."""
    x = z_pred - z_pred.mean(dim=0, keepdim=True)
    y = z_target - z_target.mean(dim=0, keepdim=True)
    hsic_xy = torch.norm(x.T @ y, p="fro") ** 2
    hsic_xx = torch.norm(x.T @ x, p="fro") ** 2
    hsic_yy = torch.norm(y.T @ y, p="fro") ** 2
    return 1.0 - (hsic_xy / (torch.sqrt(hsic_xx * hsic_yy) + eps))


def sigreg_loss(z: torch.Tensor, num_projections: int = 64) -> torch.Tensor:
    """Sketched Isotropic Gaussian Regularization (StepJEPA / LeJEPA) preventing latent collapse."""
    z_norm = F.layer_norm(z, (z.shape[-1],))
    dirs = F.normalize(torch.randn(z.shape[-1], num_projections, device=z.device, dtype=z.dtype), dim=0)
    proj = z_norm @ dirs
    mean_l = (proj.mean(dim=0) ** 2).mean()
    var_l = ((proj.var(dim=0) - 1.0) ** 2).mean()
    skew_l = ((proj ** 3).mean(dim=0) ** 2).mean()
    kurt_l = (((proj ** 4).mean(dim=0) - 3.0) ** 2).mean()
    return mean_l + var_l + 0.1 * (skew_l + kurt_l)


class BlockLatentDeltaPredictor(nn.Module):
    """
    Tangent-bundle latent dynamics predictor attached at Qwen4's 10 Sparse Attention exits
    (layers 3, 7, 11, ..., 39). Predicts \Delta z_b = z_{b+1} - z_b across hybrid blocks.
    """
    def __init__(self, hidden_size: int, bottleneck_dim: int = 512, num_blocks: int = 10):
        super().__init__()
        self.block_embed = nn.Embedding(num_blocks, hidden_size)
        self.down = nn.Linear(hidden_size, bottleneck_dim, bias=False)
        self.transition = nn.Sequential(
            nn.SiLU(),
            nn.Linear(bottleneck_dim, bottleneck_dim, bias=False),
            nn.SiLU(),
            nn.Linear(bottleneck_dim, hidden_size, bias=False),
        )
        # 4-slot interaction fusion: [z_b, delta_z, z_b * delta_z, diff]
        self.fusion = nn.Linear(hidden_size * 4, hidden_size, bias=False)
        self.norm = nn.RMSNorm(hidden_size)
        # Zero-init gate guarantees exact base Qwen4-35B-A3B behavior at step 0
        self.gate = nn.Parameter(torch.zeros(1, 1, hidden_size))

    def forward(self, z_curr: torch.Tensor, block_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        b_vec = self.block_embed.weight[block_idx].view(1, 1, -1).to(dtype=z_curr.dtype)
        delta_z = self.transition(self.down(z_curr + b_vec))
        z_cand = z_curr + delta_z
        slots = torch.cat([z_curr, delta_z, z_curr * delta_z, z_cand - z_curr], dim=-1)
        fused = self.norm(self.fusion(slots))
        z_next = z_curr + self.gate.to(dtype=z_curr.dtype) * fused
        return z_next, delta_z


class LatentTrajectoryVerifier(nn.Module):
    """Fast latent reward head scoring final block-9 hidden states before full rollout completion."""
    def __init__(self, hidden_size: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.RMSNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 4),
            nn.SiLU(),
            nn.Linear(hidden_size // 4, 1),
        )

    def forward(self, pooled_z: torch.Tensor) -> torch.Tensor:
        return self.head(pooled_z).squeeze(-1)


def block_jepa_loss(
    pred_deltas: list[torch.Tensor],
    target_deltas: list[torch.Tensor],
    z_out_pred: torch.Tensor,
    z_out_target: torch.Tensor,
) -> torch.Tensor:
    total = torch.tensor(0.0, device=z_out_pred.device, dtype=z_out_pred.dtype)
    for p_d, t_d in zip(pred_deltas, target_deltas):
        cos_l = (1.0 - F.cosine_similarity(p_d, t_d, dim=-1)).mean()
        norm_l = F.smooth_l1_loss(p_d.norm(dim=-1), t_d.norm(dim=-1))
        p_dist = torch.cdist(p_d, p_d, p=2)
        t_dist = torch.cdist(t_d, t_d, p=2)
        pair_l = F.smooth_l1_loss(p_dist, t_dist)
        total = total + (cos_l + 0.5 * norm_l + 0.25 * pair_l) / len(pred_deltas)

    cka_l = linear_cka_loss(z_out_pred, z_out_target)
    reg_l = sigreg_loss(z_out_pred)
    return total + 0.5 * cka_l + 0.1 * reg_l
```

---

## 4. Execution Pipeline (Single RTX 5090)

### Stage 0: CPU Offload of Layer-2 N-Gram Table & Latent Warm-Start (`1–2 Hours`)
1. Download [`RedHatAI/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RedHatAI/Qwen4-35B-A3B-NVFP4) (or [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) quantized to NVFP4).
2. Configure `device_map` / custom forward hook so the **Layer-2 10M-row n-gram embedding table** stays in **pinned CPU RAM** (`pin_memory=True`) while all 40 transformer layers + MTP head reside on the RTX 5090.
3. Attach `peft` LoRA (`r=16`, `lora_alpha=32`) **only** to the 10 Qwen Sparse Attention layers (`layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39`) and hook `BlockLatentDeltaPredictor` at each block exit. Keep all 30 Gated DeltaNet layers and all MoE experts frozen.
4. Warm-start `BlockLatentDeltaPredictor` + `LatentTrajectoryVerifier` (`1,000` steps) on verified reasoning traces (`reasoning_effort="high"`) from [`nvidia/OpenCodeReasoning-2`](https://huggingface.co/datasets/nvidia/OpenCodeReasoning-2).

### Stage 1: MTP-Accelerated Verifiable RSI Loop (`Overnight Cycles`)
For each RSI cycle $t = 1 \dots N$:
1. **MTP-Accelerated Rollout + Latent Prefix Pruning:**
   - Generate $M=12$ parallel prefix trajectories up to the end of the `<think>` block using Qwen4's native **MTP speculative decoding head** (2–3× faster token generation on RTX 5090).
   - Score all $M$ thinking trajectories via `LatentTrajectoryVerifier` on block-9 hidden states, prune the bottom half, and complete final answers for the top $K=6$ candidates.
2. **External Grounded Verification:**
   - Run sandboxed unit tests, terminal environment checks, or symbolic math verifiers to obtain rewards $r_i \in [0, 1]$. Skip zero-variance groups.
3. **Dual Update (GRPO + Block JEPA):**
   - **GRPO Policy Update:** Update the 10 Sparse Attention LoRA adapters with clipped GRPO advantages + KL penalty (`kl_coef = 0.025`).
   - **Block JEPA + Verifier Update:** Update `BlockLatentDeltaPredictor` on verified passing trajectories ($r_i = 1$) via `block_jepa_loss`, and update `LatentTrajectoryVerifier` via BCE loss across passing and failing rollouts.
4. **Curriculum Escalation:** Retire tasks exceeding `pass@K > 0.80`; mutate unsolved tasks into intermediate stepping-stone variants so every overnight run targets the model's exact failure boundary.

---

## 5. Orchestration Checklist

- [ ] **Step 1:** Verify `RedHatAI/Qwen4-35B-A3B-NVFP4` loads within `< 22 GB` VRAM on RTX 5090 with the Layer-2 n-gram table pinned in host CPU RAM.
- [ ] **Step 2:** Verify 1-step backward pass on the 10 Sparse Attention LoRA adapters + `BlockLatentDeltaPredictor` (cast those 10 attention `q/k/v/o_proj` modules to BF16 if NVFP4 input-grad backward requires it).
- [ ] **Step 3:** Warm-start `BlockLatentDeltaPredictor` + `LatentTrajectoryVerifier` (`1,000` steps) on verified reasoning traces.
- [ ] **Step 4:** Run 5–10 overnight MTP-accelerated GRPO + Block JEPA RSI cycles with deterministic sandbox verifiers, tracking `sigreg_loss` and held-out `pass@1` / `pass@4` after each cycle.