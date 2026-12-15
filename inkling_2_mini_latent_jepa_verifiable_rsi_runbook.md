# Engineering Runbook: Latent-Space JEPA + Verifiable Recursive Self-Improvement (RSI) on `thinkingmachines/Inkling-2-Mini` (Single RTX 5090)

## 1. Architectural Fit: Why `Inkling-2-Mini` Excels Here

[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is a **24-layer MoE transformer** (~26.4B total / ~3.4B–5.4B active parameters) in which **layers 0–5** form a prelude, **layers 6–17 execute three consecutive times (`loop_step = 0, 1, 2`)** with weight sharing and attention residuals, and **layers 18–23** form the coda (48 total layer visits per token).

Because its middle 12 layers genuinely iterate state transitions $z^{(0)} \to z^{(1)} \to z^{(2)} \to z^{(3)}$ in continuous hidden space with shared weights, defining a **tangent-bundle latent transition $\Delta z = z^{(k+1)} - z^{(k)}$** across loop iterations is mathematically native:
- **Loop-Level Latent JEPA (`open_solved_jepa` + `StepJEPA`):** A lightweight `RecurrentLatentDeltaPredictor` learns how hidden states evolve across loop steps using **Linear CKA + Cosine + Norm + Pairwise-Delta alignment** plus **SIGReg collapse regularization**.
- **Test-Time Latent Trajectory Search:** Before decoding tokens, we perturb the pre-loop latent state $z^{(0)}$ into $M$ parallel candidates, unroll the 3× recurrent block + JEPA delta predictor, score final states $z^{(3)}$ in ~2 ms using a `LatentTrajectoryVerifier`, and decode only the top-$K$ trajectories.
- **Grounded Asymmetric RSI (GRPO + JEPA):** External deterministic verifiers (unit test execution, symbolic math, formal proof checkers) grade the decoded rollouts—preventing the self-grading "sharpening trap."

---

## 2. Single RTX 5090 (32 GB VRAM) Hardware Budget

| Component | Precision / Location | Memory Footprint | Notes |
| :--- | :--- | :--- | :--- |
| **Backbone (`Inkling-2-Mini`)** | Mixed NVFP4 / MXFP8 (GPU VRAM) | ~16.5 GB | Base weights frozen; native Blackwell FP4/FP8 acceleration |
| **LoRA Adapters (`layers 6..17`)** | BF16 (GPU VRAM) | ~0.6 GB | Rank `r=16`, `lora_alpha=32` on `q/k/v/o_proj` inside recurrent block |
| **Recurrent JEPA Delta Predictor** | BF16 (GPU VRAM) | ~0.15 GB | Bottleneck MLP + 4-slot gated interaction `[z, Δz, z⊙Δz, diff]` |
| **Latent Trajectory Verifier** | BF16 (GPU VRAM) | ~0.05 GB | MLP predicting `P(verifier_pass)` from pooled $z^{(3)}$ |
| **Activations & GRPO Rollout KV** | BF16 (GPU VRAM) | ~8.0 GB | Gradient checkpointing enabled across all 3 loop iterations |
| **Total Peak VRAM** | **RTX 5090 (32 GB)** | **~25.3 GB** | Comfortable ~6.7 GB headroom for `K=4..8` GRPO group rollouts |
| **Host System RAM** | CPU RAM | **32 GB+** | Holds optimizer states (`adamw_bnb_8bit`) & sandbox test workers |

---

## 3. Core PyTorch Implementation (`inkling_recurrent_jepa.py`)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


def linear_cka_loss(z_pred: torch.Tensor, z_target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Linear CKA loss (open_solved_jepa) preserving relational geometry across loop passes."""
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


class RecurrentLatentDeltaPredictor(nn.Module):
    """
    Predicts inter-loop state deltas \Delta z^{(k)} = z^{(k+1)} - z^{(k)} across Inkling's
    3x recurrent block (layers 6..17) and fuses via 4-slot gated residual interaction.
    """
    def __init__(self, hidden_size: int, bottleneck_dim: int = 512, max_loops: int = 3):
        super().__init__()
        self.loop_embed = nn.Embedding(max_loops, hidden_size)
        self.down = nn.Linear(hidden_size, bottleneck_dim, bias=False)
        self.transition = nn.Sequential(
            nn.SiLU(),
            nn.Linear(bottleneck_dim, bottleneck_dim, bias=False),
            nn.SiLU(),
            nn.Linear(bottleneck_dim, hidden_size, bias=False),
        )
        self.fusion = nn.Linear(hidden_size * 4, hidden_size, bias=False)
        self.norm = nn.RMSNorm(hidden_size)
        # Zero-init gate guarantees exact base Inkling-2-Mini behavior at step 0
        self.gate = nn.Parameter(torch.zeros(1, 1, hidden_size))

    def forward(self, z_curr: torch.Tensor, loop_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        step_vec = self.loop_embed.weight[loop_idx].view(1, 1, -1).to(dtype=z_curr.dtype)
        delta_z = self.transition(self.down(z_curr + step_vec))
        z_cand = z_curr + delta_z
        slots = torch.cat([z_curr, delta_z, z_curr * delta_z, z_cand - z_curr], dim=-1)
        fused = self.norm(self.fusion(slots))
        z_next = z_curr + self.gate.to(dtype=z_curr.dtype) * fused
        return z_next, delta_z


class LatentTrajectoryVerifier(nn.Module):
    """Scores post-loop hidden states z^{(3)} in ~2 ms to prune weak trajectories before decoding."""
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


def loop_jepa_loss(
    pred_deltas: list[torch.Tensor],
    target_deltas: list[torch.Tensor],
    z_final_pred: torch.Tensor,
    z_final_target: torch.Tensor,
) -> torch.Tensor:
    total = torch.tensor(0.0, device=z_final_pred.device, dtype=z_final_pred.dtype)
    for p_d, t_d in zip(pred_deltas, target_deltas):
        cos_l = (1.0 - F.cosine_similarity(p_d, t_d, dim=-1)).mean()
        norm_l = F.smooth_l1_loss(p_d.norm(dim=-1), t_d.norm(dim=-1))
        p_dist = torch.cdist(p_d, p_d, p=2)
        t_dist = torch.cdist(t_d, t_d, p=2)
        pair_l = F.smooth_l1_loss(p_dist, t_dist)
        total = total + (cos_l + 0.5 * norm_l + 0.25 * pair_l) / len(pred_deltas)

    cka_l = linear_cka_loss(z_final_pred, z_final_target)
    reg_l = sigreg_loss(z_final_pred)
    return total + 0.5 * cka_l + 0.1 * reg_l
```

---

## 4. Execution Pipeline (Single RTX 5090)

### Stage 0: Autograd Verification & Latent Warm-Start (`1–2 Hours`)
1. Download [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`trust_remote_code=True`).
2. Run a 1-step dummy forward/backward pass with `peft` LoRA (`r=16`, `lora_alpha=32`) on `layers[6..17]` attention projections. If custom NVFP4 linear kernels block input-gradient `backward()`, cast **only** `q_proj, k_proj, v_proj, o_proj` in `layers[6..17]` to `torch.bfloat16` (~1.4 GB extra VRAM) while keeping MoE experts quantized.
3. Capture multi-loop hidden trajectories $(z^{(0)}, z^{(1)}, z^{(2)}, z^{(3)})$ on verified reasoning datasets (e.g., [`nvidia/OpenCodeReasoning-2`](https://huggingface.co/datasets/nvidia/OpenCodeReasoning-2) and [`Fortytwo-Network/Strandset-Rust-Think-TR`](https://huggingface.co/datasets/WrittenWithRust/Strandset-Rust-Think-TR)) and warm-start `RecurrentLatentDeltaPredictor` + `LatentTrajectoryVerifier` with the backbone frozen.

### Stage 1: Iterative Verifiable RSI Loop (`Overnight Cycles`)
For each RSI cycle $t = 1 \dots N$:
1. **Latent Trajectory Search:** For each task prompt, run prelude `layers[0..5]` once to obtain $z^{(0)}$. Sample $M=16$ latent perturbations $z^{(0)}_m = z^{(0)} + \epsilon_m$ ($\sigma = 0.02$), run the 3× recurrent block + `RecurrentLatentDeltaPredictor`, rank all $M$ final states $z^{(3)}_m$ via `LatentTrajectoryVerifier`, and decode only the top $K=4$ (or $K=8$) trajectories through coda `layers[18..23]`.
2. **External Grounded Verification:** Execute decoded completions inside isolated sandboxes (`bwrap`/`docker` unit tests, compiler checks, symbolic math equivalence) to get binary/graded rewards $r_i \in [0, 1]$. Filter out zero-variance groups ($\text{std}(r) == 0$).
3. **Dual Update:**
   - **GRPO Policy Update:** Update `layers[6..17]` LoRA weights using group-relative advantages $A_i = \frac{r_i - \mu_r}{\sigma_r + \epsilon}$ with KL regularization (`kl_coef = 0.03`) to prevent policy drift.
   - **JEPA + Verifier Update:** On verified passing trajectories ($r_i = 1$), update `RecurrentLatentDeltaPredictor` with `loop_jepa_loss`; update `LatentTrajectoryVerifier` with BCE loss across both passing and failing trajectories.
4. **Curriculum Escalation:** Retire tasks solved at `pass@K > 0.80`; decompose 0%-solved tasks into stepping-stone subgoals so training stays on the capability frontier.

---

## 5. Orchestration Checklist

- [ ] **Step 1:** Download `thinkingmachines/Inkling-2-Mini` and verify 1-step LoRA + `RecurrentLatentDeltaPredictor` backward pass on RTX 5090.
- [ ] **Step 2:** Warm-start `RecurrentLatentDeltaPredictor` + `LatentTrajectoryVerifier` (`1,000` steps) on verified reasoning traces.
- [ ] **Step 3:** Launch sandboxed deterministic verifiers (code execution + symbolic math) and run 5–10 overnight GRPO + JEPA RSI cycles.
- [ ] **Step 4:** Track `sigreg_loss`, latent effective rank, and held-out `pass@1` / `pass@4` after every cycle to verify genuine out-of-distribution generalization.