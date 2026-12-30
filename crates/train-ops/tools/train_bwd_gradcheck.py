#!/usr/bin/env python3
"""Dry Test T2-BWD: Exact Gradcheck of ALL Stage-2B Native CUDA Backward Primitives
(`cuda/train_bwd_kernels.cu`) against PyTorch FP32 Autograd Reference!"""
import os, sys, math
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

import torch
import torch.nn.functional as F
import breadgin_train_ops as bto


def check(name, got, ref, cos_min=0.9995, rel_max=0.02):
    mad = (got.float() - ref.float()).abs().max().item()
    rel = mad / max(ref.float().abs().max().item(), 1e-8)
    cos = F.cosine_similarity(got.float().reshape(1, -1), ref.float().reshape(1, -1)).item()
    ok = cos >= cos_min and rel <= rel_max
    print(f"  {name:34s}: max_abs={mad:.3e} rel={rel:.3e} cos={cos:.6f} -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    torch.manual_seed(123)
    dev = "cuda:0"
    ok = True

    # 1. RMSNorm backward
    S, D = 128, 3072
    X = torch.randn(S, D, device=dev, dtype=torch.bfloat16)
    W = torch.randn(D, device=dev, dtype=torch.bfloat16) * 0.5 + 1.0
    dY = torch.randn(S, D, device=dev, dtype=torch.bfloat16) * 0.2
    Xr = X.float().detach().requires_grad_(True)
    Yr = (Xr * torch.rsqrt(Xr.pow(2).mean(dim=-1, keepdim=True) + 1e-5)) * W.float()
    (dXr,) = torch.autograd.grad(Yr, Xr, dY.float())
    dXg = bto.rmsnorm_bwd(dY, X, W, 1e-5)
    ok &= check("rmsnorm_bwd (D=3072)", dXg, dXr)

    # 2. Gated Group-RMSNorm backward (Dory2: 8 groups x 384 = 3072)
    O = torch.randn(S, 3072, device=dev, dtype=torch.bfloat16) * 0.5
    Z = torch.randn(S, 3072, device=dev, dtype=torch.bfloat16) * 0.5
    Or = O.float().detach().requires_grad_(True)
    Zr = Z.float().detach().requires_grad_(True)
    Gr = (Or * F.silu(Zr)).view(S, 8, 384)
    Yr = (Gr * torch.rsqrt(Gr.pow(2).mean(dim=-1, keepdim=True) + 1e-5)).view(S, 3072) * W.float()
    dOr, dZr = torch.autograd.grad(Yr, (Or, Zr), dY.float())
    dOg, dZg = bto.gated_rmsnorm_bwd(dY, O, Z, W, 8, 1e-5)
    ok &= check("gated_rmsnorm_bwd dO", dOg, dOr)
    ok &= check("gated_rmsnorm_bwd dZ", dZg, dZr)

    # 3. Causal Conv1d(k=4) + SiLU backward
    C = 1024
    Xc = torch.randn(S, C, device=dev, dtype=torch.bfloat16) * 0.5
    Wc = torch.randn(C, 4, device=dev, dtype=torch.bfloat16) * 0.5
    dYc = torch.randn(S, C, device=dev, dtype=torch.bfloat16) * 0.2
    Xcr = Xc.float().detach().requires_grad_(True)
    Ycr = F.silu(F.conv1d(Xcr.T.unsqueeze(0), Wc.float().unsqueeze(1), padding=3, groups=C)[:, :, :S].squeeze(0).T)
    (dXcr,) = torch.autograd.grad(Ycr, Xcr, dYc.float())
    dXcg = bto.causal_conv1d_silu_k4_bwd(dYc, Xc, Wc)
    ok &= check("causal_conv1d_silu_k4_bwd", dXcg, dXcr)

    # 4. Causal GQA Attention Forward + Backward (Dory2: Hq=24, Hkv=8, D=128)
    Sa, Hq, Hkv, Hd = 160, 24, 8, 128
    scale = Hd ** -0.5
    Q = torch.randn(Sa, Hq, Hd, device=dev, dtype=torch.bfloat16) * 0.5
    K = torch.randn(Sa, Hkv, Hd, device=dev, dtype=torch.bfloat16) * 0.5
    V = torch.randn(Sa, Hkv, Hd, device=dev, dtype=torch.bfloat16) * 0.5
    dOa = torch.randn(Sa, Hq, Hd, device=dev, dtype=torch.bfloat16) * 0.2
    Qr = Q.float().detach().requires_grad_(True)
    Kr = K.float().detach().requires_grad_(True)
    Vr = V.float().detach().requires_grad_(True)
    Kr_rep = Kr.repeat_interleave(Hq // Hkv, dim=1)
    Vr_rep = Vr.repeat_interleave(Hq // Hkv, dim=1)
    Or_a = F.scaled_dot_product_attention(
        Qr.transpose(0, 1).unsqueeze(0),
        Kr_rep.transpose(0, 1).unsqueeze(0),
        Vr_rep.transpose(0, 1).unsqueeze(0),
        is_causal=True,
    ).squeeze(0).transpose(0, 1)
    dQr, dKr, dVr = torch.autograd.grad(Or_a, (Qr, Kr, Vr), dOa.float())
    Og_a, LSE_a = bto.causal_gqa_attn_fwd(Q, K, V, scale)
    dQg, dKg, dVg = bto.causal_gqa_attn_bwd(Q, K, V, Og_a, dOa, LSE_a, scale)
    ok &= check("causal_gqa_attn_fwd O (24/8)", Og_a, Or_a)
    ok &= check("causal_gqa_attn_bwd dQ", dQg, dQr)
    ok &= check("causal_gqa_attn_bwd dK", dKg, dKr)
    ok &= check("causal_gqa_attn_bwd dV", dVg, dVr)

    # 5. Weighted Cross-Entropy Loss + dLogits
    Cce, Vce = 64, 32768
    L = torch.randn(Cce, Vce, device=dev, dtype=torch.bfloat16) * 2.0
    lab = torch.randint(0, Vce, (Cce,), device=dev, dtype=torch.int32)
    lab[:16] = -100
    wt = torch.rand(Cce, device=dev, dtype=torch.float32) * 0.05
    wt[:16] = 0.0
    Lr = L.float().detach().requires_grad_(True)
    nll_r = F.cross_entropy(Lr, lab.long(), ignore_index=-100, reduction="none")
    loss_r = (nll_r * wt).sum()
    (dLr,) = torch.autograd.grad(loss_r, Lr)
    dLg, nll_g = bto.ce_loss_bwd_logits(L, lab, wt)
    ok &= check("ce_loss_bwd_logits nll", nll_g[16:], nll_r[16:], cos_min=0.9999, rel_max=0.01)
    ok &= check("ce_loss_bwd_logits dLogits", dLg, dLr, cos_min=0.9995, rel_max=0.02)

    # 6. Exact FP32->BF16 LoRA merge on GPU
    Wb = torch.randn(1024, 512, device=dev, dtype=torch.bfloat16)
    A = torch.randn(24, 512, device=dev, dtype=torch.float32) * 0.02
    B = torch.randn(1024, 24, device=dev, dtype=torch.float32) * 0.02
    W_ref = (Wb.float() + 9.798 * (B @ A)).to(torch.bfloat16)
    W_got = bto.lora_merge_bf16(Wb, A, B, 9.798)
    exact_pct = (W_got == W_ref).float().mean().item() * 100.0
    print(f"  {'lora_merge_bf16 bit-exact':34s}: exact={exact_pct:.2f}% -> {'PASS' if exact_pct > 99.9 else 'FAIL'}")
    ok &= (exact_pct > 99.9)

    if not ok:
        print("FAIL: T2-BWD gradcheck FAILED!")
        sys.exit(1)
    print("\nPASS: ALL Stage-2B CUDA backward primitives PASSED T2-BWD gradcheck!")


if __name__ == "__main__":
    main()
