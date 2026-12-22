#!/usr/bin/env python3
"""T1 dry test — plan docs/NEMOCHONK_ONLINE_JEPA_AND_TRAINING_PLAN.md §2.2.

Full Forward + Backward gradcheck of `breadgin_train_ops`
(`mxfp4_grouped_gemm_fwd` + `mxfp4_grouped_gemm_dx`) against exact PyTorch FP32
autograd reference on NemoChonk latent-MoE shapes ([T, 768] -> [M, INTER] -> [T, 768]):
  1. Forward W1 fused (Y_act = clamped_relu2(H_pre), H_pre returned in 1 launch)
  2. Forward W2 pure GEMM (with ReLU^2 zero-K-block sparsity!)
  3. Backward dX fused derivative (h given)
  4. Backward dX pure GEMM (h=None)
  5. End-to-end 2-layer MoE `autograd.Function` (including tiny 2^-15 subnormal scales!)

Asserts max_abs_diff < 1e-2 (unit-scale RMSNorm activations), max_rel_diff < 1e-2,
and cosine > 0.9999 on ALL paths (zero explicit torch.cuda.synchronize needed —
proves PyTorch stream sync works cleanly!).
"""
import os
import sys

# Ensure crates/train-ops/ is importable when invoked as `python tools/train_ops_gradcheck.py`
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)


def _skip(msg):
    print(f"SKIP: {msg}")
    sys.exit(0)


try:
    import torch
except ImportError:
    _skip("torch is not installed on this host")

if not torch.cuda.is_available():
    _skip("no CUDA device visible")

try:
    import breadgin_train_ops
except ImportError:
    _skip("breadgin_train_ops is not built (see crates/train-ops/README.md)")

import torch.nn.functional as F

LATENT = 768
INTER = 512
TOPK = 10
N_EXPERTS = 16
T = 32
CLAMP = 16.0
SEED = 0

FP4_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
MIDPOINTS = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]


def quantize_mxfp4(w):
    """[R, C] f32 -> (packed u8 [R, C/2], UE8M0 scales u8 [R, C/32])."""
    r, c = w.shape
    blocks = w.reshape(r, c // 32, 32)
    amax = blocks.abs().amax(dim=2).clamp_min(1e-30)
    exp = torch.ceil(torch.log2(amax / 6.0))
    scale = torch.pow(2.0, exp)
    q = blocks / scale.unsqueeze(2)
    code = torch.bucketize(q.abs(), torch.tensor(MIDPOINTS, device=w.device))
    code = code + 8 * (q < 0)
    code = code.reshape(r, c).to(torch.uint8)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    scale_byte = (exp + 127).clamp(1, 254).to(torch.uint8)
    return packed.contiguous(), scale_byte.contiguous()


def dequant_mxfp4(packed, scales):
    r, cb = packed.shape
    c = cb * 2
    lo = (packed & 0xF).to(torch.int64)
    hi = (packed >> 4).to(torch.int64)
    codes = torch.stack((lo, hi), dim=2).reshape(r, c)
    lut = torch.tensor(FP4_LUT, device=packed.device)
    vals = lut[codes % 8] * torch.where(codes >= 8, -1.0, 1.0)
    sc = torch.pow(2.0, scales.to(torch.float32) - 127.0)
    return (vals.reshape(r, c // 32, 32) * sc.unsqueeze(2)).reshape(r, c)


def clamped_relu2_f32(h, clamp_scale=CLAMP):
    c = clamp_scale * torch.tanh(h / clamp_scale)
    return torch.relu(c) ** 2


class _BreadginMoEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_sorted, csr, w1_p, w1_s, w2_p, w2_s, clamp_scale):
        a_sorted, h_pre = breadgin_train_ops.mxfp4_grouped_gemm_fwd(
            x_sorted.contiguous(), w1_p, w1_s, csr, clamp_scale, True, True
        )
        y_sorted = breadgin_train_ops.mxfp4_grouped_gemm_fwd(
            a_sorted, w2_p, w2_s, csr, 0.0, False, True
        )
        ctx.save_for_backward(h_pre, csr, w1_p, w1_s, w2_p, w2_s)
        ctx.clamp_scale = clamp_scale
        return y_sorted

    @staticmethod
    def backward(ctx, dY):
        h_pre, csr, w1_p, w1_s, w2_p, w2_s = ctx.saved_tensors
        dA = breadgin_train_ops.mxfp4_grouped_gemm_dx(
            dY.contiguous(), w2_p, w2_s, csr, ctx.clamp_scale, None, True
        )
        dX = breadgin_train_ops.mxfp4_grouped_gemm_dx(
            dA, w1_p, w1_s, csr, ctx.clamp_scale, h_pre, True
        )
        return dX, None, None, None, None, None, None


def main():
    torch.manual_seed(SEED)
    dev = "cuda"

    # Realistic NemoChonk RMSNorm latent scale (|h| ~ O(1))
    x = (torch.randn(T, LATENT, device=dev) * 0.25).to(torch.bfloat16)
    topk_idx = torch.stack([torch.randperm(N_EXPERTS, device=dev)[:TOPK] for _ in range(T)])

    # W1: [E, INTER, LATENT], W2: [E, LATENT, INTER] (include tiny 2^-15 subnormal scale on expert 0!)
    w1 = torch.randn(N_EXPERTS, INTER, LATENT, device=dev) * 0.05
    w2 = torch.randn(N_EXPERTS, LATENT, INTER, device=dev) * 0.05
    w1[0] *= 2.0 ** -12
    w2[0] *= 2.0 ** -12

    w1_p = torch.empty(N_EXPERTS, INTER, LATENT // 2, dtype=torch.uint8, device=dev)
    w1_s = torch.empty(N_EXPERTS, INTER, LATENT // 32, dtype=torch.uint8, device=dev)
    w2_p = torch.empty(N_EXPERTS, LATENT, INTER // 2, dtype=torch.uint8, device=dev)
    w2_s = torch.empty(N_EXPERTS, LATENT, INTER // 32, dtype=torch.uint8, device=dev)
    w1_deq = torch.empty_like(w1)
    w2_deq = torch.empty_like(w2)
    for e in range(N_EXPERTS):
        w1_p[e], w1_s[e] = quantize_mxfp4(w1[e])
        w1_deq[e] = dequant_mxfp4(w1_p[e], w1_s[e])
        w2_p[e], w2_s[e] = quantize_mxfp4(w2[e])
        w2_deq[e] = dequant_mxfp4(w2_p[e], w2_s[e])

    M = T * TOPK
    flat_e = topk_idx.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_tok = (order // TOPK).long()
    counts = torch.bincount(flat_e, minlength=N_EXPERTS)
    csr = torch.cat([torch.zeros(1, dtype=torch.int64, device=dev), counts.cumsum(0)]).to(torch.int32)
    x_sorted = x.index_select(0, sorted_tok).contiguous()

    # Reference forward + backward in FP32
    x_ref = x_sorted.float().detach().requires_grad_(True)
    h_ref = torch.empty(M, INTER, device=dev)
    a_ref = torch.empty(M, INTER, device=dev)
    y_ref_parts = []
    for e in range(N_EXPERTS):
        lo, hi = int(csr[e]), int(csr[e + 1])
        if lo == hi:
            continue
        he = x_ref[lo:hi] @ w1_deq[e].T
        ae = clamped_relu2_f32(he)
        ye = ae @ w2_deq[e].T
        h_ref[lo:hi] = he.detach()
        a_ref[lo:hi] = ae.detach()
        y_ref_parts.append((lo, hi, ye))

    y_ref = torch.cat([ye for _, _, ye in y_ref_parts], dim=0)
    dY = (torch.randn(M, LATENT, device=dev) * 0.05).to(torch.bfloat16)
    (dX_e2e_ref,) = torch.autograd.grad(y_ref, x_ref, grad_outputs=dY.float())

    # 1 & 2. Forward W1 fused + W2 sparse
    a_got, h_got = breadgin_train_ops.mxfp4_grouped_gemm_fwd(x_sorted, w1_p, w1_s, csr, CLAMP, True, True)
    y_got = breadgin_train_ops.mxfp4_grouped_gemm_fwd(a_got, w2_p, w2_s, csr, 0.0, False, True)

    # 3 & 4. Direct Backward dx (pure GEMM on W2, fused deriv on W1)
    dA_ref = torch.empty(M, INTER, device=dev)
    dX_w1_ref = torch.empty(M, LATENT, device=dev)
    for e in range(N_EXPERTS):
        lo, hi = int(csr[e]), int(csr[e + 1])
        if lo == hi:
            continue
        dA_ref[lo:hi] = dY[lo:hi].float() @ w2_deq[e]
        hf = h_got[lo:hi].float()
        c = CLAMP * torch.tanh(hf / CLAMP)
        deriv = 2.0 * torch.relu(c) * (c > 0) * (1.0 - (c / CLAMP) ** 2)
        dX_w1_ref[lo:hi] = (dA_ref[lo:hi] * deriv) @ w1_deq[e]

    dA_got = breadgin_train_ops.mxfp4_grouped_gemm_dx(dY, w2_p, w2_s, csr, CLAMP, None, True)
    dX_w1_got = breadgin_train_ops.mxfp4_grouped_gemm_dx(dA_ref.to(torch.bfloat16), w1_p, w1_s, csr, CLAMP, h_got, True)

    # 5. End-to-end 2-layer autograd.Function (no explicit sync!)
    x_e2e = x_sorted.clone().detach().requires_grad_(True)
    y_e2e = _BreadginMoEFn.apply(x_e2e, csr, w1_p, w1_s, w2_p, w2_s, CLAMP)
    (dX_e2e_got,) = torch.autograd.grad(y_e2e, x_e2e, grad_outputs=dY)

    # Also verify expert 0 (tiny 2^-15 subnormal scale!) wasn't flushed to zero!
    lo0, hi0 = int(csr[0]), int(csr[1])
    subnormal_cos = F.cosine_similarity(
        h_got[lo0:hi0].float().reshape(1, -1), h_ref[lo0:hi0].reshape(1, -1)
    ).item() if hi0 > lo0 else 1.0

    ok = True
    checks = [
        ("fwd W1 H_pre", h_got, h_ref),
        ("fwd W1 Y_act (fused clamped_relu2)", a_got, a_ref),
        ("fwd W2 Y_out (zero-K-block skip)", y_got, y_ref.detach()),
        ("bwd W2 pure-GEMM (h=None)", dA_got, dA_ref),
        ("bwd W1 fused-deriv (h given)", dX_w1_got, dX_w1_ref),
        ("e2e 2-layer MoE autograd dX", dX_e2e_got, dX_e2e_ref),
    ]
    for name, got, ref in checks:
        mad = (got.float() - ref).abs().max().item()
        rel = mad / max(ref.abs().max().item(), 1e-12)
        cos = F.cosine_similarity(got.float().reshape(1, -1), ref.reshape(1, -1)).item()
        bf16_exact = (got == ref.to(torch.bfloat16)).float().mean().item() * 100.0
        passed = mad < 1e-2 and rel < 1e-2 and cos > 0.9999
        ok = ok and passed
        print(
            f"  {name:36s}: max_abs={mad:.3e}, max_rel={rel:.3e}, "
            f"cos={cos:.6f}, bf16_exact={bf16_exact:6.2f}% -> {'PASS' if passed else 'FAIL'}"
        )

    sub_ok = subnormal_cos > 0.999
    ok = ok and sub_ok
    print(f"  {'subnormal scale (2^-15) expert 0':36s}: cos={subnormal_cos:.6f} (>0.999: {sub_ok}) -> {'PASS' if sub_ok else 'FAIL'}")

    if ok:
        print("PASS: T1 gradcheck (fwd + bwd + e2e autograd + subnormal scale parity)")
        sys.exit(0)
    print("FAIL: T1 gradcheck thresholds violated")
    sys.exit(1)


if __name__ == "__main__":
    main()
