#!/usr/bin/env python3
"""T1 dry test — plan docs/NEMOCHONK_ONLINE_JEPA_AND_TRAINING_PLAN.md §2.2.

Gradcheck of the frozen-expert MXFP4 MoE backward dX op
(`breadgin_train_ops.mxfp4_grouped_gemm_dx`, bound to the SM80 kernel
`nemochonk_mxfp4_grouped_gemm_dx_bf16`) against a reference PyTorch
`_MXFP4FrozenLinearFn`-style autograd implementation.

Random [T, 768] BF16 batches + random top-10 routing tables; asserts
max_abs_diff < 1e-2 and cosine > 0.9999 for BOTH paths:
  1. fused derivative (h given -> kernel applies the clamped-ReLU^2 local deriv)
  2. pure GEMM (h=None -> derivative pre-applied in torch)

Skips cleanly (exit 0 + message) when torch / breadgin_train_ops / a CUDA
device are absent, so the rig agent can run it directly:
    cd crates/train-ops && python3 tools/train_ops_gradcheck.py
"""
import sys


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

# NemoChonk latent-MoE shapes (plan §2.1): latent 768, top-10 routing.
# INTER is kept small (512) for a fast gradcheck; K % 32 == 0, N % 64 == 0.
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
    """[K, N] f32 -> (packed u8 [K, N/2], UE8M0 scales u8 [K, N/32]).

    One UE8M0 scale per 32-element block along N (matches the kernel's
    w_scales [E, K, N/32] layout); low nibble = even N index.
    """
    k, n = w.shape
    blocks = w.reshape(k, n // 32, 32)
    amax = blocks.abs().amax(dim=2).clamp_min(1e-30)
    exp = torch.ceil(torch.log2(amax / 6.0))
    scale = torch.pow(2.0, exp)
    q = blocks / scale.unsqueeze(2)
    code = torch.bucketize(q.abs(), torch.tensor(MIDPOINTS, device=w.device))
    code = code + 8 * (q < 0)
    code = code.reshape(k, n).to(torch.uint8)
    packed = code[:, 0::2] | (code[:, 1::2] << 4)
    scale_byte = (exp + 127).clamp(1, 254).to(torch.uint8)
    return packed.contiguous(), scale_byte.contiguous()


def dequant_mxfp4(packed, scales):
    """Exact inverse of quantize_mxfp4 (same LUT + UE8M0 decode as the kernel)."""
    k, nb = packed.shape
    n = nb * 2
    lo = (packed & 0xF).to(torch.int64)
    hi = (packed >> 4).to(torch.int64)
    codes = torch.stack((lo, hi), dim=2).reshape(k, n)
    lut = torch.tensor(FP4_LUT, device=packed.device)
    vals = lut[codes % 8] * torch.where(codes >= 8, -1.0, 1.0)
    sc = torch.pow(2.0, scales.to(torch.float32) - 127.0)
    return (vals.reshape(k, n // 32, 32) * sc.unsqueeze(2)).reshape(k, n)


class _MXFP4FrozenLinearFn(torch.autograd.Function):
    """Reference forward/backward for ONE frozen MXFP4 expert (plan §2.2).

    forward: out = clamped_relu2(x @ W^T); the saved pre-activation h is BF16
             (matches the breadgin forward path + kernel input).
    backward: dX = (dY * f'(h)) @ W — weights frozen, NO dW.
    """

    @staticmethod
    def forward(ctx, x, w_deq, clamp_scale):
        h = (x @ w_deq.T).to(torch.bfloat16)
        hf = h.float()
        c = clamp_scale * torch.tanh(hf / clamp_scale)
        ctx.save_for_backward(h)
        ctx.clamp_scale = clamp_scale
        ctx.w_deq = w_deq
        return torch.relu(c) ** 2

    @staticmethod
    def backward(ctx, dY):
        (h,) = ctx.saved_tensors
        hf = h.float()
        cs = ctx.clamp_scale
        c = cs * torch.tanh(hf / cs)
        r = torch.relu(c)
        dh = dY * 2.0 * r * (c > 0) * (1.0 - (c / cs) ** 2)
        return dh @ ctx.w_deq, None, None


def main():
    torch.manual_seed(SEED)
    dev = "cuda"

    x = torch.randn(T, LATENT, device=dev)
    # random top-10 routing tables (distinct experts per token)
    topk_idx = torch.stack([torch.randperm(N_EXPERTS, device=dev)[:TOPK] for _ in range(T)])

    # random frozen MXFP4 expert weights [E, INTER, LATENT]
    w = torch.randn(N_EXPERTS, INTER, LATENT, device=dev) * 0.25
    packed = torch.empty(N_EXPERTS, INTER, LATENT // 2, dtype=torch.uint8, device=dev)
    scales = torch.empty(N_EXPERTS, INTER, LATENT // 32, dtype=torch.uint8, device=dev)
    w_deq = torch.empty_like(w)
    for e in range(N_EXPERTS):
        packed[e], scales[e] = quantize_mxfp4(w[e])
        w_deq[e] = dequant_mxfp4(packed[e], scales[e])

    # CSR-sorted rows: sort all (token, slot) pairs by expert
    M = T * TOPK
    flat_e = topk_idx.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_tok = (order // TOPK).to(torch.int32)
    counts = torch.bincount(flat_e, minlength=N_EXPERTS)
    csr = torch.cat(
        [torch.zeros(1, dtype=torch.int64, device=dev), counts.cumsum(0)]
    ).to(torch.int32)

    # dY (grad wrt expert output), BF16 — modest scale keeps the BF16/FP16
    # gradcheck thresholds meaningful
    dY = (torch.randn(M, INTER, device=dev) * 0.05).to(torch.bfloat16)

    # references per CSR group:
    #   dX_ref  — autograd through _MXFP4FrozenLinearFn (path 1)
    #   dX_ref2 — dY_eff(bf16) @ W in f32 (path 2, derivative pre-applied)
    dX_ref = torch.empty(M, LATENT, device=dev)
    dX_ref2 = torch.empty(M, LATENT, device=dev)
    h_sorted = torch.empty(M, INTER, device=dev, dtype=torch.bfloat16)
    dY_eff = torch.empty(M, INTER, device=dev, dtype=torch.bfloat16)
    for e in range(N_EXPERTS):
        lo, hi = int(csr[e]), int(csr[e + 1])
        if lo == hi:
            continue
        toks = sorted_tok[lo:hi].long()
        xg = x[toks].requires_grad_(True)
        out = _MXFP4FrozenLinearFn.apply(xg, w_deq[e], CLAMP)
        (dXg,) = torch.autograd.grad(out, xg, grad_outputs=dY[lo:hi].float())
        dX_ref[lo:hi] = dXg
        h_sorted[lo:hi] = (x[toks] @ w_deq[e].T).to(torch.bfloat16)
        hf = h_sorted[lo:hi].float()
        c = CLAMP * torch.tanh(hf / CLAMP)
        deriv = 2.0 * torch.relu(c) * (c > 0) * (1.0 - (c / CLAMP) ** 2)
        dY_eff[lo:hi] = (dY[lo:hi].float() * deriv).to(torch.bfloat16)
        dX_ref2[lo:hi] = dY_eff[lo:hi].float() @ w_deq[e]

    # path 1: fused derivative (h given — W1 backward)
    dX1 = breadgin_train_ops.mxfp4_grouped_gemm_dx(dY, packed, scales, csr, CLAMP, h=h_sorted)

    # path 2: pure GEMM (h=None — derivative pre-applied in torch)
    dX2 = breadgin_train_ops.mxfp4_grouped_gemm_dx(dY_eff, packed, scales, csr, CLAMP)

    # path 3: small-gradient BF16 dynamic range check (1e-5 scale — would underflow FP16!)
    dY_small = (torch.randn(M, INTER, device=dev) * 1e-5).to(torch.bfloat16)
    dX3_ref = torch.empty(M, LATENT, device=dev)
    for e in range(N_EXPERTS):
        lo, hi = int(csr[e]), int(csr[e + 1])
        if lo == hi:
            continue
        dX3_ref[lo:hi] = dY_small[lo:hi].float() @ w_deq[e]
    dX3 = breadgin_train_ops.mxfp4_grouped_gemm_dx(dY_small, packed, scales, csr, CLAMP)

    # path 4: W2 backward shape (K=LATENT=768, N=INTER=512, h=None)
    w2 = torch.randn(N_EXPERTS, LATENT, INTER, device=dev) * 0.25
    w2_packed = torch.empty(N_EXPERTS, LATENT, INTER // 2, dtype=torch.uint8, device=dev)
    w2_scales = torch.empty(N_EXPERTS, LATENT, INTER // 32, dtype=torch.uint8, device=dev)
    w2_deq = torch.empty_like(w2)
    for e in range(N_EXPERTS):
        w2_packed[e], w2_scales[e] = quantize_mxfp4(w2[e])
        w2_deq[e] = dequant_mxfp4(w2_packed[e], w2_scales[e])
    dY_w2 = (torch.randn(M, LATENT, device=dev) * 0.05).to(torch.bfloat16)
    dX4_ref = torch.empty(M, INTER, device=dev)
    for e in range(N_EXPERTS):
        lo, hi = int(csr[e]), int(csr[e + 1])
        if lo == hi:
            continue
        dX4_ref[lo:hi] = dY_w2[lo:hi].float() @ w2_deq[e]
    dX4 = breadgin_train_ops.mxfp4_grouped_gemm_dx(dY_w2, w2_packed, w2_scales, csr, CLAMP)

    ok = True
    for name, got, ref in (
        ("W1 fused-deriv (h given)", dX1, dX_ref),
        ("W1 pure-GEMM (h=None)", dX2, dX_ref2),
        ("W1 small-grad BF16 (1e-5)", dX3, dX3_ref),
        ("W2 pure-GEMM (K=768,N=512)", dX4, dX4_ref),
    ):
        mad = (got.float() - ref).abs().max().item()
        cos = F.cosine_similarity(got.float().reshape(1, -1), ref.reshape(1, -1)).item()
        passed = mad < 1e-2 and cos > 0.9999
        ok = ok and passed
        print(f"  {name}: max_abs_diff={mad:.3e} (<1e-2: {mad < 1e-2}), "
              f"cosine={cos:.6f} (>0.9999: {cos > 0.9999}) -> {'PASS' if passed else 'FAIL'}")

    if ok:
        print("PASS: T1 gradcheck (breadgin_train_ops vs _MXFP4FrozenLinearFn autograd)")
        sys.exit(0)
    print("FAIL: T1 gradcheck thresholds violated")
    sys.exit(1)


if __name__ == "__main__":
    main()