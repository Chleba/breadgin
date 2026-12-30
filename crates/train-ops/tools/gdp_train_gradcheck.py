#!/usr/bin/env python3
"""Dry Test T1-GDP: Full Forward + Backward Gradcheck & Speed Benchmark for
`breadgin_train_ops.gdp_wy_fwd` + `breadgin_train_ops.gdp_wy_bwd` against exact PyTorch FP32
`gdp_chunked_wy` across ALL 5 supported linear-attention model families:
  1. Dory 2.0-4B       (HH=3, DV=32,  H=96)
  2. NemoChonk-95B     (HH=3, DV=64,  H=24)
  3. Qwen4-35B GDN     (HH=1, DV=128, H=32)
  4. 2-HH Compact      (HH=2, DV=32,  H=16)
  5. 2-HH Standard     (HH=2, DV=64,  H=16)
Including non-chunk-multiple sequence lengths (`S=100`, `S=257`) and `B=2`!
"""
import os
import sys
import time

_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)
_JEPA_REPO = "/home/chleba/jepa_rsi_llm_private"
if _JEPA_REPO not in sys.path:
    sys.path.insert(0, _JEPA_REPO)

import torch
import torch.nn.functional as F
import breadgin_train_ops


def gdp_chunked_wy_ref(q, k, v, g, beta, chunk_size=48):
    bsz, seq_len, n_heads, d_k = q.shape
    u_steps = k.shape[3]
    d_v = v.shape[4]
    device = q.device

    t_raw = seq_len * u_steps
    q_hat = F.normalize(q.float(), p=2, dim=-1, eps=1e-6) * (d_k ** -0.5)
    k_hat = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)

    q_exp = torch.zeros((bsz, seq_len, u_steps, n_heads, d_k), device=device, dtype=torch.float32)
    q_exp[:, :, u_steps - 1, :, :] = q_hat
    q_exp = q_exp.reshape(bsz, t_raw, n_heads, d_k).transpose(1, 2)

    k_exp = k_hat.permute(0, 2, 1, 3, 4).reshape(bsz, n_heads, t_raw, d_k)
    v_exp = v.float().permute(0, 2, 1, 3, 4).reshape(bsz, n_heads, t_raw, d_v)
    b_exp = beta.float().permute(0, 2, 1, 3).reshape(bsz, n_heads, t_raw)

    g_exp = torch.zeros((bsz, n_heads, seq_len, u_steps), device=device, dtype=torch.float32)
    g_exp[:, :, :, 0] = g.float().transpose(1, 2)
    g_exp = g_exp.reshape(bsz, n_heads, t_raw)

    pad = (chunk_size - (t_raw % chunk_size)) % chunk_size
    if pad > 0:
        q_exp = F.pad(q_exp, (0, 0, 0, pad))
        k_exp = F.pad(k_exp, (0, 0, 0, pad))
        v_exp = F.pad(v_exp, (0, 0, 0, pad))
        b_exp = F.pad(b_exp, (0, pad))
        g_exp = F.pad(g_exp, (0, pad))
    t_pad = t_raw + pad
    n_chunks = t_pad // chunk_size
    c = chunk_size

    q_c = q_exp.reshape(bsz, n_heads, n_chunks, c, d_k)
    k_c = k_exp.reshape(bsz, n_heads, n_chunks, c, d_k)
    v_c = v_exp.reshape(bsz, n_heads, n_chunks, c, d_v)
    b_c = b_exp.reshape(bsz, n_heads, n_chunks, c)
    g_c = g_exp.reshape(bsz, n_heads, n_chunks, c)

    g_cum = g_c.cumsum(dim=-1)
    g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
    idx = torch.arange(c, device=device)
    mask_strict = idx.unsqueeze(1) > idx.unsqueeze(0)
    mask_causal = idx.unsqueeze(1) >= idx.unsqueeze(0)

    decay_strict = torch.exp(g_diff.masked_fill(~mask_strict, -1e9)) * mask_strict.to(torch.float32)
    decay_causal = torch.exp(g_diff.masked_fill(~mask_causal, -1e9)) * mask_causal.to(torch.float32)

    kk = torch.matmul(k_c, k_c.transpose(-1, -2))
    eye = torch.eye(c, device=device, dtype=torch.float32)
    lhs = eye + kk * b_c.unsqueeze(-1) * decay_strict

    rhs_v = v_c * b_c.unsqueeze(-1)
    exp_g_cum = torch.exp(g_cum)
    rhs_k = k_c * (b_c * exp_g_cum).unsqueeze(-1)
    rhs = torch.cat([rhs_v, rhs_k], dim=-1)

    sol = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)
    u_v = sol[..., :d_v]
    w_k = sol[..., d_v:]

    qk = torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_causal
    q_scaled = q_c * exp_g_cum.unsqueeze(-1)
    g_end = g_cum[..., -1:]
    k_to_end = k_c * torch.exp((g_end - g_cum).clamp(max=0.0)).unsqueeze(-1)
    chunk_decay = torch.exp(g_end.squeeze(-1))

    state = torch.zeros((bsz, n_heads, d_v, d_k), device=device, dtype=torch.float32)
    outs = []
    for ci in range(n_chunks):
        u_ci = u_v[:, :, ci] - torch.matmul(w_k[:, :, ci], state.transpose(-1, -2))
        o_ci = torch.matmul(q_scaled[:, :, ci], state.transpose(-1, -2)) + torch.matmul(qk[:, :, ci], u_ci)
        outs.append(o_ci)
        state = state * chunk_decay[:, :, ci].unsqueeze(-1).unsqueeze(-1) + torch.matmul(
            u_ci.transpose(-1, -2), k_to_end[:, :, ci]
        )

    o_exp = torch.stack(outs, dim=2).reshape(bsz, n_heads, t_pad, d_v)[:, :, :t_raw, :]
    o_tok = o_exp[:, :, u_steps - 1 :: u_steps, :]
    return o_tok.transpose(1, 2).contiguous()


class _BreadginGdpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta):
        q_bf = q.to(torch.bfloat16).contiguous()
        k_bf = k.to(torch.bfloat16).contiguous()
        v_bf = v.to(torch.bfloat16).contiguous()
        g_f32 = g.float().contiguous()
        b_f32 = beta.float().contiguous()
        out, s_ckpt = breadgin_train_ops.gdp_wy_fwd(q_bf, k_bf, v_bf, g_f32, b_f32)
        ctx.save_for_backward(q_bf, k_bf, v_bf, g_f32, b_f32, s_ckpt)
        ctx.orig_dtypes = (q.dtype, k.dtype, v.dtype, g.dtype, beta.dtype)
        return out.to(q.dtype)

    @staticmethod
    def backward(ctx, dO):
        q_bf, k_bf, v_bf, g_f32, b_f32, s_ckpt = ctx.saved_tensors
        dQ, dK, dV, dG, dB = breadgin_train_ops.gdp_wy_bwd(
            q_bf, k_bf, v_bf, g_f32, b_f32, s_ckpt, dO.to(torch.bfloat16).contiguous()
        )
        dq_t, dk_t, dv_t, dg_t, db_t = ctx.orig_dtypes
        return dQ.to(dq_t), dK.to(dk_t), dV.to(dv_t), dG.to(dg_t), dB.to(db_t)


def check_config(name, B, S, H, U, dk, dv, dev):
    torch.manual_seed(42 + U * 100 + dk + dv)
    q = (torch.randn(B, S, H, dk, device=dev) * 0.5).to(torch.bfloat16)
    k = (torch.randn(B, S, H, U, dk, device=dev) * 0.5).to(torch.bfloat16)
    v = (torch.randn(B, S, H, U, dv, device=dev) * 0.5).to(torch.bfloat16)
    g = -torch.rand(B, S, H, device=dev, dtype=torch.float32) * 0.15 - 0.01
    beta = torch.rand(B, S, H, U, device=dev, dtype=torch.float32) * 0.45 + 0.05
    dO = (torch.randn(B, S, H, dv, device=dev) * 0.25).to(torch.bfloat16)

    # Reference FP32 autograd
    qr = q.float().detach().requires_grad_(True)
    kr = k.float().detach().requires_grad_(True)
    vr = v.float().detach().requires_grad_(True)
    gr = g.float().detach().requires_grad_(True)
    br = beta.float().detach().requires_grad_(True)
    o_ref = gdp_chunked_wy_ref(qr, kr, vr, gr, br, chunk_size=48 if U == 3 else (64 if U == 2 else 32))
    dQr, dKr, dVr, dGr, dBr = torch.autograd.grad(o_ref, (qr, kr, vr, gr, br), grad_outputs=dO.float())

    # BreadGin SM80 Tensor-Core CUDA op
    qg = q.detach().clone().requires_grad_(True)
    kg = k.detach().clone().requires_grad_(True)
    vg = v.detach().clone().requires_grad_(True)
    gg = g.detach().clone().requires_grad_(True)
    bg = beta.detach().clone().requires_grad_(True)
    o_got = _BreadginGdpFn.apply(qg, kg, vg, gg, bg)
    dQg, dKg, dVg, dGg, dBg = torch.autograd.grad(o_got, (qg, kg, vg, gg, bg), grad_outputs=dO)

    # Determinism check (2nd call must be 100% bit-identical!)
    o_got2 = _BreadginGdpFn.apply(qg, kg, vg, gg, bg)
    dQg2, dKg2, dVg2, dGg2, dBg2 = torch.autograd.grad(o_got2, (qg, kg, vg, gg, bg), grad_outputs=dO)
    det_ok = (
        torch.equal(o_got, o_got2)
        and torch.equal(dQg, dQg2)
        and torch.equal(dKg, dKg2)
        and torch.equal(dVg, dVg2)
        and torch.equal(dGg, dGg2)
        and torch.equal(dBg, dBg2)
    )

    print(f"\n=== {name} (B={B}, S={S}, H={H}, U={U}, dv={dv}) | bit-deterministic={det_ok} ===")
    all_ok = det_ok
    for lbl, got, ref in [
        ("O", o_got, o_ref),
        ("dQ", dQg, dQr),
        ("dK", dKg, dKr),
        ("dV", dVg, dVr),
        ("dG", dGg, dGr),
        ("dBeta", dBg, dBr),
    ]:
        mad = (got.float() - ref).abs().max().item()
        rel = mad / max(ref.abs().max().item(), 1e-8)
        cos = F.cosine_similarity(got.float().reshape(1, -1), ref.reshape(1, -1)).item()
        passed = cos > 0.999 and rel < 0.05
        all_ok = all_ok and passed
        print(f"  {lbl:6s}: max_abs={mad:.3e}  rel={rel:.3e}  cos={cos:.6f} -> {'PASS' if passed else 'FAIL'}")
    return all_ok


def bench_speed(dev):
    print("\n=== Speed Benchmark (S=2048, 1 layer fwd + bwd) ===")
    for name, H, U, dk, dv, n_layers in [
        ("Dory2.0-4B (k=2, 38L)", 96, 3, 64, 32, 38),
        ("Dory2.0-4B (k=4, 62L)", 96, 3, 64, 32, 62),
        ("NemoChonk-95B (32L)", 24, 3, 128, 64, 32),
        ("Qwen4-35B GDN (30L)", 32, 1, 128, 128, 30),
    ]:
        S = 2048
        q = torch.randn(1, S, H, dk, device=dev, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, S, H, U, dk, device=dev, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(1, S, H, U, dv, device=dev, dtype=torch.bfloat16, requires_grad=True)
        g = (-torch.rand(1, S, H, device=dev, dtype=torch.float32) * 0.15).requires_grad_(True)
        b = (torch.rand(1, S, H, U, device=dev, dtype=torch.float32) * 0.4 + 0.1).requires_grad_(True)
        # Warmup
        for _ in range(3):
            o = _BreadginGdpFn.apply(q, k, v, g, b)
            o.sum().backward()
            q.grad = k.grad = v.grad = g.grad = b.grad = None
        torch.cuda.synchronize()
        iters = 10
        t0 = time.perf_counter()
        for _ in range(iters):
            o = _BreadginGdpFn.apply(q, k, v, g, b)
        torch.cuda.synchronize()
        t_fwd = (time.perf_counter() - t0) * 1000.0 / iters
        t1 = time.perf_counter()
        for _ in range(iters):
            o = _BreadginGdpFn.apply(q, k, v, g, b)
            o.sum().backward()
            q.grad = k.grad = v.grad = g.grad = b.grad = None
        torch.cuda.synchronize()
        t_tot = (time.perf_counter() - t1) * 1000.0 / iters
        t_bwd = t_tot - t_fwd
        tot_model_s = t_tot * n_layers / 1000.0
        print(f"  {name:24s}: 1L fwd={t_fwd:5.2f}ms  bwd={t_bwd:5.2f}ms  tot={t_tot:5.2f}ms  -> {n_layers}L = {tot_model_s:.3f}s/trace!")


def main():
    dev = torch.device("cuda:0")
    ok = True
    ok &= check_config("Dory 2.0-4B REAL (DK=64, DV=32, aligned)", 1, 128, 8, 3, 64, 32, dev)
    ok &= check_config("Dory 2.0-4B REAL (DK=64, DV=32, S=100, B=2)", 2, 100, 8, 3, 64, 32, dev)
    ok &= check_config("NemoChonk-95B (DK=128, DV=64, aligned)", 1, 128, 8, 3, 128, 64, dev)
    ok &= check_config("NemoChonk-95B (DK=128, DV=64, S=137)", 1, 137, 8, 3, 128, 64, dev)
    ok &= check_config("Qwen4 GDN (HH=1, DK=128, DV=128, S=150)", 1, 150, 8, 1, 128, 128, dev)
    ok &= check_config("2-HH Standard (HH=2, DK=128, DV=64, S=128)", 1, 128, 8, 2, 128, 64, dev)
    ok &= check_config("2-HH Compact (HH=2, DK=64, DV=32, S=100)", 1, 100, 8, 2, 64, 32, dev)
    bench_speed(dev)
    if not ok:
        print("\nFAIL: T1-GDP gradcheck FAILED!")
        sys.exit(1)
    print("\nPASS: ALL 7 T1-GDP gradchecks + bit-determinism PASSED!")


if __name__ == "__main__":
    main()
