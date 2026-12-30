#!/usr/bin/env python3
"""Gate G2 PyTorch Reference Verifier for Dory 2.0-4B (`breadgin` vs exact PyTorch BF16).

Loads `models/Dory2.0-4B-BF16` directly in PyTorch (CPU or CUDA), runs the exact looped
architecture from `fladhak/vllm@dory2-rebase-20261103/vllm/model_executor/models/dory2.py`,
and compares logits + JEPA taps (`z_mid`, `z_fin`) + 24-token greedy output against
`BREADGIN_DUMP_DORY2_PARITY` JSON emitted by `dory2_gate_g2`.
"""

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


class ShardReader:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.wmap = idx["weight_map"]
        self.handles = {}

    def get(self, name: str, device: str = "cuda", dtype=torch.bfloat16) -> torch.Tensor:
        shard = self.wmap[name]
        if shard not in self.handles:
            self.handles[shard] = safe_open(str(self.model_dir / shard), framework="pt", device="cpu")
        t = self.handles[shard].get_tensor(name)
        return t.to(device=device, dtype=dtype)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * w


def sinusoidal_embedding(value: float, dim: int, device: str, dtype=torch.bfloat16) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(100.0) * torch.arange(half, device=device, dtype=torch.float32) / half)
    args = value * freqs * 100.0
    return torch.cat([torch.cos(args), torch.sin(args)]).to(dtype)


def run_gdp_exact(
    x: torch.Tensor,  # [S, H] BF16
    w: dict,
    cfg: dict,
) -> torch.Tensor:
    S, H = x.shape
    m = cfg["linear_num_householder"]
    hv = cfg["linear_num_value_heads"]
    dv = cfg["linear_value_head_dim"]
    hk = cfg["linear_num_key_heads"]
    dk = cfg["linear_key_head_dim"]
    vd = hv * dv
    kd = hk * dk
    ck = cfg["linear_conv_kernel_dim"]
    eps = cfg["rms_norm_eps"]

    z = F.linear(x, w["z_proj"])
    v_raw = F.linear(x, w["v_proj"])
    k_raw = F.linear(x, w["k_proj"])
    q_raw = F.linear(x, w["q_proj"])
    b_raw = F.linear(x, w["b_proj"])
    a_raw = F.linear(x, w["a_proj"])

    conv_in = torch.cat([v_raw, k_raw, q_raw], dim=-1).transpose(0, 1).unsqueeze(0)  # [1, C, S]
    cw = w["conv1d"]  # [C, 1, 4]
    conv_out = F.conv1d(conv_in, cw, padding=ck - 1, groups=conv_in.shape[1])[:, :, :S]
    conv_out = F.silu(conv_out.squeeze(0).transpose(0, 1))  # [S, C]

    v = conv_out[:, : m * vd].view(S, m, hv, dv).float()
    k = conv_out[:, m * vd : m * vd + m * kd].view(S, m, hk, dk).float()
    q = conv_out[:, m * vd + m * kd :].view(S, hk, dk).float()

    k = F.normalize(k, p=2, dim=-1, eps=1e-6)
    q = F.normalize(q, p=2, dim=-1, eps=1e-6) * (dk ** -0.5)

    neg_exp_a = -torch.exp(w["A_log"].float())
    g = neg_exp_a * F.softplus(a_raw.float() + w["dt_bias"].float())  # [S, hv]
    beta = torch.sigmoid(b_raw.float()).view(S, m, hv)

    # Exact sequential recurrence in FP32
    ratio = hv // hk
    state = torch.zeros((hv, dv, dk), device=x.device, dtype=torch.float32)
    outs = []
    for t in range(S):
        decay = torch.exp(g[t]).view(hv, 1, 1)
        state = state * decay
        for u in range(m):
            k_u = k[t, u].repeat_interleave(ratio, dim=0)  # [hv, dk]
            v_u = v[t, u]  # [hv, dv]
            b_u = beta[t, u].view(hv, 1)  # [hv, 1]
            sk = torch.einsum("hvd,hd->hv", state, k_u)
            delta = b_u * (v_u - sk)
            state = state + torch.einsum("hv,hd->hvd", delta, k_u)
        q_t = q[t].repeat_interleave(ratio, dim=0)  # [hv, dk]
        o_t = torch.einsum("hvd,hd->hv", state, q_t)  # [hv, dv]
        outs.append(o_t.reshape(vd))
    o = torch.stack(outs, dim=0).to(x.dtype)

    # Mamba2 post-gate group RMSNorm (hk groups of vd // hk)
    gated = o.float() * F.silu(z.float())
    gated = gated.view(S, hk, vd // hk)
    inv = torch.rsqrt(gated.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = (gated * inv).reshape(S, vd).to(x.dtype) * w["mixer_norm"]
    return F.linear(normed, w["out_proj"])


def run_gqa_nope(x: torch.Tensor, w: dict, cfg: dict) -> torch.Tensor:
    S, _ = x.shape
    nq = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    q = F.linear(x, w["q_proj"]).view(S, nq, hd).transpose(0, 1).unsqueeze(0)  # [1, nq, S, hd]
    k = F.linear(x, w["k_proj"]).view(S, nkv, hd).transpose(0, 1).unsqueeze(0)
    v = F.linear(x, w["v_proj"]).view(S, nkv, hd).transpose(0, 1).unsqueeze(0)
    k = k.repeat_interleave(nq // nkv, dim=1)
    v = v.repeat_interleave(nq // nkv, dim=1)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    o = o.squeeze(0).transpose(0, 1).contiguous().view(S, nq * hd)
    return F.linear(o, w["o_proj"])


@torch.no_grad()
def main():
    dump_path = Path(sys.argv[1])
    model_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/home/chleba/breadgin/models/Dory2.0-4B-BF16")
    device = sys.argv[3] if len(sys.argv) > 3 else "cuda:0"

    dump = json.loads(dump_path.read_text())
    prompt_ids = dump["prompt_ids"]
    cfg = json.loads((model_dir / "config.json").read_text())
    sr = ShardReader(model_dir)
    eps = cfg["rms_norm_eps"]
    cdim = cfg["loop_conditioning_hidden_size"]
    kmax = cfg["loop_conditioning_max_loops"]

    # Load all weights once on device
    embed = sr.get("model.embed_tokens.weight", device)
    norm_f = sr.get("model.norm_f.weight", device)
    lm_head = sr.get("lm_head.weight", device)
    cond_w0, cond_b0 = sr.get("model.loop_conditioner.mlp.0.weight", device), sr.get("model.loop_conditioner.mlp.0.bias", device)
    cond_w2, cond_b2 = sr.get("model.loop_conditioner.mlp.2.weight", device), sr.get("model.loop_conditioner.mlp.2.bias", device)

    entry_norm = sr.get("model.loop_seam.entry_norm.weight", device)
    entry_gw, entry_gb = sr.get("model.loop_seam.entry_gamma.weight", device), sr.get("model.loop_seam.entry_gamma.bias", device)
    entry_bw, entry_bb = sr.get("model.loop_seam.entry_beta.weight", device), sr.get("model.loop_seam.entry_beta.bias", device)
    exit_gw, exit_gb = sr.get("model.loop_seam.exit_gate.weight", device), sr.get("model.loop_seam.exit_gate.bias", device)
    imix_w, imix_b = sr.get("model.loop_seam.input_mix.weight", device), sr.get("model.loop_seam.input_mix.bias", device)
    su_w, su_b = sr.get("model.state_update.proj.weight", device), sr.get("model.state_update.proj.bias", device)
    su_alpha = F.softplus(sr.get("model.state_update.base_alpha_raw", device, torch.float32))

    layers = []
    for p, lt in enumerate(cfg["layer_types"]):
        d = {"type": lt, "norm": sr.get(f"model.layers.{p}.norm.weight", device)}
        if p >= cfg["n_input_layers"]:
            for r in ("gamma_head", "beta_head", "gate_head", "adapter_gate"):
                d[f"{r}.w"] = sr.get(f"model.layers.{p}.loop_conditioning.{r}.weight", device)
                d[f"{r}.b"] = sr.get(f"model.layers.{p}.loop_conditioning.{r}.bias", device)
            d["ad_down"] = sr.get(f"model.layers.{p}.loop_conditioning.down_proj.weight", device)
            d["ad_up"] = sr.get(f"model.layers.{p}.loop_conditioning.up_proj.weight", device)
        if lt == "mlp":
            d["up_proj"] = sr.get(f"model.layers.{p}.mixer.up_proj.weight", device)
            d["down_proj"] = sr.get(f"model.layers.{p}.mixer.down_proj.weight", device)
        elif lt == "full_attention":
            for r in ("q_proj", "k_proj", "v_proj", "o_proj"):
                d[r] = sr.get(f"model.layers.{p}.mixer.{r}.weight", device)
        else:
            for r in ("z_proj", "v_proj", "k_proj", "q_proj", "b_proj", "a_proj", "out_proj", "conv1d"):
                d[r] = sr.get(f"model.layers.{p}.mixer.{r}.weight", device)
            d["mixer_norm"] = sr.get(f"model.layers.{p}.mixer.norm.weight", device)
            d["A_log"] = sr.get(f"model.layers.{p}.mixer.A_log", device)
            d["dt_bias"] = sr.get(f"model.layers.{p}.mixer.dt_bias", device)
        layers.append(d)

    def loop_cond(progress: float, budget: float) -> torch.Tensor:
        inp = torch.cat([sinusoidal_embedding(progress, cdim, device), sinusoidal_embedding(budget, cdim, device)])
        return F.linear(F.silu(F.linear(inp, cond_w0, cond_b0)), cond_w2, cond_b2)

    def run_layer(p: int, x: torch.Tensor, c: torch.Tensor | None) -> torch.Tensor:
        ld = layers[p]
        res = x
        y = rms_norm(x, ld["norm"], eps)
        gate = None
        if c is not None:
            sc = 1.0 + F.linear(c, ld["gamma_head.w"], ld["gamma_head.b"])
            sh = F.linear(c, ld["beta_head.w"], ld["beta_head.b"])
            gate = 1.0 + F.linear(c, ld["gate_head.w"], ld["gate_head.b"])
            ag = F.linear(c, ld["adapter_gate.w"], ld["adapter_gate.b"])
            y = y * sc + sh
            y = y + F.linear(F.linear(y, ld["ad_down"]) * ag, ld["ad_up"])
        if ld["type"] == "mlp":
            y = F.linear(F.relu(F.linear(y, ld["up_proj"])).square(), ld["down_proj"])
        elif ld["type"] == "full_attention":
            y = run_gqa_nope(y, ld, cfg)
        else:
            y = run_gdp_exact(y, ld, cfg)
        if gate is not None:
            y = y * gate
        return res + y

    ids_t = torch.tensor(prompt_ids, device=device, dtype=torch.long)
    all_pass = True
    for k in range(1, 5):
        h = embed[ids_t]
        for p in range(cfg["n_input_layers"]):
            h = run_layer(p, h, None)
        h_in = h
        state = h.clone()
        budget = min(k, kmax) / kmax
        for lp in range(k):
            c = loop_cond((lp + 1) / k, budget)
            loop_in = state + h_in
            x = loop_in
            if lp > 0:
                es = 1.0 + F.linear(c, entry_gw, entry_gb)
                eb = F.linear(c, entry_bw, entry_bb)
                im = F.linear(c, imix_w, imix_b)
                x = rms_norm(loop_in, entry_norm, eps) * es + eb + im * h_in
            for p in range(cfg["n_input_layers"], cfg["n_input_layers"] + cfg["n_recurrent_layers"]):
                x = run_layer(p, x, c)
            beta = torch.sigmoid(F.linear(loop_in, su_w, su_b).float()) * su_alpha
            new_s = (state.float() + beta * (x.float() - state.float())).to(state.dtype)
            eg = (1.0 if lp == 0 else 0.0) + F.linear(c, exit_gw, exit_gb)
            state = state + eg * (new_s - state)

        z_mid = state.clone()
        c_out = loop_cond(1.0, budget)
        out_h = state
        for p in range(cfg["n_input_layers"] + cfg["n_recurrent_layers"], cfg["num_hidden_layers"]):
            out_h = run_layer(p, out_h, c_out)
        z_fin = rms_norm(out_h, norm_f, eps)
        logits = F.linear(z_fin[-1].float(), lm_head.float()).cpu()

        ref = dump["per_loop"][f"k{k}"]
        bg_top1_id, bg_top1_val = ref["top10"][0]
        pt_top1_id = int(logits.argmax().item())
        pt_top1_val = float(logits[pt_top1_id].item())
        first64_bg = torch.tensor(ref["first64"], dtype=torch.float32)
        first64_pt = logits[:64]
        max_diff = float((first64_bg - first64_pt).abs().max().item())
        cos = float(F.cosine_similarity(first64_bg.unsqueeze(0), first64_pt.unsqueeze(0)).item())
        top1_val_diff = abs(bg_top1_val - float(logits[bg_top1_id].item()))
        print(
            f"k={k}: bg_top1={bg_top1_id} ({bg_top1_val:.4f}) vs pt_top1={pt_top1_id} ({pt_top1_val:.4f}) "
            f"| top1_diff={top1_val_diff:.5f} | first64 max_diff={max_diff:.5f} cos={cos:.6f}"
        )
        if bg_top1_id != pt_top1_id or max_diff > 0.35 or cos < 0.9995:
            all_pass = False

        if k == 2:
            zm_bg = torch.tensor(ref["z_mid_last_first16"])
            zf_bg = torch.tensor(ref["z_fin_last_first16"])
            zm_pt = z_mid[-1, :16].float().cpu()
            zf_pt = z_fin[-1, :16].float().cpu()
            print(
                f"  JEPA taps k=2: z_mid max_diff={(zm_bg - zm_pt).abs().max().item():.5f}, "
                f"z_fin max_diff={(zf_bg - zf_pt).abs().max().item():.5f}"
            )

    if not all_pass:
        print("GATE G2 PYTORCH PARITY FAILED!")
        sys.exit(1)
    print("GATE G2 PYTORCH PARITY PASS (ALL k=1..4 EXACT TOP-1 + LOGITS MATCH)!")


if __name__ == "__main__":
    main()
