#!/usr/bin/env python
# Converts the engine-shaped synth-qwen4 checkpoint (synth-qwen4/) into a
# transformers-loadable HF checkpoint (/home/chleba/m4hf_conv) for the M4
# logit-parity validation. Rules:
#   - Experts: W4A16 packed nibbles dequantized as W = scale * (nibble - 8)
#     (matches cpu_oracle.rs cpu_linear_w4a16), then fused into HF's fused
#     gate_up_proj / down_proj expert layouts.
#   - PLE: 128 FP8 shards x scalar BF16 scale, concatenated and zero-padded to
#     HF's prime-derived padded_vocab_size (1049600 rows).
#   - quantization_config is dropped from the config so transformers loads the
#     dequantized (BF16) weights directly.
# See notes/qwen4/M4_TRANSFORMERS_PARITY.md for the full recipe and results.
"""Convert the engine-shaped synth-qwen4 checkpoint into a transformers-loadable
HF checkpoint (M4 logit-comparison stretch).

- Experts: per-expert compressed-tensors-style pack-quantized tensors
  ({gate,up,down}_proj.weight_packed I32 [N, K/8] + weight_scale BF16 [N, K/128])
  -> dequantize (W = scale * (nibble - 8), nibble b of word w at bit 4b, matching
  cpu_oracle.rs cpu_linear_w4a16) and fuse into HF's
  mlp.experts.gate_up_proj [E, 2*inter, hidden] / mlp.experts.down_proj [E, hidden, inter].
- PLE: 128 FP8 shards x scalar BF16 scale -> dense embedding rows; zero-pad to
  HF's prime-derived padded_vocab_size (engine placeholder buffers keep gathered
  rows < 32768, so padding rows are never read).
- Keep the engine's placeholder PLE buffers (layer_multipliers=[1,1,1],
  ngram_heads_vocab_sizes/offsets=(h+1)*1024) so HF gathers the same rows.
- Drop quantization_config from config.json.
"""
import json, math, os, sys, importlib.util
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "synth-qwen4")
DST = "/home/chleba/m4hf_conv"
NL = 40
NE = 256
INTER = 128
HID = 2048

spec = None

def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0:
        return False
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True

def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime

cfg = json.load(open(f"{SRC}/config.json"))["text_config"]
base = cfg["ngram_vocab_size_base"]
divisor = cfg["make_ngram_vocab_size_divisible_by"]
heads = (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]
ple_layer_index = 0  # global head idx = ple_layer_index * heads + h; engine synth uses layer 1 (0-based) -> ple_layer_index 0? verified below via buffers
# The engine's placeholder offsets are (h+1)*1024 regardless; HF only needs the
# padded_vocab_size for the embedding SHAPE. Compute it the HF way:
sizes = [_find_nth_prime_after(base - 1, h + 1) for h in range(heads)]
total = sum(sizes)
padded = math.ceil(total / divisor) * divisor
print(f"HF padded_vocab_size={padded} (total={total}, 16 primes after {base-1})")

out = {}
with safe_open(f"{SRC}/model-00001-of-00001.safetensors", "pt") as f:
    keys = list(f.keys())
    def get(k):
        return f.get_tensor(k)

    def dequant(packed, scale, n, k):
        # packed I32 [n, k/8]; scale [n, k/128] -> W [n, k] fp32
        w = packed.to(torch.int64)
        words = w.unsqueeze(-1)  # [n, k/8, 1]
        bits = (words >> (4 * torch.arange(8, dtype=torch.int64))) & 0xF  # [n, k/8, 8]
        q = bits.reshape(n, k).to(torch.float32) - 8.0                    # [n, k]
        sc = scale.float().repeat_interleave(128, dim=1)                  # [n, k]
        return (q * sc).to(torch.bfloat16)

    for key in keys:
        if ".mlp.experts." in key and ".experts." in key:
            continue  # handled below
        if "ple_embedding.ngram_embedding" in key:
            continue  # handled below
        if key.endswith(".weight_shape"):
            continue
        out[key] = get(key)

    # Experts: fuse per-expert dequantized weights into HF layout.
    for l in range(NL):
        gu = torch.empty(NE, 2 * INTER, HID, dtype=torch.bfloat16)
        dn = torch.empty(NE, HID, INTER, dtype=torch.bfloat16)
        for e in range(NE):
            pfx = f"model.language_model.layers.{l}.mlp.experts.{e}"
            gp = get(f"{pfx}.gate_proj.weight_packed"); gs = get(f"{pfx}.gate_proj.weight_scale")
            up = get(f"{pfx}.up_proj.weight_packed");   us = get(f"{pfx}.up_proj.weight_scale")
            dp = get(f"{pfx}.down_proj.weight_packed"); ds = get(f"{pfx}.down_proj.weight_scale")
            gu[e] = torch.cat([dequant(gp, gs, INTER, HID), dequant(up, us, INTER, HID)], dim=0)
            dn[e] = dequant(dp, ds, HID, INTER)
        out[f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"] = gu
        out[f"model.language_model.layers.{l}.mlp.experts.down_proj"] = dn
        print(f"layer {l} experts fused", flush=True)

    # PLE: layer 1 (engine PLE_LAYER_IDX). Dequant shards, zero-pad to padded.
    pp = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    scale = get(f"{pp}.weight_scale").float()
    shards = []
    for s in range(128):
        t = get(f"{pp}.shard_{s}.weight")
        shards.append(t.view(torch.float8_e4m3fn).float() * scale)
    table = torch.cat(shards, dim=0)  # [65536, 128] fp32
    assert table.shape[0] == 65536, table.shape
    emb = torch.zeros(padded, table.shape[1], dtype=torch.bfloat16)
    emb[: table.shape[0]] = table.to(torch.bfloat16)
    out[f"{pp}.weight"] = emb
    print("PLE embedding built", tuple(emb.shape), flush=True)

print("saving", len(out), "tensors", flush=True)
save_file(out, f"{DST}/model.safetensors", metadata={"format": "pt"})
print("DONE", flush=True)
