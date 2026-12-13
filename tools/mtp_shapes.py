#!/usr/bin/env python3
"""Dump all mtp.* tensor names/shapes/dtypes from the Qwen4 w4a16 shards.

Stdlib only: reads the safetensors header (8-byte LE u64 length + JSON).
Usage: python3 tools/mtp_shapes.py [models/Qwen4-35B-A3B-GPTQ-Int4]
"""
import json
import os
import struct
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "models/Qwen4-35B-A3B-GPTQ-Int4"

rows = []
for fname in sorted(os.listdir(root)):
    if not fname.endswith(".safetensors"):
        continue
    path = os.path.join(root, fname)
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen))
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if ".mtp." in name or name.startswith("mtp."):
            rows.append((name, info["shape"], info["dtype"], fname))

rows.sort()
for name, shape, dtype, fname in rows:
    print(f"{name:75s} {str(shape):28s} {dtype:6s} {fname}")
print(f"\ntotal: {len(rows)} mtp tensors")
