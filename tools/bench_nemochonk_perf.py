#!/usr/bin/env python3
"""Repeatable single-stream & concurrent benchmark for NemoChonk-Nano-95B."""
import argparse
import concurrent.futures
import hashlib
import json
import time
import urllib.request


def req_chat(url, model, prompt, max_tokens, temperature, reasoning_effort="low", seed=None, min_p=None, rep_penalty=None):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "reasoning_effort": reasoning_effort,
    }
    if seed is not None:
        body["seed"] = seed
    if min_p is not None:
        body["min_p"] = min_p
    if rep_penalty is not None:
        body["repetition_penalty"] = rep_penalty

    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    text_parts = []
    reasoning_parts = []
    usage = None
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                r = delta.get("reasoning_content")
                if c or r:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
                    if c:
                        text_parts.append(c)
                    if r:
                        reasoning_parts.append(r)
    t1 = time.perf_counter()
    total_s = t1 - t0
    ttft = ttft if ttft is not None else total_s
    decode_s = max(total_s - ttft, 1e-6)
    comp_toks = (usage or {}).get("completion_tokens") or chunks
    full_out = "".join(reasoning_parts) + "\n---\n" + "".join(text_parts)
    md5 = hashlib.md5(full_out.encode("utf-8")).hexdigest()[:12]
    # Note: first token is emitted at ttft, remaining (comp_toks - 1) over decode_s
    dec_tps = max(comp_toks - 1, 1) / decode_s
    e2e_tps = comp_toks / max(total_s, 1e-6)
    return {
        "comp_toks": comp_toks,
        "ttft_ms": ttft * 1000.0,
        "decode_s": decode_s,
        "total_s": total_s,
        "dec_tps": dec_tps,
        "e2e_tps": e2e_tps,
        "md5": md5,
        "preview": ("".join(text_parts) or "".join(reasoning_parts))[:80].replace("\n", " "),
    }


def get_telemetry(url):
    with urllib.request.urlopen(f"{url}/api/telemetry", timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def reset_telemetry(url):
    req = urllib.request.Request(f"{url}/api/telemetry/reset", data=b"", method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        resp.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="breadchonk-nano-95b")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--skip-concurrent", action="store_true")
    ap.add_argument("--conc-8", action="store_true")
    ap.add_argument("--prefill-kb", type=str, default="", help="Comma-separated cold prefill sizes in K tokens (e.g. '16,64')")
    args = ap.parse_args()

    # Warmup (capture CUDA graphs)
    _ = req_chat(args.url, args.model, "Count from 1 to 10.", 32, 0.0, "low")
    _ = req_chat(args.url, args.model, "Say hi.", 32, 0.6, "low", seed=42, min_p=0.05)

    cases = [
        ("greedy_code", "Write a clean Python implementation of a Red-Black Tree with insert and search methods, no extra prose.", 0.0, "low", None, None, None),
        ("greedy_reason", "Prove that there are infinitely many primes congruent to 3 mod 4.", 0.0, "high", None, None, None),
        ("sampled_t06", "Write a vivid short story about a lighthouse keeper discovering a radio signal from beneath the ocean.", 0.6, "low", 42, 0.05, None),
        ("sampled_t10", "Explain the intuition behind quantum entanglement using three distinct everyday analogies.", 1.0, "low", 42, 0.005, None),
        ("sampled_rep", "Write a technical essay on why memory bandwidth dominates LLM token generation on modern GPUs.", 0.6, "low", 42, 0.05, 1.08),
    ]

    results = {}
    for name, prompt, temp, effort, seed, min_p, rep in cases:
        reset_telemetry(args.url)
        r = req_chat(args.url, args.model, prompt, args.max_tokens, temp, effort, seed, min_p, rep)
        tel = get_telemetry(args.url)
        stages_ms = [round(s["last_step_ms"], 2) for s in tel.get("stages", [])]
        r["mean_tok_per_step"] = tel.get("dflash2_mean_tok_per_step", 0.0)
        r["stages_cum_ms"] = stages_ms
        results[name] = r
        print(
            f"{name:15s} | toks={r['comp_toks']:3d} | dec={r['dec_tps']:6.2f} tok/s | "
            f"e2e={r['e2e_tps']:6.2f} | ttft={r['ttft_ms']:6.1f}ms | "
            f"tok/step={r['mean_tok_per_step']:.2f} | stages={stages_ms} | md5={r['md5']}"
        )

    if not args.skip_concurrent:
        conc_grid = [(4, 0.0), (4, 0.6)]
        if args.conc_8:
            conc_grid += [(8, 0.0), (8, 0.6)]
        for n, temp in conc_grid:
            reset_telemetry(args.url)
            prompts = [
                f"Write a detailed Python function #{i} that implements merge sort with comments and unit tests."
                for i in range(n)
            ]
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
                futs = [
                    ex.submit(req_chat, args.url, args.model, p, 200, temp, "low", 42 + i if temp > 0 else None, 0.05 if temp > 0 else None)
                    for i, p in enumerate(prompts)
                ]
                outs = [f.result() for f in futs]
            wall = time.perf_counter() - t0
            tot_toks = sum(o["comp_toks"] for o in outs)
            agg_tps = tot_toks / wall
            per_stream = [round(o["dec_tps"], 1) for o in outs]
            key = f"conc_{n}u_t{int(temp*10)}"
            results[key] = {"agg_tps": round(agg_tps, 2), "wall_s": round(wall, 3), "tot_toks": tot_toks, "per_stream": per_stream}
            print(f"{key:15s} | agg={agg_tps:6.2f} tok/s | wall={wall:.2f}s | toks={tot_toks} | per_stream={per_stream}")

    if args.prefill_kb:
        base_para = (
            "Memory bandwidth, tensor core utilization, sparse attention indexing, and multi-GPU "
            "pipeline scheduling determine end-to-end LLM inference speed across long contexts. "
        )
        for kb_str in args.prefill_kb.split(","):
            kb_str = kb_str.strip()
            if not kb_str:
                continue
            target_k = int(kb_str)
            # ~20 tokens per para, unique prefix per target_k so it is 100% cold (zero cache hit)
            n_rep = max(1, (target_k * 1000) // 20)
            prompt = f"[cold-bench-{target_k}k-{int(time.time())}] " + (base_para * n_rep) + "\nSummarize the core theme in 2 sentences."
            reset_telemetry(args.url)
            r = req_chat(args.url, args.model, prompt, 64, 0.0, "low")
            tel = get_telemetry(args.url)
            pref_toks = tel.get("total_prefilled_tokens", target_k * 1000)
            pref_tps = pref_toks / max(r["ttft_ms"] / 1000.0, 1e-6)
            key = f"prefill_{target_k}k"
            results[key] = {
                "prefill_toks": pref_toks,
                "ttft_ms": round(r["ttft_ms"], 1),
                "prefill_tps": round(pref_tps, 1),
                "dec_tps": round(r["dec_tps"], 2),
                "tok_per_step": tel.get("dflash2_mean_tok_per_step", 0.0),
            }
            print(
                f"{key:15s} | ptoks={pref_toks:7d} | ttft={r['ttft_ms']:7.1f}ms | "
                f"prefill={pref_tps:7.1f} tok/s | dec@{target_k}K={r['dec_tps']:6.2f} tok/s | "
                f"tok/step={tel.get('dflash2_mean_tok_per_step', 0.0):.2f}"
            )

    print("\nJSON_SUMMARY:" + json.dumps(results))


if __name__ == "__main__":
    main()
