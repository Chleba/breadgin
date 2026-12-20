#!/usr/bin/env python3
"""Official AIME 2025 (30 Olympiad Math Problems) Head-to-Head Benchmark Runner.

Downloads official `math-ai/aime25/test.jsonl` (AIME 2025 I & II, 30 problems, integer answers 0..999)
and compares multiple models/modes (e.g. `glm-5.3-flash@high` vs `glm-5.3-flash-pro@high`)
against our OpenAI-compatible `breadgin` server.
"""
import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
import urllib.request

AIME25_URL = "https://huggingface.co/datasets/math-ai/aime25/resolve/main/test.jsonl"
CACHE_PATH = "/tmp/aime25_test.jsonl"

SYSTEM_PROMPT = (
    "You are an International Mathematical Olympiad (IMO) gold medalist. "
    "Solve the AIME problem carefully and rigorously. Every AIME answer is an integer "
    "from 0 to 999 inclusive. Show your final integer answer clearly inside \\boxed{N}."
)


def load_aime25() -> list[dict]:
    if not os.path.exists(CACHE_PATH):
        req = urllib.request.Request(AIME25_URL, headers={"User-Agent": "breadgin-bench"})
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
        with open(CACHE_PATH, "wb") as f:
            f.write(raw)
    with open(CACHE_PATH, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_boxed(text: str) -> list[str]:
    """Extract all \\boxed{...} payloads with balanced brace parsing."""
    results = []
    idx = 0
    marker = "\\boxed{"
    while True:
        pos = text.find(marker, idx)
        if pos == -1:
            break
        start = pos + len(marker)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            results.append(text[start : i - 1].strip())
        idx = i
    return results


def parse_aime_int(text: str) -> int | None:
    if not text:
        return None

    def clean_int(s: str) -> int | None:
        s = s.strip()
        s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
        s = s.replace(",", "").replace("$", "").replace(" ", "")
        # Exact integer (allow leading zeros like 042)
        m = re.fullmatch(r"0*(\d{1,4})", s)
        if m:
            val = int(m.group(1))
            if 0 <= val <= 999:
                return val
        # Fraction that simplifies to integer? (rare)
        nums = re.findall(r"\b0*(\d{1,3})\b", s)
        if nums:
            val = int(nums[-1])
            if 0 <= val <= 999:
                return val
        return None

    boxed = extract_boxed(text)
    for b in reversed(boxed):
        v = clean_int(b)
        if v is not None:
            return v

    # Fallback patterns: "final answer is 123", "Answer: 123"
    for pat in [
        r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\$?\\?boxed\{?(\d{1,3})\}?\$?",
        r"(?:therefore|thus|hence)[^.\n]{0,80}\b(\d{1,3})\b",
    ]:
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            val = int(matches[-1])
            if 0 <= val <= 999:
                return val

    # Last standalone 0..999 integer near the end of output
    tail = text[-400:]
    nums = re.findall(r"\b(\d{1,3})\b", tail)
    if nums:
        val = int(nums[-1])
        if 0 <= val <= 999:
            return val
    return None


def query_model(base_url: str, model: str, effort: str, problem: str, max_tokens: int) -> tuple[str, str, float, int]:
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"{problem}\n\nProvide your final integer answer inside \\boxed{{}}.",
            },
        ],
        "temperature": 0.0,
        "reasoning_effort": effort,
        "enable_thinking": True,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=900) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = d["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    comp_toks = d.get("usage", {}).get("completion_tokens", 0)
    return content, reasoning, dt, comp_toks


def eval_model(
    base_url: str,
    model_spec: str,
    tasks: list[dict],
    concurrency: int,
    max_tokens: int,
) -> dict:
    if "@" in model_spec:
        model, effort = model_spec.split("@", 1)
    else:
        model, effort = model_spec, "high"

    print(
        f"\n=== Running AIME 2025 ({len(tasks)} problems) on {model} (effort={effort}, max_tokens={max_tokens}, conc={concurrency}) ===",
        flush=True,
    )
    t_all = time.perf_counter()
    results = {}
    passed = 0

    def run_one(row: dict):
        pid = str(row["id"])
        gold = int(str(row["answer"]).strip())
        try:
            content, reasoning, dt, toks = query_model(base_url, model, effort, row["problem"], max_tokens)
            pred = parse_aime_int(content)
            if pred is None and reasoning:
                pred = parse_aime_int(reasoning)
            ok = pred == gold
            err = "" if ok else f"got={pred} exp={gold}"
        except Exception as e:
            pred, ok, dt, toks, err = None, False, 0.0, 0, str(e)[:200]
        return pid, gold, pred, ok, dt, toks, err

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(run_one, row) for row in tasks]
        done = 0
        for f in concurrent.futures.as_completed(futs):
            pid, gold, pred, ok, dt, toks, err = f.result()
            done += 1
            if ok:
                passed += 1
            results[pid] = {
                "gold": gold,
                "pred": pred,
                "passed": ok,
                "elapsed_s": round(dt, 2),
                "comp_tokens": toks,
                "error": err,
            }
            mark = "PASS" if ok else "FAIL"
            print(
                f"  [{done:2d}/{len(tasks)}] AIME25 #{pid:>2s}: {mark} (pred={pred}, gold={gold}) | {dt:6.1f}s | {toks:5d} tok | running={passed}/{done} ({100.0*passed/done:.1f}%)",
                flush=True,
            )

    wall = time.perf_counter() - t_all
    pct = 100.0 * passed / max(1, len(tasks))
    print(f"--> {model}@{effort}: {passed}/{len(tasks)} ({pct:.2f}%) in {wall:.1f}s", flush=True)
    return {
        "model": model,
        "effort": effort,
        "passed": passed,
        "total": len(tasks),
        "pass_rate_pct": round(pct, 2),
        "wall_s": round(wall, 1),
        "failed_ids": sorted([k for k, v in results.items() if not v["passed"]], key=lambda x: int(x)),
        "tasks": results,
    }


def main():
    ap = argparse.ArgumentParser(description="Official AIME 2025 Benchmark Runner")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--models", default="glm-5.3-flash@high,glm-5.3-flash-pro@high")
    ap.add_argument("--limit", type=int, default=30, help="Number of AIME 2025 problems (max 30)")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--out", default="evidence/aime2025-report.json")
    args = ap.parse_args()

    tasks = load_aime25()[: args.limit]
    report = {
        "benchmark": "Official AIME 2025 (math-ai/aime25, AIME I & II)",
        "num_tasks": len(tasks),
        "models": {},
    }

    for spec in [s.strip() for s in args.models.split(",") if s.strip()]:
        conc = 1 if ("-pro" in spec or "-verify" in spec) else args.concurrency
        report["models"][spec] = eval_model(args.base_url, spec, tasks, conc, args.max_tokens)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print("\n================ AIME 2025 SUMMARY ================", flush=True)
    for spec, res in report["models"].items():
        print(f"  {spec:30s}: {res['passed']:2d}/{res['total']} ({res['pass_rate_pct']:5.2f}%) in {res['wall_s']}s", flush=True)
    print(f"Saved report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
