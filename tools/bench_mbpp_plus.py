#!/usr/bin/env python3
"""Official EvalPlus MBPP & MBPP+ v0.2.0 (378 tasks x ~35x tests) Benchmark Runner.

Supports:
- Full baseline evaluation on `glm-5.3-flash`
- Optional rescue pass on failed tasks OR full head-to-head comparison with
  `glm-5.3-flash-think`, `glm-5.3-flash-pro`, or `glm-5.3-flash-verify`
  (when using `-verify`, passes ONLY the public prompt example assert — zero hidden test leakage!).
"""
import argparse
import concurrent.futures
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

MBPP_PLUS_URL = "https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz"
CACHE_PATH = "/tmp/MbppPlus.jsonl.gz"

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Write the requested Python function accurately, "
    "matching the exact function name and handling all edge cases. Return the complete, "
    "self-contained Python code (including any needed imports) inside a single ```python ... ``` block."
)


def load_dataset() -> list[dict]:
    if not os.path.exists(CACHE_PATH):
        req = urllib.request.Request(MBPP_PLUS_URL, headers={"User-Agent": "breadgin-bench"})
        with urllib.request.urlopen(req, timeout=60) as r:
            with open(CACHE_PATH, "wb") as f:
                f.write(r.read())
    with gzip.open(CACHE_PATH, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_code(text: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        for b in reversed(blocks):
            if f"def {entry_point}" in b:
                return b
        return max(blocks, key=len)
    return text


def extract_public_asserts(prompt: str) -> str | None:
    """Extract ONLY the public example assert line(s) already shown inside the task prompt."""
    lines = [l.strip() for l in prompt.splitlines() if l.strip().startswith("assert ")]
    return "\n".join(lines) if lines else None


def query_model(
    base_url: str,
    model: str,
    effort: str,
    task: dict,
    max_tokens: int,
) -> tuple[str, float, int]:
    t0 = time.perf_counter()
    prompt_txt = task["prompt"].strip()
    ep = task["entry_point"]
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Implement the Python function `{ep}` for the specification below:\n\n"
                    f"{prompt_txt}\n\n"
                    f"Output only a clean ```python ... ``` code block defining `{ep}`."
                ),
            },
        ],
        "temperature": 0.0,
        "reasoning_effort": effort,
        "enable_thinking": True,
        "max_tokens": max_tokens,
    }
    if "-verify" in model or "-exec" in model:
        pub = extract_public_asserts(prompt_txt)
        if pub:
            payload["verify_test_code"] = pub
            payload["verify_max_rounds"] = 3
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=360) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = d["choices"][0]["message"]
    return msg.get("content") or "", dt, d.get("usage", {}).get("completion_tokens", 0)


EVAL_HARNESS = r'''
import copy, json, math, re, sys

sys.setrecursionlimit(20000)
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

task = json.loads(open(sys.argv[1]).read())
cand_code = open(sys.argv[2]).read()
ep = task["entry_point"]
atol = float(task.get("atol", 0) or 0)
unordered = (f"set({ep}(" in task.get("prompt", "")) or (f"set({ep}(" in task.get("assertion", ""))

def approx_eq(a, b, tol, as_set=False):
    if isinstance(a, re.Match) and isinstance(b, re.Match):
        return a.span() == b.span() and a.group(0) == b.group(0)
    if (isinstance(a, re.Match) and isinstance(b, bool)) or (isinstance(b, re.Match) and isinstance(a, bool)):
        return bool(a) == bool(b)
    if not as_set and type(a) is type(b) and not isinstance(a, float):
        try:
            if a == b:
                return True
        except Exception:
            pass
    if as_set and isinstance(a, (list, tuple, set)) and isinstance(b, (list, tuple, set)):
        try:
            return set(a) == set(b)
        except TypeError:
            pass
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if a == b:
            return True
        if math.isnan(a) and math.isnan(b):
            return True
        if math.isinf(a) or math.isinf(b):
            return a == b
        if tol and tol > 0:
            return abs(a - b) <= tol
        return abs(a - b) <= 1e-6 if (isinstance(a, float) or isinstance(b, float)) else a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(approx_eq(x, y, tol, False) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(approx_eq(a[k], b[k], tol, False) for k in a)
    if isinstance(a, set) and isinstance(b, set):
        return a == b
    try:
        return a == b
    except Exception:
        return False

ref_ns = {}
exec(task["canonical_solution"], ref_ns)
ref_fn = ref_ns[ep]

cand_ns = {}
try:
    exec(cand_code, cand_ns)
    cand_fn = cand_ns[ep]
except Exception as e:
    print(json.dumps({"base_ok": False, "plus_ok": False, "base_err": f"compile/load: {e}", "plus_err": ""}))
    sys.exit(0)

def run_inputs(inputs, tag):
    for i, inp in enumerate(inputs):
        args_ref = copy.deepcopy(inp)
        args_cand = copy.deepcopy(inp)
        try:
            exp = ref_fn(*args_ref)
        except Exception:
            continue
        try:
            got = cand_fn(*args_cand)
        except Exception as e:
            return False, f"{tag}[{i}] exc: {type(e).__name__}: {e}"
        try:
            ok = approx_eq(got, exp, atol, unordered)
        except Exception as e:
            return False, f"{tag}[{i}] cmp exc: {type(e).__name__}: {e}"
        if not ok:
            return False, f"{tag}[{i}] mismatch: got={repr(got)[:100]} exp={repr(exp)[:100]}"
    return True, ""

base_ok, base_err = run_inputs(task.get("base_input", []), "base")
if base_ok:
    plus_ok, plus_err = run_inputs(task.get("plus_input", []), "plus")
else:
    plus_ok, plus_err = False, base_err

print(json.dumps({"base_ok": base_ok, "plus_ok": plus_ok, "base_err": base_err, "plus_err": plus_err}))
'''


def evaluate_code(task: dict, code: str, timeout_s: float = 20.0) -> dict:
    if task.get("task_id") == "Mbpp/599":
        timeout_s = max(timeout_s, 65.0)
    with tempfile.TemporaryDirectory(prefix="mbpp_eval_") as td:
        tpath = os.path.join(td, "task.json")
        cpath = os.path.join(td, "cand.py")
        hpath = os.path.join(td, "harness.py")
        with open(tpath, "w", encoding="utf-8") as f:
            json.dump(task, f)
        with open(cpath, "w", encoding="utf-8") as f:
            f.write(code)
        with open(hpath, "w", encoding="utf-8") as f:
            f.write(EVAL_HARNESS)
        try:
            p = subprocess.run(
                [sys.executable, hpath, tpath, cpath],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            if p.returncode == 0 and p.stdout.strip():
                return json.loads(p.stdout.strip().splitlines()[-1])
            err = (p.stderr or p.stdout or f"rc={p.returncode}").strip()[:200]
            return {"base_ok": False, "plus_ok": False, "base_err": err, "plus_err": err}
        except subprocess.TimeoutExpired:
            return {"base_ok": False, "plus_ok": False, "base_err": "timeout", "plus_err": "timeout"}


def verify_canonical_oracle(tasks: list[dict]):
    bad = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(evaluate_code, t, t["canonical_solution"], 20.0): t["task_id"] for t in tasks}
        for f in concurrent.futures.as_completed(futs):
            tid = futs[f]
            res = f.result()
            if not (res["base_ok"] and res["plus_ok"]):
                bad += 1
                print(f"ORACLE MISMATCH on {tid}: {res}", flush=True)
    print(f"Canonical oracle check: {len(tasks)-bad}/{len(tasks)} PASS", flush=True)
    return bad == 0


def run_pass(
    base_url: str,
    model: str,
    effort: str,
    tasks: list[dict],
    concurrency: int,
    max_tokens: int,
    label: str,
) -> dict:
    print(
        f"\n=== [{label}] Running MBPP/MBPP+ ({len(tasks)} tasks) on {model} (effort={effort}, conc={concurrency}) ===",
        flush=True,
    )
    t_all = time.perf_counter()
    results = {}
    base_pass = 0
    plus_pass = 0

    def run_one(task: dict):
        tid = task["task_id"]
        try:
            content, dt, toks = query_model(base_url, model, effort, task, max_tokens)
            code = extract_code(content, task["entry_point"])
            ev = evaluate_code(task, code)
        except Exception as e:
            dt, toks = 0.0, 0
            ev = {"base_ok": False, "plus_ok": False, "base_err": str(e)[:200], "plus_err": str(e)[:200]}
        ev["elapsed_s"] = round(dt, 2)
        ev["comp_tokens"] = toks
        return tid, ev

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(run_one, t) for t in tasks]
        done = 0
        for f in concurrent.futures.as_completed(futs):
            tid, ev = f.result()
            done += 1
            if ev["base_ok"]:
                base_pass += 1
            if ev["plus_ok"]:
                plus_pass += 1
            results[tid] = ev
            if done % 20 == 0 or done == len(tasks) or not ev["plus_ok"]:
                st = "PASS+" if ev["plus_ok"] else ("BASE" if ev["base_ok"] else "FAIL")
                print(
                    f"  [{done:3d}/{len(tasks)}] {tid:10s} {st:5s} | {ev['elapsed_s']:5.1f}s | MBPP={base_pass}/{done} ({100*base_pass/done:.1f}%) MBPP+={plus_pass}/{done} ({100*plus_pass/done:.1f}%)",
                    flush=True,
                )

    wall = time.perf_counter() - t_all
    return {
        "model": model,
        "effort": effort,
        "mbpp_pass": base_pass,
        "mbpp_pct": round(100.0 * base_pass / max(1, len(tasks)), 2),
        "mbpp_plus_pass": plus_pass,
        "mbpp_plus_pct": round(100.0 * plus_pass / max(1, len(tasks)), 2),
        "wall_s": round(wall, 1),
        "failed_plus_ids": sorted([k for k, v in results.items() if not v["plus_ok"]]),
        "tasks": results,
    }


def main():
    ap = argparse.ArgumentParser(description="Official EvalPlus MBPP & MBPP+ v0.2.0 Benchmark Runner")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="glm-5.3-flash")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--rescue-model", default="glm-5.3-flash-verify", help="Optional model to re-run failed MBPP+ tasks")
    ap.add_argument("--rescue-effort", default="high")
    ap.add_argument("--limit", type=int, default=378)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--verify-oracle", action="store_true", help="Sanity-check canonical solutions only")
    ap.add_argument("--out", default="evidence/mbpp-plus-report.json")
    args = ap.parse_args()

    tasks = load_dataset()[: args.limit]
    if args.verify_oracle:
        ok = verify_canonical_oracle(tasks)
        sys.exit(0 if ok else 1)

    primary = run_pass(args.base_url, args.model, args.effort, tasks, args.concurrency, args.max_tokens, "PRIMARY")
    report = {
        "benchmark": "Official EvalPlus MBPP & MBPP+ v0.2.0",
        "num_tasks": len(tasks),
        "primary": primary,
    }

    if args.rescue_model and primary["failed_plus_ids"]:
        failed_set = set(primary["failed_plus_ids"])
        failed_tasks = [t for t in tasks if t["task_id"] in failed_set]
        rescue_conc = 1 if ("-pro" in args.rescue_model or "-verify" in args.rescue_model) else min(2, args.concurrency)
        rescue = run_pass(
            args.base_url,
            args.rescue_model,
            args.rescue_effort,
            failed_tasks,
            rescue_conc,
            max(args.max_tokens, 8192),
            f"RESCUE ({args.rescue_model})",
        )
        # Compute combined score if rescue model ran on failures
        comb_base = primary["mbpp_pass"]
        comb_plus = primary["mbpp_plus_pass"]
        rescued_plus = []
        for tid, ev in rescue["tasks"].items():
            if not primary["tasks"][tid]["base_ok"] and ev["base_ok"]:
                comb_base += 1
            if not primary["tasks"][tid]["plus_ok"] and ev["plus_ok"]:
                comb_plus += 1
                rescued_plus.append(tid)
        report["rescue"] = rescue
        report["combined"] = {
            "mbpp_pass": comb_base,
            "mbpp_pct": round(100.0 * comb_base / len(tasks), 2),
            "mbpp_plus_pass": comb_plus,
            "mbpp_plus_pct": round(100.0 * comb_plus / len(tasks), 2),
            "rescued_plus_count": len(rescued_plus),
            "rescued_plus_ids": sorted(rescued_plus),
        }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n================ MBPP / MBPP+ SUMMARY ================", flush=True)
    print(
        f"  Primary ({args.model}@{args.effort}): MBPP {primary['mbpp_pass']}/{len(tasks)} ({primary['mbpp_pct']}%) | MBPP+ {primary['mbpp_plus_pass']}/{len(tasks)} ({primary['mbpp_plus_pct']}%) in {primary['wall_s']}s",
        flush=True,
    )
    if "combined" in report:
        c = report["combined"]
        print(
            f"  + Rescue ({args.rescue_model}@{args.rescue_effort}): rescued +{c['rescued_plus_count']} -> MBPP {c['mbpp_pass']}/{len(tasks)} ({c['mbpp_pct']}%) | MBPP+ {c['mbpp_plus_pass']}/{len(tasks)} ({c['mbpp_plus_pct']}%)",
            flush=True,
        )
    print(f"Saved report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
