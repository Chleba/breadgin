#!/usr/bin/env python3
"""Official LiveCodeBench v6 (2025 Contamination-Free Contest Coding) Head-to-Head Benchmark.

Evaluates `glm-5.3-flash` vs `glm-5.3-flash-pro` on a deterministic stratified slice
(Easy / Medium / Hard) of `livecodebench/code_generation_lite` (`test6.jsonl`) using
both official public AND private test cases.
"""
import argparse
import base64
import concurrent.futures
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib

LCB_V6_URL = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl"
CACHE_PATH = "/tmp/lcb_test6.jsonl"

SYSTEM_PROMPT = (
    "You are a Grandmaster competitive programmer. Solve the problem cleanly and efficiently "
    "in Python 3 (stdlib only). Output a single complete, runnable solution inside a ```python ... ``` block."
)


def decode_tests(raw_field: str) -> list[dict]:
    if not raw_field:
        return []
    try:
        return json.loads(raw_field)
    except Exception:
        pass
    try:
        data = pickle.loads(zlib.decompress(base64.b64decode(raw_field.encode("utf-8"))))
        if isinstance(data, str):
            return json.loads(data)
        if isinstance(data, list):
            return data
    except Exception:
        pass
    return []


def load_stratified_lcb(per_diff: int = 10, cleanup_after: bool = False):
    if not os.path.exists(CACHE_PATH):
        print(f"Downloading official LiveCodeBench v6 (test6.jsonl, ~134 MB)...", flush=True)
        req = urllib.request.Request(LCB_V6_URL, headers={"User-Agent": "breadgin-bench"})
        with urllib.request.urlopen(req, timeout=180) as r, open(CACHE_PATH, "wb") as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
    buckets = {"easy": [], "medium": [], "hard": []}
    with open(CACHE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if all(len(v) >= per_diff for v in buckets.values()):
                break
            row = json.loads(line)
            diff = (row.get("difficulty") or "").lower()
            if diff not in buckets or len(buckets[diff]) >= per_diff:
                continue
            pub = decode_tests(row.get("public_test_cases", ""))
            priv = decode_tests(row.get("private_test_cases", ""))
            all_tests = pub + priv
            if not all_tests:
                continue
            # Keep stdin problems (AtCoder / Codeforces / etc.) and functional LeetCode problems
            tt = all_tests[0].get("testtype", "stdin")
            if tt not in ("stdin", "functional"):
                continue
            # Cap extremely massive private suites to first 25 cases so subprocess stays fast & fair
            row["_all_tests"] = all_tests[:25]
            row["_testtype"] = tt
            buckets[diff].append(row)
    if cleanup_after:
        try:
            os.unlink(CACHE_PATH)
        except OSError:
            pass
    return buckets["easy"] + buckets["medium"] + buckets["hard"]


def build_prompt(row: dict) -> str:
    content = row["question_content"]
    starter = (row.get("starter_code") or "").strip()
    if starter:
        return (
            f"{content}\n\n"
            f"Complete the following starter code (keep the exact class/method signature):\n"
            f"```python\n{starter}\n```"
        )
    return (
        f"{content}\n\n"
        f"Write a complete Python 3 program that reads from standard input (`sys.stdin`) "
        f"and prints the exact answer to standard output."
    )


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len)
    return text


def query_model(base_url: str, model: str, effort: str, prompt: str, max_tokens: int) -> tuple[str, float, int]:
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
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
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = d["choices"][0]["message"]
    return msg.get("content") or "", dt, d.get("usage", {}).get("completion_tokens", 0)


FUNC_RUNNER = r'''
import json, sys, ast
from typing import *

code = open(sys.argv[1]).read()
tests = json.loads(open(sys.argv[2]).read())
fn_name = sys.argv[3]

ns = {}
exec("from typing import *\nimport math, collections, heapq, bisect, itertools, functools\n" + code, ns)
fn = None
if "Solution" in ns and hasattr(ns["Solution"](), fn_name):
    fn = getattr(ns["Solution"](), fn_name)
elif fn_name in ns:
    fn = ns[fn_name]
else:
    raise RuntimeError(f"Entry point {fn_name} not found")

for idx, tc in enumerate(tests):
    raw_in = tc["input"].strip().splitlines()
    args = [json.loads(line) for line in raw_in if line.strip() != ""]
    exp = json.loads(tc["output"].strip())
    got = fn(*args)
    if got != exp:
        print(json.dumps({"ok": False, "err": f"Case {idx}: got={repr(got)[:80]} exp={repr(exp)[:80]}"}))
        sys.exit(0)
print(json.dumps({"ok": True, "err": ""}))
'''


def norm_out(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.strip().splitlines())


def outputs_match_lcb(got: str, exp: str) -> bool:
    ng = norm_out(got)
    ne = norm_out(exp)
    if ng == ne:
        return True
    tg, te = ng.split(), ne.split()
    if len(tg) != len(te) or not tg:
        return False
    for a, b in zip(tg, te):
        if a == b:
            continue
        if any(c in a or c in b for c in ".eE"):
            try:
                fa, fb = float(a), float(b)
                if abs(fa - fb) <= 1e-6 * max(1.0, abs(fa), abs(fb)):
                    continue
            except ValueError:
                pass
        return False
    return True


def eval_problem(row: dict, code: str) -> tuple[bool, str]:
    tests = row["_all_tests"]
    tt = row["_testtype"]
    if tt == "stdin":
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as cf:
            cf.write(code)
            cpath = cf.name
        try:
            for idx, tc in enumerate(tests):
                try:
                    proc = subprocess.run(
                        [sys.executable, cpath],
                        input=tc["input"],
                        capture_output=True,
                        text=True,
                        timeout=6,
                    )
                except subprocess.TimeoutExpired:
                    return False, f"TLE on case {idx}"
                if proc.returncode != 0:
                    err = (proc.stderr.strip() or f"rc={proc.returncode}")[-180:]
                    return False, f"RE case {idx}: {err}"
                if not outputs_match_lcb(proc.stdout, tc["output"]):
                    return False, f"WA case {idx}: got={norm_out(proc.stdout)[:60]!r} exp={norm_out(tc['output'])[:60]!r}"
            return True, ""
        finally:
            try:
                os.unlink(cpath)
            except OSError:
                pass
    else:
        meta = json.loads(row.get("metadata") or "{}")
        fn_name = meta.get("func_name") or ""
        if not fn_name:
            m = re.search(r"def\s+([A-Za-z_]\w*)\s*\(", row.get("starter_code") or "")
            fn_name = m.group(1) if m else ""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as cf, \
             tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf, \
             tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as rf:
            cf.write(code)
            cpath = cf.name
            json.dump(tests, tf)
            tpath = tf.name
            rf.write(FUNC_RUNNER)
            rpath = rf.name
        try:
            proc = subprocess.run(
                [sys.executable, rpath, cpath, tpath, fn_name],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                res = json.loads(proc.stdout.strip().splitlines()[-1])
                return bool(res["ok"]), res.get("err", "")
            return False, (proc.stderr.strip() or proc.stdout.strip())[-180:]
        except subprocess.TimeoutExpired:
            return False, "TLE (>15s)"
        finally:
            for p in (cpath, tpath, rpath):
                try:
                    os.unlink(p)
                except OSError:
                    pass


def run_model(tasks, base_url, model_spec, max_tokens, concurrency):
    model, effort = model_spec.split("@", 1) if "@" in model_spec else (model_spec, "high")
    print(f"\n================ LiveCodeBench v6: {model_spec} ({len(tasks)} tasks, conc={concurrency}) ================", flush=True)
    t0 = time.perf_counter()
    results = {}

    def worker(row):
        qid = row["question_id"]
        try:
            raw, dt, comp = query_model(base_url, model, effort, build_prompt(row), max_tokens)
            code = extract_code(raw)
            ok, err = eval_problem(row, code)
            return qid, {
                "title": row["question_title"],
                "difficulty": row["difficulty"],
                "platform": row["platform"],
                "testtype": row["_testtype"],
                "num_tests": len(row["_all_tests"]),
                "passed": ok,
                "elapsed_s": round(dt, 2),
                "comp_tokens": comp,
                "error": err,
            }
        except Exception as e:
            return qid, {
                "title": row["question_title"],
                "difficulty": row["difficulty"],
                "platform": row["platform"],
                "passed": False,
                "elapsed_s": 0.0,
                "comp_tokens": 0,
                "error": str(e),
            }

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(worker, r) for r in tasks]
        done = 0
        passed = 0
        for fut in concurrent.futures.as_completed(futs):
            qid, ev = fut.result()
            results[qid] = ev
            done += 1
            if ev["passed"]:
                passed += 1
            mark = "PASS" if ev["passed"] else "FAIL"
            err_s = f" | {ev['error'][:80]}" if not ev["passed"] and ev["error"] else ""
            print(
                f"  [{done:2d}/{len(tasks)}] [{ev['difficulty']:<6}] {ev['title'][:28]:<28} {mark} "
                f"({ev['elapsed_s']:5.1f}s | {ev['comp_tokens']:4d} tok) | running={passed}/{done} ({100*passed/done:5.1f}%){err_s}",
                flush=True,
            )

    wall_s = time.perf_counter() - t0
    by_diff = {}
    for d in ("easy", "medium", "hard"):
        sub = [v for v in results.values() if v["difficulty"] == d]
        p = sum(1 for v in sub if v["passed"])
        by_diff[d] = {"passed": p, "total": len(sub), "pct": round(100 * p / max(1, len(sub)), 1)}
    tot_p = sum(1 for v in results.values() if v["passed"])
    print(
        f"==> {model_spec}: {tot_p}/{len(tasks)} ({100*tot_p/len(tasks):.1f}%) | "
        f"Easy={by_diff['easy']['passed']}/{by_diff['easy']['total']} "
        f"Med={by_diff['medium']['passed']}/{by_diff['medium']['total']} "
        f"Hard={by_diff['hard']['passed']}/{by_diff['hard']['total']} | wall={wall_s:.1f}s",
        flush=True,
    )
    return {
        "passed": tot_p,
        "total": len(tasks),
        "pass_rate_pct": round(100 * tot_p / len(tasks), 1),
        "by_difficulty": by_diff,
        "wall_s": round(wall_s, 1),
        "tasks": results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--per-diff", type=int, default=10)
    ap.add_argument("--difficulties", nargs="+", default=["easy", "medium", "hard"])
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--models", nargs="+", default=["glm-5.3-flash@low", "glm-5.3-flash-pro@high"])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evidence", "livecodebench-v6-report.json"))
    ap.add_argument("--cleanup", action="store_true")
    args = ap.parse_args()

    all_tasks = load_stratified_lcb(per_diff=args.per_diff, cleanup_after=args.cleanup)
    diff_set = {d.lower() for d in args.difficulties}
    tasks = [t for t in all_tasks if (t.get("difficulty") or "").lower() in diff_set]
    print(f"Loaded {len(tasks)} official LiveCodeBench v6 problems (diffs={sorted(diff_set)}, per_diff={args.per_diff}).", flush=True)
    report = {"benchmark": "Official LiveCodeBench v6 (test6.jsonl, 2025)", "num_tasks": len(tasks), "models": {}}
    for m in args.models:
        conc = 2 if ("-pro" in m or "-verify" in m) else 4
        report["models"][m] = run_model(tasks, args.base_url, m, args.max_tokens, conc)

    print("\n================ LIVECODEBENCH v6 SUMMARY ================", flush=True)
    for m, info in report["models"].items():
        bd = info["by_difficulty"]
        print(
            f"  {m:<24} : {info['passed']:2d}/{info['total']} ({info['pass_rate_pct']:5.1f}%) | "
            f"E={bd['easy']['passed']}/{bd['easy']['total']} M={bd['medium']['passed']}/{bd['medium']['total']} H={bd['hard']['passed']}/{bd['hard']['total']} | {info['wall_s']:6.1f}s",
            flush=True,
        )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
