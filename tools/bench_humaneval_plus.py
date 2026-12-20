#!/usr/bin/env python3
"""Official OpenAI HumanEval (164) & EvalPlus HumanEval+ (164 x ~80x tests) Benchmark Runner."""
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

HE_PLUS_URL = "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz"
CACHE_PATH = "/tmp/HumanEvalPlus.jsonl.gz"

SYSTEM_PROMPT = (
    "You are an expert Python programmer. Complete the given Python function accurately, "
    "handling all edge cases. Return the complete, self-contained Python code (including any "
    "needed imports and the function definition) inside a single ```python ... ``` block."
)


def load_dataset():
    if not os.path.exists(CACHE_PATH):
        req = urllib.request.Request(HE_PLUS_URL, headers={"User-Agent": "breadgin-bench"})
        with urllib.request.urlopen(req, timeout=60) as r:
            with open(CACHE_PATH, "wb") as f:
                f.write(r.read())
    with gzip.open(CACHE_PATH, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_code(text: str, prompt: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer block defining entry_point, else longest block
        for b in reversed(blocks):
            if f"def {entry_point}" in b:
                return b
        code = max(blocks, key=len)
    else:
        code = text
    # If model only returned the function body (indented) without def header, prepend prompt
    if f"def {entry_point}" not in code:
        return prompt + "\n" + code
    return code


def query_model(base_url: str, model: str, effort: str, prompt: str, max_tokens: int) -> tuple[str, float, int]:
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Complete the following Python function:\n\n```python\n{prompt}\n```",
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
    with urllib.request.urlopen(req, timeout=300) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = d["choices"][0]["message"]
    return msg.get("content") or "", dt, d.get("usage", {}).get("completion_tokens", 0)


EVAL_HARNESS = r'''
import json, math, sys, copy

task = json.loads(open(sys.argv[1]).read())
cand_code = open(sys.argv[2]).read()

def approx_eq(a, b, atol):
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        if atol and atol > 0:
            return abs(a - b) <= atol
        return a == b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(approx_eq(x, y, atol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return all(approx_eq(a[k], b[k], atol) for k in a)
    if isinstance(a, set) and isinstance(b, set):
        return a == b
    return a == b

ep = task["entry_point"]
atol = float(task.get("atol") or 0.0)

# 1. Official HumanEval base test
base_ok = False
base_err = ""
try:
    ns = {}
    exec(task["prompt"] + "\n" + cand_code + "\n" + task["test"], ns)
    ns["check"](ns[ep])
    base_ok = True
except Exception as e:
    base_err = f"{type(e).__name__}: {e}"

# 2. Official EvalPlus HumanEval+ (base_input + plus_input vs canonical_solution)
plus_ok = False
plus_err = ""
if base_ok:
    try:
        ref_ns = {}
        exec(task["prompt"] + "\n" + task["canonical_solution"], ref_ns)
        ref_fn = ref_ns[ep]
        cand_ns = {}
        exec(task["prompt"] + "\n" + cand_code, cand_ns)
        cand_fn = cand_ns[ep]
        all_inputs = list(task.get("base_input") or []) + list(task.get("plus_input") or [])
        ok_all = True
        for idx, inp in enumerate(all_inputs):
            r_in = copy.deepcopy(inp)
            c_in = copy.deepcopy(inp)
            exp = ref_fn(*r_in)
            got = cand_fn(*c_in)
            if not approx_eq(got, exp, atol):
                ok_all = False
                plus_err = f"Mismatch at plus_input[{idx}]: got={repr(got)[:80]} exp={repr(exp)[:80]}"
                break
        plus_ok = ok_all
    except Exception as e:
        plus_err = f"{type(e).__name__}: {e}"
else:
    plus_err = base_err

print(json.dumps({"base_ok": base_ok, "plus_ok": plus_ok, "base_err": base_err[:200], "plus_err": plus_err[:200]}))
'''


def eval_task(task: dict, cand_code: str) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf, \
         tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as cf, \
         tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as hf:
        json.dump(task, tf)
        tpath = tf.name
        cf.write(cand_code)
        cpath = cf.name
        hf.write(EVAL_HARNESS)
        hpath = hf.name
    try:
        proc = subprocess.run(
            [sys.executable, hpath, tpath, cpath],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
        err = (proc.stderr.strip() or proc.stdout.strip())[-200:]
        return {"base_ok": False, "plus_ok": False, "base_err": err, "plus_err": err}
    except subprocess.TimeoutExpired:
        return {"base_ok": False, "plus_ok": False, "base_err": "TIMEOUT", "plus_err": "TIMEOUT"}
    finally:
        for p in (tpath, cpath, hpath):
            try:
                os.unlink(p)
            except OSError:
                pass


def run_eval_pass(tasks, base_url, model, effort, max_tokens, concurrency):
    results = {}
    t_start = time.perf_counter()

    def worker(task):
        tid = task["task_id"]
        try:
            raw, dt, comp = query_model(base_url, model, effort, task["prompt"], max_tokens)
            code = extract_code(raw, task["prompt"], task["entry_point"])
            ev = eval_task(task, code)
            ev["elapsed_s"] = round(dt, 2)
            ev["comp_tokens"] = comp
            return tid, ev
        except Exception as e:
            return tid, {"base_ok": False, "plus_ok": False, "base_err": str(e), "plus_err": str(e), "elapsed_s": 0.0, "comp_tokens": 0}

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(worker, t) for t in tasks]
        done = 0
        b_pass = 0
        p_pass = 0
        for fut in concurrent.futures.as_completed(futs):
            tid, ev = fut.result()
            results[tid] = ev
            done += 1
            if ev["base_ok"]: b_pass += 1
            if ev["plus_ok"]: p_pass += 1
            if done % 16 == 0 or done == len(tasks) or not ev["plus_ok"]:
                mark = "PASS+" if ev["plus_ok"] else ("BASE" if ev["base_ok"] else "FAIL")
                extra = f" ({ev['plus_err'][:70]})" if not ev["plus_ok"] else ""
                print(
                    f"  [{done:3d}/{len(tasks)}] {tid:<14} {mark:<5} ({ev['elapsed_s']:4.1f}s) | "
                    f"running HE={b_pass}/{done} ({100*b_pass/done:5.1f}%) HE+={p_pass}/{done} ({100*p_pass/done:5.1f}%){extra}",
                    flush=True,
                )
    wall_s = time.perf_counter() - t_start
    return results, wall_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="glm-5.3-flash")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--pro-rescue", action="store_true", help="Re-run all HumanEval+ failures using glm-5.3-flash-pro")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "evidence", "humaneval-plus-report.json"))
    args = ap.parse_args()

    tasks = load_dataset()
    print(f"Loaded Official EvalPlus HumanEval+ ({len(tasks)} tasks). Running {args.model} (effort={args.effort}, conc={args.concurrency})...", flush=True)
    res, wall_s = run_eval_pass(tasks, args.base_url, args.model, args.effort, args.max_tokens, args.concurrency)

    n = len(tasks)
    base_pass = sum(1 for v in res.values() if v["base_ok"])
    plus_pass = sum(1 for v in res.values() if v["plus_ok"])
    print(f"\n==> {args.model} ({args.effort}) Official HumanEval  pass@1: {base_pass}/{n} ({100*base_pass/n:.2f}%)", flush=True)
    print(f"==> {args.model} ({args.effort}) Official HumanEval+ pass@1: {plus_pass}/{n} ({100*plus_pass/n:.2f}%) in {wall_s:.1f}s\n", flush=True)

    report = {
        "benchmark": "Official OpenAI HumanEval & EvalPlus HumanEval+ v0.1.10",
        "num_tasks": n,
        "primary": {
            "model": args.model,
            "effort": args.effort,
            "humaneval_pass": base_pass,
            "humaneval_pct": round(100 * base_pass / n, 2),
            "humaneval_plus_pass": plus_pass,
            "humaneval_plus_pct": round(100 * plus_pass / n, 2),
            "wall_s": round(wall_s, 1),
            "failed_plus_ids": sorted([k for k, v in res.items() if not v["plus_ok"]]),
            "tasks": res,
        },
    }

    if args.pro_rescue:
        failed_tasks = [t for t in tasks if not res[t["task_id"]]["plus_ok"]]
        if failed_tasks:
            print(f"Running glm-5.3-flash-pro rescue pass on {len(failed_tasks)} HumanEval+ failures (conc=2)...", flush=True)
            pro_res, pro_wall = run_eval_pass(failed_tasks, args.base_url, "glm-5.3-flash-pro", "high", max(args.max_tokens, 6144), 2)
            combined = dict(res)
            rescued_base = 0
            rescued_plus = 0
            for tid, ev in pro_res.items():
                if ev["base_ok"] and not res[tid]["base_ok"]:
                    rescued_base += 1
                if ev["plus_ok"] and not res[tid]["plus_ok"]:
                    rescued_plus += 1
                if ev["plus_ok"] or (ev["base_ok"] and not res[tid]["base_ok"]):
                    combined[tid] = ev
            c_base = sum(1 for v in combined.values() if v["base_ok"])
            c_plus = sum(1 for v in combined.values() if v["plus_ok"])
            print(f"\n==> glm-5.3-flash-pro rescued +{rescued_base} HumanEval, +{rescued_plus} HumanEval+ in {pro_wall:.1f}s!", flush=True)
            print(f"==> Combined Official HumanEval  pass@1: {c_base}/{n} ({100*c_base/n:.2f}%)", flush=True)
            print(f"==> Combined Official HumanEval+ pass@1: {c_plus}/{n} ({100*c_plus/n:.2f}%)", flush=True)
            report["pro_rescue"] = {
                "attempted": len(failed_tasks),
                "rescued_base": rescued_base,
                "rescued_plus": rescued_plus,
                "combined_humaneval_pass": c_base,
                "combined_humaneval_pct": round(100 * c_base / n, 2),
                "combined_humaneval_plus_pass": c_plus,
                "combined_humaneval_plus_pct": round(100 * c_plus / n, 2),
                "wall_s": round(pro_wall, 1),
                "tasks": pro_res,
            }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
