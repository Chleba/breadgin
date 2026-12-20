# GLM-5.3-Flash on native SM80 — standalone development runbook

**Status: PLAN only.** Nothing here is built, installed, downloaded or benchmarked yet. Targets: A100 40/80 GB, or an already-unlocked 4× CMP 170HX rig (64 GiB/card, user-reported until measured). No sudo, no privileged steps, no unlock instructions, no vendor network assumptions.

## 0. Copy / start here

Copy this single file to the GPU machine. No repository, checkout or other prerequisite — one Markdown file is enough.

```bash
scp ./GLM-5.3-Flash-SM80-RUNBOOK.md user@gpu-host:~/
```

Replace `user@gpu-host` with your real SSH target (`<user>@<host>`); run from the directory containing this file.

On the host (Bash — the commands below are POSIX-sh compatible, so `sh` works too), create the operator-owned workdir, copy the runbook into it so the absolute path used by the agent prompt below resolves, and enter it. `metadata/` holds the two input JSON files (see §1); `evidence/` holds every read-only capture and status artifact:

```bash
ssh user@gpu-host   # same user@gpu-host replacement as above
mkdir -p ~/breadgin/evidence ~/breadgin/metadata ~/breadgin/tools ~/breadgin/notes
cp "$HOME/GLM-5.3-Flash-SM80-RUNBOOK.md" "$HOME/breadgin/"
cd ~/breadgin
```

Stage 0, step 1 — read-only host inventory into `evidence/`. No network; works in a brand-new workdir; every optional tool reports `UNAVAILABLE` instead of failing or being installed:

```bash
cd ~/breadgin && mkdir -p evidence && { echo "== nvidia-smi -L =="; nvidia-smi -L 2>&1 || echo UNAVAILABLE;
  echo "== topology =="; nvidia-smi topo -m 2>&1 || echo UNAVAILABLE;
  echo "== full query =="; nvidia-smi -q 2>&1 || echo UNAVAILABLE;
  echo "== cpu =="; lscpu 2>&1 || echo UNAVAILABLE; echo "== ram =="; free -h 2>&1 || echo UNAVAILABLE;
  echo "== disk =="; df -h 2>&1 || echo UNAVAILABLE; echo "== kernel =="; uname -a 2>&1 || echo UNAVAILABLE;
  echo "== nvcc =="; nvcc --version 2>&1 || echo UNAVAILABLE;
} > evidence/host-inventory.txt 2>&1
```

The inventory is independent of the metadata files below: it runs whether or not `metadata/` is populated, and missing local metadata never blocks it (the validation step reports that case as UNKNOWN, exit 2).

Optionally run the same capture on your laptop first and keep a copy in a local evidence directory.

**Paste-ready launch prompt (single agent, plain English):**

> You are the operator agent for this runbook (`~/breadgin/GLM-5.3-Flash-SM80-RUNBOOK.md`; workdir `~/breadgin/`). Execute **Stage 0 only**: read-only host inventory and offline artifact-metadata validation. Produce `~/breadgin/evidence/host-inventory.txt`, `~/breadgin/evidence/hardware.json`, `~/breadgin/evidence/STATUS.md` and `~/breadgin/evidence/manifest-inputs.json` (inputs: repo id, commit, per-file expected vs verified hashes, tool versions), each check explicitly `PASS` / `BLOCKED` / `UNKNOWN` with why and the next action. Never ignore or downgrade an `UNKNOWN`/`BLOCKED` result. Stop and ask before: any network access — including a metadata-only fetch of config.json/index.json (never weights), builds, stress tests or large allocations, privilege escalation, driver/firmware changes, clock or unlock changes. Never log secrets or prompt content. One hardware run on one card at a time; never run a second agent against the same card.

**Working rules**
- Responsible party: one named human operator, or the single agent above acting for them. Handoff artifacts live in `evidence/` (`host-inventory.txt`, `hardware.json`, `STATUS.md`, `manifest-inputs.json`; later `probe-report.json`, gate results).
- Stage dependencies (§2): resume from the last passed gate; a BLOCKED/UNKNOWN gate halts that track and is recorded with why + next action — it is not skipped.
- No CLI is invoked below that does not exist yet. Harness roles to implement on host are listed in §6. No remote service or mandatory harness.
- The backend rests on the native SM80 path (§3). Baseline/fallback: reference math on CPU (or a known-good run elsewhere), always labeled — never silently substituted.

## 1. Artifact under test (pinned)

| Item | Value |
|---|---|
| Repo | `zai-org/GLM-5.3-Flash` @ `46a050bec13002ad29ee795c16e61cf4fa3c4a9c` |
| Card | [pinned README](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/README.md) |
| Config | [pinned config.json](https://huggingface.co/zai-org/GLM-5.3-Flash/raw/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json) |
| Index | [pinned model.safetensors.index.json](https://huggingface.co/zai-org/GLM-5.3-Flash/raw/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/model.safetensors.index.json) |
| `metadata.total_size` | 328,326,771,576 B = 328.327 GB (decimal) = 305.778 GiB |
| Weight files | 62 distinct filenames in `weight_map` |
| Optional comparator | `zai-org/GLM-5.3-Flash-BF16` @ `f9fed3bbc82291073373d67452e9f25317ef7577` — separately named; never a silent substitute, never claimed identical |

Interpretation rules (do not relax):
- Indexed packed tensor bytes ≠ safetensors file sizes ≠ usable HBM ≠ full runtime footprint.
- "320B total / 18B active" is a card figure, not a memory budget.
- On the reported 4×64 GiB rig, theoretical aggregate is 256 GiB → full-index gap ≈ 49.78 GiB **before any overhead**, and the four cards are separate pools (no flat aggregate). That lower bound does not apply to the unmeasured text-only working set.
- Not full-resident on a single A100 40/80 GB. Plan for it: host backing + pinned-host staging vs HBM; per-device admission budget covering fixed weights+scales, expert cache, separate recurrent/linear state vs sparse-attention KV/index, staging workspace and margin.

Architecture facts to honor (from the pinned config; re-verify in Stage 0):
- Text-only MVP. No speculation, no vision. Preserve the core text graph incl. mHC. MTP (1 extra prediction layer — **not** a 46th routed base layer) and vision are optional, separately certified. Reject unsupported multimodal requests; no silent feature degradation.
- 45 text layers: 34 `linear_attention` + 11 `deepseek_sparse_attention`, the latter at exactly the literal indices [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43] (= `range(3, 44, 4)`); every other entry is the literal `linear_attention`.
- `mlp_layer_types` is exactly `['dense']*3 + ['sparse']*42` (layers 3–44 routed); 288 routed experts, top-8 + 1 shared; FP32 sigmoid `noaux_tc` routing, `norm_topk_prob=true`, `routed_scaling_factor=2.5`; `num_nextn_predict_layers=1`.
- `quantization_config`: FP8 E4M3, [128,128] blocks, dynamic activations, `modules_to_not_convert` exclusions → mixed dtypes; honor exactly.

Stage-0 metadata validation (offline, stdlib only; run from `~/breadgin/`). The two input JSON files go in `metadata/`: either a local copy the operator already has, or a metadata-only fetch via the pinned raw URLs — **only with explicit operator authorization, never weights** (a missing file is reported UNKNOWN; it is never a prompt to download). If the repo is gated, pass a token via env, never echo it:

```bash
cd ~/breadgin
# authorized metadata-only fetch (uncomment only after explicit operator authorization):
# curl -fsSL -H "Authorization: Bearer $HF_TOKEN" \
#   https://huggingface.co/zai-org/GLM-5.3-Flash/raw/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json -o metadata/config.json
# (same URL pattern for model.safetensors.index.json → metadata/model.safetensors.index.json)
python3 - <<'EOF'
import hashlib, json, sys
from pathlib import Path

META = Path("metadata")   # run from ~/breadgin
CONFIG_PATH = META / "config.json"
INDEX_PATH = META / "model.safetensors.index.json"
EXPECTED_PATH = META / "expected-hashes.json"  # optional; operator-supplied trusted record only

# Exit codes:
#   0 = PASS (structure only): the two metadata JSONs match the pinned spec structurally
#   1 = BLOCKED: a file is present but unparseable, or a required field/value mismatches
#   2 = UNKNOWN: a required file is absent. Absence is NOT a download prompt: a
#       metadata-only fetch (never weights) requires separate operator authorization.

def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

missing = [str(p) for p in (CONFIG_PATH, INDEX_PATH) if not p.is_file()]
if missing:
    print("UNKNOWN  absent required file(s): " + ", ".join(missing))
    print("UNKNOWN  structure check not executed. Do NOT treat this as a prompt to download;")
    print("         a metadata-only fetch (never weights) needs separate operator authorization.")
    sys.exit(2)

problems = []

def check(name, got, want):
    if got == want:
        print(f"PASS   {name}: {got!r}")
    else:
        problems.append(f"BLOCKED  {name}: got {got!r}, want {want!r}")

try:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    idx = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
except Exception as e:
    print(f"BLOCKED  could not parse metadata JSON: {e}")
    sys.exit(1)

if not isinstance(cfg, dict) or not isinstance(idx, dict):
    print("BLOCKED  config.json and model.safetensors.index.json must both be JSON objects")
    sys.exit(1)

# Hashes: actual SHA-256 of each entire local file. Expected values only from an
# operator-supplied trusted record (metadata/expected-hashes.json, keyed by filename,
# from a trusted pinned copy or reliable upstream metadata). With no trusted record
# the expected value stays UNKNOWN — never set expected = actual. Provenance
# (repo/commit/pinned-hash match) is a separate gate from this structure check.
expected = {}
if EXPECTED_PATH.is_file():
    try:
        expected = json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))
        if not isinstance(expected, dict):
            problems.append(f"BLOCKED  {EXPECTED_PATH}: must be a JSON object filename -> sha256")
            expected = {}
    except Exception as e:
        problems.append(f"BLOCKED  could not parse {EXPECTED_PATH}: {e}")
for p in (CONFIG_PATH, INDEX_PATH):
    actual = sha256_of(p)
    want = expected.get(p.name)
    if want is None:
        print(f"INFO   {p.name}: local SHA-256 {actual}; expected UNKNOWN (no trusted pinned record provided)")
    elif want == actual:
        print(f"PASS   {p.name}: local SHA-256 matches trusted expected hash ({actual})")
    else:
        problems.append(f"BLOCKED  {p.name}: local SHA-256 {actual} != trusted expected {want!r}")
print("INFO   output is metadata-only: full weight-file integrity is NOT inferred from index")
print("       metadata; GPU qualification and weight verification are separate gates.")

# config.json: text fields are nested under text_config (no root-level fallback).
tc = cfg.get("text_config")
if not isinstance(tc, dict):
    problems.append("BLOCKED  config.text_config missing or not an object")
else:
    check("text_config.num_hidden_layers", tc.get("num_hidden_layers", "<missing>"), 45)
    lt = tc.get("layer_types", "<missing>")
    want_lt = ["linear_attention"] * 45
    for i in range(3, 44, 4):
        want_lt[i] = "deepseek_sparse_attention"
    if isinstance(lt, list) and len(lt) == 45 and all(isinstance(x, str) for x in lt) and lt == want_lt:
        print(f"PASS   text_config.layer_types: 45 strings; deepseek_sparse_attention at "
              f"{list(range(3, 44, 4))}, linear_attention everywhere else")
    else:
        problems.append(f"BLOCKED  text_config.layer_types: got {lt!r}; want exactly 45 strings, "
                        f"linear_attention everywhere except deepseek_sparse_attention at "
                        f"{list(range(3, 44, 4))}")
    check("text_config.mlp_layer_types", tc.get("mlp_layer_types", "<missing>"),
          ["dense"] * 3 + ["sparse"] * 42)
    check("text_config.n_routed_experts", tc.get("n_routed_experts", "<missing>"), 288)
    check("text_config.num_experts_per_tok", tc.get("num_experts_per_tok", "<missing>"), 8)
    check("text_config.n_shared_experts", tc.get("n_shared_experts", "<missing>"), 1)
    check("text_config.moe_router_dtype", tc.get("moe_router_dtype", "<missing>"), "float32")
    ntp = tc.get("norm_topk_prob", "<missing>")
    if ntp is True:
        print("PASS   text_config.norm_topk_prob is True")
    else:
        problems.append(f"BLOCKED  text_config.norm_topk_prob: got {ntp!r}, want JSON true")
    check("text_config.topk_method", tc.get("topk_method", "<missing>"), "noaux_tc")
    check("text_config.scoring_func", tc.get("scoring_func", "<missing>"), "sigmoid")
    check("text_config.routed_scaling_factor", tc.get("routed_scaling_factor", "<missing>"), 2.5)
    check("text_config.num_nextn_predict_layers", tc.get("num_nextn_predict_layers", "<missing>"), 1)

# config.json: quantization_config lives at the root.
q = cfg.get("quantization_config")
if not isinstance(q, dict):
    problems.append("BLOCKED  config.quantization_config missing or not an object (root level)")
else:
    check("quantization_config.fmt", q.get("fmt", "<missing>"), "e4m3")
    check("quantization_config.quant_method", q.get("quant_method", "<missing>"), "fp8")
    check("quantization_config.activation_scheme", q.get("activation_scheme", "<missing>"), "dynamic")
    check("quantization_config.weight_block_size", q.get("weight_block_size", "<missing>"), [128, 128])
    mnc = q.get("modules_to_not_convert", "<missing>")
    if isinstance(mnc, list):
        required = {"router", "lm_head", "model.visual"}
        absent = required - set(mnc)
        if not absent:
            print(f"PASS   quantization_config.modules_to_not_convert: list covers required "
                  f"entries {sorted(required)} (other entries allowed)")
        else:
            problems.append(f"BLOCKED  quantization_config.modules_to_not_convert: missing "
                            f"required entries {sorted(absent)}")
    else:
        problems.append(f"BLOCKED  quantization_config.modules_to_not_convert: got {mnc!r}, want a list")

# model.safetensors.index.json
meta = idx.get("metadata")
check("metadata.total_size",
      meta.get("total_size", "<missing>") if isinstance(meta, dict) else "<missing>",
      328326771576)
wm = idx.get("weight_map")
expected_shards = {f"model-{i:05d}-of-00062.safetensors" for i in range(1, 63)}
if isinstance(wm, dict) and wm:
    values = set(wm.values())
    if values == expected_shards:
        print(f"PASS   weight_map: {len(wm)} entries; distinct shard filenames are exactly the "
              f"expected 62 (model-00001-of-00062 ... model-00062-of-00062)")
    else:
        problems.append(f"BLOCKED  weight_map: distinct values do not match the expected 62 shard "
                        f"filenames; unexpected={sorted(values - expected_shards)[:3]} "
                        f"missing={sorted(expected_shards - values)[:3]}")
else:
    problems.append("BLOCKED  weight_map missing, not an object, or empty")

for p in problems:
    print(p)
if problems:
    print("RESULT: BLOCKED - fix or escalate the BLOCKED items above; do not proceed to Stage 1.")
    sys.exit(1)
print("RESULT: PASS (structure only)")
print("NOTE:   metadata-only structural result. Weight integrity, repo/commit provenance and")
print("        GPU qualification are separate gates and are NOT claimed here.")
sys.exit(0)
EOF
```

Reading the output (aligned with the §2 Stage 0 gate):
- Exit `0` = `PASS (structure only)` — the two metadata JSONs match the pinned spec structurally.
- Exit `1` = `BLOCKED` — a file is present but unparseable, or a required field/value mismatches (a missing required field is a mismatch, never a silent PASS). Fix or escalate; do not proceed.
- Exit `2` = `UNKNOWN` — a required file is absent. This is **not** a prompt to download anything: a metadata-only fetch (never weights) is a separate operator-authorized decision.
- The result is **metadata-only** and must be labeled as such: it claims nothing about weight-file integrity (index metadata is not a checksum of weights), nothing about repo/commit provenance (a separate gate), and nothing about GPU qualification.
- Hash lines: the snippet computes the actual SHA-256 of each entire local file. Expected hashes come only from an operator-supplied trusted record (`metadata/expected-hashes.json`, from a trusted pinned copy or reliable upstream metadata); with no trusted record the expected value stays `UNKNOWN` — never `expected = actual`.
- All required fields are checked against the nested layout (`text_config` for text fields, root `quantization_config`); there is no fallback to root-level text fields.

Upstream reference (mutable URL — inspect only): [vLLM recipe](https://recipes.vllm.ai/zai-org/GLM-5.3-Flash) / [rendered config](https://recipes.vllm.ai/zai-org/GLM-5.3-Flash.md). As inspected it targets 8×H200 TP8 with Hopper+ hardware support there — a reference, not proof, and not a command to run on SM80. Pin the actual software image/commit separately before producing goldens. No API logit-only substitute unless explicitly identified and labeled as such.

Goldens/fixtures: take from the pinned reference where available; if the golden host is unreachable, mark layer/integration/full-model parity **pending** separately — probes and the synthetic fixture (§5) still proceed.

## 2. Stages, gates, milestones (Stage 0 commands are in §0; everything else is future work)

| Stage | Deliverable | Gate (stop/go) |
|---|---|---|
| 0 Inventory + metadata validation | `host-inventory.txt`, `hardware.json`, `STATUS.md`, `manifest-inputs.json`, validation output | metadata snippet exit 0 (`PASS (structure only)`); exit 2 (UNKNOWN — files absent) or exit 1 (BLOCKED — parse/field mismatch) is recorded with why + next action, never ignored or downgraded |
| 1 Probe | `probe-report.json`: per-card UUID/BDF, MIG, visible-vs-physical, free+total, SM count, one approved bounded high-address write+read+verify (headroom-respecting), kernel numerics+timing, pinned H2D/D2H, directional P2P matrix, NUMA/topology | every card enumerated; integrity failure → card out of pool, recorded |
| 2 Oracle + fixtures | CPU reference oracle + golden/synthetic fixtures (§5) | deterministic parity within tolerances fixed before the run |
| 3 Native kernels | `sm_80` cubins + `cuobjdump` smoke; kernel gates §3 | every gate PASS at measured tolerance |
| 4 Single-GPU server | host-backed cache + serving endpoints (§4) | offload run matches baseline; no OOM/leak under load |
| 5 Multi-GPU (optional) | contiguous layer partition; P2P only where Stage 1 measured it | measured bandwidth justifies; else stay single-device |
| 6 Profiler + bench | profiler (§5), bench matrix, soak | deliverable checks (§5) pass |

## 3. Native SM80 kernel path

Design facts:
- FP8 E4M3 **storage** works on SM80; there is **no native FP8 Tensor Core MMA** on `sm_80`.
- Therefore: decode weight + scale tiles to BF16/FP16 in-kernel, accumulate in FP32, run the router in FP32.
- Honor `modules_to_not_convert` exclusions and dynamic-activation FP8 quantization semantics where the reference needs them. Naïve weight dequant + full-BF16 activations is **not** an exact replica — label it alternate math and gate with measured tolerances; never call it parity.
- Stock recipe, FlashAttention/DSA and similar are assumed **not** to run unchanged on SM80.

Build + binary discipline:
- Compile cubins explicitly with `nvcc -arch=sm_80`; verify with `cuobjdump --list-elf` that real `sm_80` ELF is present (not only PTX).
- Reject any binary/backend that does not load on the probed device; no JIT fallback masquerading as native.

Kernel gates (fixed-tolerance tests; one dense block first):
- [ ] one dense MLP block (layers 0–2)
- [ ] one routed block: router (sigmoid `noaux_tc`, FP32) + top-8 + shared expert
- [ ] each attention type: `linear` state update (incremental) and `deepseek_sparse_attention` (prefill + incremental cache/index paths)
- [ ] mHC block
- [ ] logits vs oracle
- Staged tensors keep **original expert IDs**; a cache miss loads weights, it never reroutes.

## 4. Runtime, serving, validation

Memory plan (per device; no pooled allocator):
- [ ] Tier 1 — HBM: fixed weights (dense layers, shared expert, norms, router) + expert hot cache with explicit budget.
- [ ] Tier 2 — page-locked pinned **host** buffers (host RAM, not HBM) as double-buffered staging windows; async copies with CUDA events; in-flight lifetime + eviction safety (no buffer reuse while a kernel reads it).
- [ ] Tier 3 — host/disk backing for non-resident shards, loaded on demand at miss.
- [ ] Separate accounting: recurrent/linear state vs sparse-attention KV/index; staging workspace + fragmentation margin per device.
- Order: single-device host-backed on-demand cache first → optional contiguous layer partition → P2P only where Stage 1 measured it. Fallback stays pinned-host staging.

Serving (Rust server/CLI + native CUDA FFI kernels; optional Python oracle/probe):
- [ ] OpenAI-compatible endpoints; incremental tokenization; chat template from the pinned revision.
- [ ] SSE streaming; KV/state-aware admission (reserved budget, not current free); limits, cancellation, backpressure, clean shutdown.
- [ ] MVP rejects multimodal/MTP requests with an explicit error.

Validation matrix (future; no numbers promised):
- Offload vs baseline run; latency/throughput with tails (p50/p95/p99); cold vs warm; prefill vs decode; concurrency 1 and parallel; build/model/workload hashes recorded per run; per-board memory; thermal behavior + 24h soak.
- Compression/pruning is **not** the path to first light. If pursued at all: offline, separate artifact, only after parity, clearly labeled.

## 5. Memory + expert profiler (first-class, same build)

Goal: answer "which layer/expert waited for which bytes, and would another cache policy help?" Design inspiration (principles only — no kernel reuse, no dependency): Basalt @ `49b2c9f0855265b6a0ca3e4195d75201008b7b0f` — [docs/probe.md](https://github.com/jesdga95/basalt/blob/49b2c9f0855265b6a0ca3e4195d75201008b7b0f/docs/probe.md), [diagnostics](https://github.com/jesdga95/basalt/blob/49b2c9f0855265b6a0ca3e4195d75201008b7b0f/docs/configuration/diagnostics.md), [route-count test](https://github.com/jesdga95/basalt/blob/49b2c9f0855265b6a0ca3e4195d75201008b7b0f/tests/models/qwen4exp/prefill/prefill_route_count_test.cpp).

Levels: `off` / `counters` / `sampled` / `trace`. No prompt content by default. Bounded per-device buffers with mandatory drop counters. `sampled` is an estimate; only `counters`/full `trace` support exact claims. Aggregates are not a timeline: a critical-path claim requires the full correlated lossless trace. Never sum overlapped clocks. Label every estimate/unknown.

Counters (per batch/step/layer/owner = device):
- Logical routed assignments vs unique expert requests (bytes, not token assignments).
- HBM byte hit: already-ready local unique packed bytes / all unique requested packed bytes, same batch/step/layer/owner; shared plane excluded unless named separately.
- Joins onto in-flight copies, counted separately.
- Directional submitted/completed bytes (H2D/D2H/P2P); physical link counters reported unavailable unless probed.
- Migration; prefetch useful/wasted; reuse after eviction.
- Exposed stalls only when causally attributable; otherwise `shared/unknown`.
- Peak vs off-device state; GPU/NUMA ledger per category, active vs reserved, no double counting.
- Immutable eviction: no copy-back of replaced weights.

Report: self-contained offline dashboard — run summary → per-device timeline → 42×288 routed-layer×expert heatmap (dense 0–2, shared, MTP/vision outside) → filter/ranked layer/expert detail → correlated lanes (CPU/router, H2D/D2H/P2P, compute, exposed wait). Filters: prefill/decode, cold/warm, run cohort, board. JSONL export; Perfetto optional.

Overhead vs policy: profiler overhead is a matched A/B — identical cache policy/seed/workload, profiler off vs on. Suggested budgets (≤2% `counters`, ≤5% `sampled`) are a tagged suggestion, not a prediction. Cache-policy studies are separate: vary only policy, matched initial state, replay/rerun — never mixed with profiler overhead.

Synthetic fixture (deterministic unit test; not real top-k, not GPU data): 1 step/layer/owner, 2 tokens, top-2 → [7,9] and [7,11]; three 4 KiB experts; 7 and 11 resident, 9 on host; no eviction. Expect: 4 assignments, 3 unique demands = 12 KiB, 8/12 KiB ready, exactly one 4 KiB H2D (e9), warm pass 0 H2D.

Deliverable checks:
- [ ] Profiler-disabled path produces outputs identical to enabled (parity).
- [ ] Fixture invariants pass exactly.
- [ ] Report triage: top-issues list matches the ranked per-layer view; unknown attribution stays visible.
- [ ] No unverified physical-link claims anywhere in reports.

## 6. What exists vs what doesn't

- **Exists today:** this plan; the pinned URLs; the Stage 0 inventory and metadata-validation commands in §0.
- **Does not exist yet** (to be built on the host under `~/breadgin/`, or another operator-chosen workdir — not in this repo): inventory/manifest tooling, correctness oracle + fixtures, capture/replay, bench harness emitting versioned JSON. Minimal roles only — no remote service, no mandatory agent.
- Nothing has been built, downloaded, installed or benchmarked for this runbook.
