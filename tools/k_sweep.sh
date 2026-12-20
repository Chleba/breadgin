#!/usr/bin/env bash
# Server K-sweep perf: plain / dflash2 K=3 / mtp K=1,2,3 on qwen4.
# One server start per mode; non-streaming /v1/completions, temp 0,
# max_tokens 700; timing from curl wall clock + usage.completion_tokens.
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"
BIN="$DIR/target/release/breadgin"
MODEL_DIR="./models/Qwen4-35B-A3B-GPTQ-Int4"
DFLASH2_DIR="./models/Qwen4-35B-A3B-Dflash2"
PORT=8932
OUT="$DIR/evidence/mtp/sweep"
mkdir -p "$OUT"
PROMPT="Write a comprehensive, detailed essay on the history of computing, from the abacus and mechanical calculators through vacuum tubes, transistors, integrated circuits, microprocessors, and modern GPUs and accelerators. Cover the key people, machines, and architectural ideas of each era, and explain how the industry arrived at today's parallel, domain-specific hardware."

SERVER_PID=""
cleanup() {
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null
  [ -n "$SERVER_PID" ] && wait "$SERVER_PID" 2>/dev/null
  SERVER_PID=""
}
trap cleanup EXIT

wait_up() {
  for _ in $(seq 1 300); do
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then return 0; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "server exited during startup — log tail:" >&2; tail -20 "$1" >&2; return 1
    fi
    sleep 2
  done
  echo "server did not come up" >&2; return 1
}

run_mode() { # $1 = name, rest = extra args (env already set by caller)
  local name=$1; shift
  local log="$OUT/serve_${name}.log"
  echo "=== [$name] starting server ==="
  "$BIN" serve \
    --model-dir "$MODEL_DIR" \
    --host 127.0.0.1 --port "$PORT" \
    --served-model-name qwen4 \
    --gpu-memory-utilization 0.95 \
    --no-vision \
    "$@" >"$log" 2>&1 &
  SERVER_PID=$!
  wait_up "$log" || return 1
  local body json t0 t1 wall
  body=$(jq -n --arg p "$PROMPT" '{model:"qwen4", prompt:$p, max_tokens:700, temperature:0}')
  for i in 1 2 3; do
    t0=$(date +%s.%N)
    if ! json=$(curl -sf "http://127.0.0.1:${PORT}/v1/completions" \
         -H 'Content-Type: application/json' -d "$body"); then
      echo "[$name] curl FAILED"; cleanup; return 1
    fi
    t1=$(date +%s.%N)
    wall=$(python3 -c "print(f'{$t1-$t0:.3f}')")
    echo "$json" > "$OUT/resp_${name}_r$i.json"
    echo "$wall" > "$OUT/wall_${name}_r$i.txt"
    python3 - "$OUT/resp_${name}_r$i.json" "$wall" "$name" "$i" <<'EOF'
import json,sys
d=json.load(open(sys.argv[1])); wall=float(sys.argv[2]); name=sys.argv[3]; r=sys.argv[4]
u=d["usage"]; ct=u["completion_tokens"]
print(f"[{name} r{r}] completion_tokens={ct} wall={wall}s tok/s={ct/wall:.1f} finish={d['choices'][0].get('finish_reason')}")
EOF
  done
  cleanup
  sleep 2
  if pgrep -f "breadgin serve" >/dev/null; then
    echo "[$name] WARNING: server process still alive"; pgrep -af "breadgin serve"
  else
    echo "[$name] server confirmed stopped"
  fi
}

BREADGIN_SPEC_PROFILE=1 run_mode plain --drafter none
BREADGIN_SPEC_PROFILE=1 BREADGIN_DFLASH2_K=3 run_mode dfk3 --dflash2-dir "$DFLASH2_DIR"
BREADGIN_SPEC_PROFILE=1 run_mode mtp1 --drafter mtp --mtp-k 1
BREADGIN_SPEC_PROFILE=1 run_mode mtp2 --drafter mtp --mtp-k 2
BREADGIN_SPEC_PROFILE=1 run_mode mtp3 --drafter mtp --mtp-k 3
echo "SWEEP DONE"
