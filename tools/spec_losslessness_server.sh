#!/usr/bin/env bash
# Server-path spec-decode losslessness gate (qwen4 + DFlash2).
#
# The CLI losslessness gate (generate) exercises the engine path; this gate
# exercises the HTTP SERVER path (pipeline decode loop + worker staging),
# which uses the same deferred-commit protocol but a separate code path
# (see notes/qwen4/SPEC_COMMIT_DESIGN.md, "Server path" section).
#
# Per mode: start the server on a test port WITH the drafter, generate a
# fixed prompt at temperature 0 via /v1/completions, stop the server, start
# it again with --no-dflash2, generate the same prompt, and require the two
# completions to be BYTE-IDENTICAL.
#
# Modes:
#   k3       - fixed verify depth K=3 (BREADGIN_DFLASH2_K=3)
#   adaptive - EMA-driven adaptive depth (default heuristic)
#   mtp1|mtp2|mtp3 - qwen4 native MTP drafter, fixed draft depth K (1..3);
#                    baseline side uses --drafter none
#
# Usage: tools/spec_losslessness_server.sh [modes...]   (default: k3 adaptive)
#
# Env overrides: BIN, MODEL_DIR, DFLASH2_DIR, PORT, MAX_TOKENS, PROMPT,
#                SERVED_MODEL_NAME, GPU_MEMORY_UTILIZATION, MAX_SEQ_LEN
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"

BIN="${BIN:-$DIR/target/release/breadgin}"
MODEL_DIR="${MODEL_DIR:-./models/Qwen4-35B-A3B-GPTQ-Int4}"
DFLASH2_DIR="${DFLASH2_DIR:-./models/Qwen4-35B-A3B-Dflash2}"
PORT="${PORT:-8931}"
MAX_TOKENS="${MAX_TOKENS:-256}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.95}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-0}"
# Technical prompt (not prose) so acceptance is non-trivial and the verify
# path exercises both full and partial acceptance over 256 tokens.
PROMPT="${PROMPT:-In rotary position embeddings (RoPE), the rotation applied to head-dimension pair (2i, 2i+1) at position m uses angle theta_i = base^(-2i/d). Explain precisely why the attention score between positions m and n depends only on m - n, deriving it from the complex-exponential form of the query and key rotations. Then explain one practical consequence for position interpolation when extending context length.}"

MODES=("$@")
if [ ${#MODES[@]} -eq 0 ]; then MODES=(k3 adaptive); fi

if [ ! -x "$BIN" ]; then
  echo "Binary not found at $BIN — build it first (CUDA_ARCH=sm_120 CUDA_HOME=/opt/cuda cargo build --release)." >&2
  exit 1
fi

TMPDIR_G="$(mktemp -d)"
cleanup() {
  [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2>/dev/null || true
  [ -n "${SERVER_PID:-}" ] && wait "$SERVER_PID" 2>/dev/null || true
  rm -rf "$TMPDIR_G"
}
trap cleanup EXIT

wait_up() {
  for _ in $(seq 1 600); do
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then return 0; fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "server exited during startup — log tail:" >&2
      tail -20 "$1" >&2
      return 1
    fi
    sleep 2
  done
  echo "server did not come up within timeout — log tail:" >&2
  tail -20 "$1" >&2
  return 1
}

gen_once() { # $1 = output file
  local body
  body=$(jq -n --arg p "$PROMPT" --arg m "$SERVED_MODEL_NAME" --argjson t "$MAX_TOKENS" \
    '{model: $m, prompt: $p, max_tokens: $t, temperature: 0}')
  curl -sf "http://127.0.0.1:${PORT}/v1/completions" \
    -H 'Content-Type: application/json' -d "$body" \
    | jq -r '.choices[0].text' > "$1"
}

start_server() { # $1 = log file, rest = extra serve args
  local log=$1; shift
  "$BIN" serve \
    --model-dir "$MODEL_DIR" \
    --host 127.0.0.1 --port "$PORT" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --max-seq-len "$MAX_SEQ_LEN" \
    --no-vision \
    "$@" >"$log" 2>&1 &
  SERVER_PID=$!
}

stop_server() {
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  unset SERVER_PID
}

run_mode() { # $1 = mode name
  local mode=$1
  local spec_out="$TMPDIR_G/spec_${mode}.txt"
  local base_out="$TMPDIR_G/base_${mode}.txt"
  echo "=== [$mode] starting server WITH drafter (port $PORT) ==="
  case "$mode" in
    k3)       BREADGIN_DFLASH2_K=3 start_server "$TMPDIR_G/serve_spec_${mode}.log" --dflash2-dir "$DFLASH2_DIR" ;;
    adaptive) start_server "$TMPDIR_G/serve_spec_${mode}.log" --dflash2-dir "$DFLASH2_DIR" ;;
    mtp*)
      local k="${mode#mtp}"
      start_server "$TMPDIR_G/serve_spec_${mode}.log" --drafter mtp --mtp-k "$k"
      ;;
    *) echo "unknown mode: $mode" >&2; exit 1 ;;
  esac
  wait_up "$TMPDIR_G/serve_spec_${mode}.log"
  gen_once "$spec_out"
  stop_server

  echo "=== [$mode] starting baseline (--drafter none) ==="
  start_server "$TMPDIR_G/serve_base_${mode}.log" --drafter none
  wait_up "$TMPDIR_G/serve_base_${mode}.log"
  gen_once "$base_out"
  stop_server

  if cmp -s "$spec_out" "$base_out"; then
    echo "PASS [$mode]: outputs byte-identical ($(wc -c < "$spec_out") bytes)"
  else
    echo "FAIL [$mode]: outputs differ (spec=$(wc -c < "$spec_out") bytes, base=$(wc -c < "$base_out") bytes)"
    echo "--- first diff ---"
    diff "$base_out" "$spec_out" | head -10 || true
    exit 1
  fi
}

for m in "${MODES[@]}"; do
  run_mode "$m"
done
echo "ALL MODES PASS"
