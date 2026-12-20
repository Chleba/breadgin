#!/usr/bin/env bash
# Gate (d): in-server BREADGIN_DECODE_PROFILE=3 A/B for BREADGIN_GDN_INT8.
# Usage: tools/gdn_int8_ab.sh on|off
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$DIR"
MODE="${1:?on|off}"
PORT="${PORT:-8933}"
BIN=./target/release/breadgin
MODEL_DIR=./models/Qwen4-35B-A3B-GPTQ-Int4
PROMPT="Write a comprehensive, detailed essay on the history of computing, from the abacus and mechanical calculators through vacuum tubes, transistors, integrated circuits, microprocessors, and modern GPUs."
LOG="/tmp/gdn_int8_ab_${MODE}.log"
rm -f "$LOG"

if [ "$MODE" = "on" ]; then
  export BREADGIN_GDN_INT8=1
else
  unset BREADGIN_GDN_INT8 || true
fi
export BREADGIN_DECODE_PROFILE=3

"$BIN" serve --model-dir "$MODEL_DIR" --no-vision --host 127.0.0.1 --port "$PORT" \
  --served-model-name qwen4 >"$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true; wait $SERVER_PID 2>/dev/null || true' EXIT

for _ in $(seq 1 300); do
  curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 && break
  sleep 2
done
curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null || { echo "server up failed"; tail -5 "$LOG"; exit 1; }

jq -n --arg p "$PROMPT" '{model:"qwen4", prompt:$p, max_tokens:128, temperature:0}' \
  | curl -sf "http://127.0.0.1:${PORT}/v1/completions" -H 'Content-Type: application/json' -d @- \
  | jq -r '.choices[0].text' > "/tmp/gdn_int8_ab_${MODE}.txt"
echo "generated $(wc -c < /tmp/gdn_int8_ab_${MODE}.txt) bytes"
sleep 1
