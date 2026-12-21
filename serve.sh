#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${BIN:-$DIR/target/release/breadgin}"

if [ ! -x "$BIN" ]; then
  if command -v breadgin >/dev/null 2>&1; then
    BIN="$(command -v breadgin)"
  else
    echo "Binary not found at $BIN — run ./install.sh first." >&2
    exit 1
  fi
fi

MODEL_DIR="${MODEL_DIR:-${BREADGIN_MODEL_DIR:-./models/GLM-5.3-Flash-W4A16-MTP}}"
DFLASH2_DIR="${DFLASH2_DIR:-${BREADGIN_DFLASH2_DIR:-./models/GLM-5.3-Flash-DFlash2}}"

EXTRA_ARGS=()
if [ -d "$DFLASH2_DIR" ]; then
  EXTRA_ARGS+=(--dflash2-dir "$DFLASH2_DIR")
fi
if [ -n "${SERVED_MODEL_NAME:-}" ]; then
  EXTRA_ARGS+=(--served-model-name "$SERVED_MODEL_NAME")
fi

exec "$BIN" serve \
  --model-dir "$MODEL_DIR" \
  --host "${HOST:-0.0.0.0}" \
  --port "${PORT:-8000}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.95}" \
  --max-seq-len "${MAX_SEQ_LEN:-0}" \
  --max-num-seqs "${MAX_NUM_SEQS:-4}" \
  --max-chunk-tokens "${MAX_CHUNK_TOKENS:-2048}" \
  --parallel "${PARALLEL:-auto}" \
  --profiler "${PROFILER:-off}" \
  "${EXTRA_ARGS[@]}" \
  "$@"
