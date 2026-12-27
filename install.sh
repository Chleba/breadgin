#!/usr/bin/env bash
# Community installer & builder for BreadGin (Native Rust + CUDA Inference Engine: GLM-5.3-Flash · Qwen4-35B-A3B · NemoChonk-Nano-95B)
# Usage:
#   ./install.sh                                      # Build + install to ~/.local/bin + optional model download prompt
#   ./install.sh --download-models --models-dir=./models  # Build + install + auto-download W4A16 target & DFlash2 drafter
#   ./install.sh --no-install --skip-models           # Build only (leaves binary at ./target/release/breadgin)
#   CUDA_ARCH=sm_80 ./install.sh                      # Override target GPU SM architecture (default: auto-detected)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/bin}"
MODELS_DIR="${MODELS_DIR:-$ROOT_DIR/models}"
TARGET_REPO="canada-quant/GLM-5.3-Flash-W4A16-MTP"
DFLASH2_REPO="incoai/GLM-5.3-Flash-DFlash2"
DO_INSTALL=1
RUN_TESTS=0
DOWNLOAD_MODELS="ask" # ask | yes | no

for arg in "$@"; do
  case "$arg" in
    --no-install)      DO_INSTALL=0 ;;
    --test)            RUN_TESTS=1 ;;
    --download-models) DOWNLOAD_MODELS="yes" ;;
    --skip-models)     DOWNLOAD_MODELS="no" ;;
    --models-dir=*)    MODELS_DIR="${arg#*=}" ;;
    --prefix=*)        INSTALL_DIR="${arg#*=}/bin" ;;
    -h|--help)
      echo "Usage: ./install.sh [OPTIONS]"
      echo "Options:"
      echo "  --no-install           Build binary in ./target/release/breadgin without copying to INSTALL_DIR"
      echo "  --test                 Run Rust unit tests after building"
      echo "  --download-models      Download GLM-5.3-Flash-W4A16-MTP (~178 GiB) + DFlash2 (~2.2 GiB) from HuggingFace"
      echo "  --skip-models          Skip the interactive model download prompt"
      echo "  --models-dir=PATH      Target directory for model downloads (default: ./models)"
      echo "  --prefix=PATH          Install binary to PATH/bin (default: ~/.local/bin)"
      echo "Env overrides: CUDA_HOME, CUDA_ARCH (default: auto), INSTALL_DIR, MODELS_DIR"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (use --help)" >&2
      exit 1
      ;;
  esac
done

log()  { printf "\033[1;34m[breadgin]\033[0m %s\n" "$*"; }
ok()   { printf "\033[1;32m[   OK      ]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[   WARN    ]\033[0m %s\n" "$*"; }
err()  { printf "\033[1;31m[   ERROR   ]\033[0m %s\n" "$*" >&2; exit 1; }

# 1. Check basic build tools (make, g++, curl)
log "Checking host build tools..."
MISSING_PKGS=()
command -v make >/dev/null 2>&1 || MISSING_PKGS+=(make)
command -v g++  >/dev/null 2>&1 || MISSING_PKGS+=(g++)
command -v curl >/dev/null 2>&1 || MISSING_PKGS+=(curl)

if [ ${#MISSING_PKGS[@]} -gt 0 ]; then
  warn "Missing host tools: ${MISSING_PKGS[*]}"
  if command -v apt-get >/dev/null 2>&1 && [ "$(id -u)" -eq 0 ]; then
    apt-get update && apt-get install -y build-essential curl
  elif command -v apt-get >/dev/null 2>&1 && command -v sudo >/dev/null 2>&1; then
    log "Installing build-essential curl via sudo apt-get..."
    sudo apt-get update && sudo apt-get install -y build-essential curl
  else
    err "Please install missing packages (${MISSING_PKGS[*]}) and re-run ./install.sh"
  fi
fi
ok "Host build tools ready (make, g++, curl)"

# 2. Check NVIDIA driver & GPUs
if command -v nvidia-smi >/dev/null 2>&1; then
  log "Detected NVIDIA GPUs:"
  nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv,noheader | sed 's/^/    /'
  if [ -z "${CUDA_ARCH:-}" ]; then
    CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d ' .')"
    if [ -n "$CAP" ] && [ "$CAP" -ge 80 ] 2>/dev/null; then
      CUDA_ARCH="sm_${CAP}"
      log "Auto-selected CUDA_ARCH=${CUDA_ARCH} from detected GPU compute capability"
    else
      CUDA_ARCH="sm_80"
    fi
  fi
else
  warn "nvidia-smi not found in PATH; continuing build with CUDA_ARCH=${CUDA_ARCH:-sm_80}"
  CUDA_ARCH="${CUDA_ARCH:-sm_80}"
fi
export CUDA_ARCH

# 3. Auto-detect CUDA Toolkit (12.x / 13.x)
detect_cuda_home() {
  if [ -n "${CUDA_HOME:-}" ] && [ -x "${CUDA_HOME}/bin/nvcc" ]; then echo "$CUDA_HOME"; return; fi
  if [ -n "${CUDA_PATH:-}" ] && [ -x "${CUDA_PATH}/bin/nvcc" ]; then echo "$CUDA_PATH"; return; fi
  if command -v nvcc >/dev/null 2>&1; then
    dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")"
    return
  fi
  if [ -x /usr/local/cuda/bin/nvcc ]; then echo "/usr/local/cuda"; return; fi
  local newest
  newest="$(ls -d /usr/local/cuda-* 2>/dev/null | sort -V | tail -n1 || true)"
  if [ -n "$newest" ] && [ -x "${newest}/bin/nvcc" ]; then echo "$newest"; return; fi
  return 1
}

CUDA_HOME="$(detect_cuda_home || true)"
if [ -z "$CUDA_HOME" ]; then
  err "CUDA Toolkit (nvcc) not found. Install NVIDIA CUDA Toolkit 12.x or 13.x (https://developer.nvidia.com/cuda-downloads) or set CUDA_HOME=/usr/local/cuda and re-run ./install.sh"
fi
export CUDA_HOME
NVCC_VER="$("$CUDA_HOME/bin/nvcc" --version | grep -oE 'release [0-9]+\.[0-9]+' | head -n1 || true)"
ok "CUDA Toolkit found at ${CUDA_HOME} (${NVCC_VER}, target arch=${CUDA_ARCH})"

# Verify cuBLAS library is present
if [ ! -e "${CUDA_HOME}/lib64/libcublas.so" ] && [ ! -e "${CUDA_HOME}/targets/x86_64-linux/lib/libcublas.so" ]; then
  err "libcublas.so not found under ${CUDA_HOME}. Please install the CUDA cuBLAS development package (e.g. libcublas-dev)."
fi

# 4. Install Rust toolchain via rustup if missing
export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
  log "Rust toolchain not found — installing stable Rust via rustup..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="$HOME/.cargo/bin:$PATH"
fi
ok "Rust toolchain ready ($(rustc --version))"

# 5. Build native CUDA kernels + Rust release binary (with embedded CUDA rpath!)
log "Building breadgin (CUDA_HOME=${CUDA_HOME}, CUDA_ARCH=${CUDA_ARCH})..."
cd "$ROOT_DIR"
make -C cuda CUDA_HOME="$CUDA_HOME" CUDA_ARCH="$CUDA_ARCH" all
cargo build --release --bin breadgin

BIN_PATH="$ROOT_DIR/target/release/breadgin"
ok "Built release binary: ${BIN_PATH}"

# Verify embedded native SASS ELF cubin (capture first to avoid SIGPIPE under pipefail + grep -q)
ELF_LIST="$("$CUDA_HOME/bin/cuobjdump" --list-elf "$BIN_PATH" 2>&1 || true)"
if grep -q "${CUDA_ARCH}.cubin" <<<"$ELF_LIST"; then
  ok "Verified embedded native ${CUDA_ARCH} SASS cubin in binary"
else
  err "Missing ${CUDA_ARCH}.cubin in built binary!"
fi

if [ "$RUN_TESTS" -eq 1 ]; then
  log "Running Rust unit tests..."
  cargo test --release
  ok "All unit tests passed"
fi

# 6. Install binary to INSTALL_DIR
if [ "$DO_INSTALL" -eq 1 ]; then
  mkdir -p "$INSTALL_DIR"
  cp -f "$BIN_PATH" "$INSTALL_DIR/breadgin"
  chmod +x "$INSTALL_DIR/breadgin"
  ok "Installed binary to ${INSTALL_DIR}/breadgin"
  if ! echo ":$PATH:" | grep -q ":${INSTALL_DIR}:"; then
    warn "${INSTALL_DIR} is not in your PATH. Add: export PATH=\"${INSTALL_DIR}:\$PATH\""
  fi
fi

# 7. Optional model checkpoint download from HuggingFace
download_hf_repo() {
  local repo="$1"
  local dest="$2"
  mkdir -p "$dest"
  if command -v hf >/dev/null 2>&1; then
    hf download "$repo" --local-dir "$dest"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$repo" --local-dir "$dest"
  elif command -v python3 >/dev/null 2>&1 && python3 -c "import huggingface_hub" >/dev/null 2>&1; then
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download('$repo', local_dir='$dest')"
  else
    log "Installing huggingface_hub CLI into user Python environment..."
    if command -v uv >/dev/null 2>&1; then
      uv tool install --quiet huggingface_hub || python3 -m pip install --user -U huggingface_hub
    elif command -v python3 >/dev/null 2>&1; then
      python3 -m pip install --user -U huggingface_hub
    else
      err "Neither 'hf', 'huggingface-cli', nor 'python3' found. Install huggingface_hub (pip install -U huggingface_hub) and download $repo manually."
    fi
    export PATH="$HOME/.local/bin:$PATH"
    if command -v hf >/dev/null 2>&1; then
      hf download "$repo" --local-dir "$dest"
    elif command -v huggingface-cli >/dev/null 2>&1; then
      huggingface-cli download "$repo" --local-dir "$dest"
    else
      python3 -c "from huggingface_hub import snapshot_download; snapshot_download('$repo', local_dir='$dest')"
    fi
  fi
}

if [ "$DOWNLOAD_MODELS" = "ask" ] && [ -t 0 ]; then
  echo ""
  echo "Models required for breadgin:"
  echo "  1) Target (W4A16 INT4 + BF16 Vision, ~178 GiB): https://huggingface.co/${TARGET_REPO}"
  echo "  2) DFlash2 Drafter (lossless K=7, ~2.2 GiB):    https://huggingface.co/${DFLASH2_REPO}"
  echo ""
  read -r -p "Download both checkpoints from HuggingFace now? [y/N] " REPLY
  if [[ "$REPLY" =~ ^[Yy]$ ]]; then
    read -r -p "Destination directory [${MODELS_DIR}]: " USER_MODELS_DIR
    if [ -n "$USER_MODELS_DIR" ]; then
      MODELS_DIR="$USER_MODELS_DIR"
    fi
    DOWNLOAD_MODELS="yes"
  else
    DOWNLOAD_MODELS="no"
  fi
fi

if [ "$DOWNLOAD_MODELS" = "yes" ]; then
  mkdir -p "$MODELS_DIR"
  AVAIL_GB="$(df -BG --output=avail "$MODELS_DIR" 2>/dev/null | tail -n1 | tr -dc '0-9' || echo 0)"
  if [ -n "$AVAIL_GB" ] && [ "$AVAIL_GB" -gt 0 ] && [ "$AVAIL_GB" -lt 185 ]; then
    warn "Destination ${MODELS_DIR} has ${AVAIL_GB} GiB free (~181 GiB needed for both checkpoints)."
  fi
  log "Downloading target checkpoint: https://huggingface.co/${TARGET_REPO} -> ${MODELS_DIR}/GLM-5.3-Flash-W4A16-MTP"
  download_hf_repo "$TARGET_REPO" "${MODELS_DIR}/GLM-5.3-Flash-W4A16-MTP"
  ok "Downloaded GLM-5.3-Flash-W4A16-MTP"

  log "Downloading DFlash2 drafter: https://huggingface.co/${DFLASH2_REPO} -> ${MODELS_DIR}/GLM-5.3-Flash-DFlash2"
  download_hf_repo "$DFLASH2_REPO" "${MODELS_DIR}/GLM-5.3-Flash-DFlash2"
  ok "Downloaded GLM-5.3-Flash-DFlash2"
fi

echo ""
echo "============================================================================"
echo "  breadgin installation complete!"
echo "============================================================================"
echo ""
echo "Model checkpoints (HuggingFace):"
echo "  Target (W4A16 + Vision, 178 GiB): https://huggingface.co/${TARGET_REPO}"
echo "  DFlash2 Drafter (2.2 GiB):        https://huggingface.co/${DFLASH2_REPO}"
echo ""
if [ "$DOWNLOAD_MODELS" != "yes" ]; then
  echo "To download models later:"
  echo "  hf download ${TARGET_REPO} --local-dir ${MODELS_DIR}/GLM-5.3-Flash-W4A16-MTP"
  echo "  hf download ${DFLASH2_REPO} --local-dir ${MODELS_DIR}/GLM-5.3-Flash-DFlash2"
  echo ""
fi
echo "Quick start (auto-detects GLM-5.3-Flash, Qwen4-35B-A3B, or NemoChonk-Nano-95B from --model-dir):"
echo ""
echo "  # 1) GLM-5.3-Flash — Full 1M context x 3 slots (auto-discovers sibling DFlash2):"
echo "  breadgin serve \\"
echo "    --model-dir ${MODELS_DIR}/GLM-5.3-Flash-W4A16-MTP \\"
echo "    --dflash2-dir ${MODELS_DIR}/GLM-5.3-Flash-DFlash2 \\"
echo "    --gpu-memory-utilization 0.95 \\"
echo "    --max-seq-len 1048576 --max-num-seqs 3 --port 8000"
echo ""
echo "  # 2) NemoChonk-Nano-95B (Mistral 5 Nano) — 2x PP2 replica pool on 4x 64 GiB GPUs:"
echo "  breadgin serve \\"
echo "    --model-dir ${MODELS_DIR}/NemoChonk-Nano-95B-A7B-Preview \\"
echo "    --parallel auto --gpu-memory-utilization 0.95 --max-num-seqs 4 --port 8000"
echo ""
echo "  # 3) Qwen4-35B-A3B (1x RTX 5090 sm_120) — Native MTP K=2 drafter:"
echo "  breadgin serve \\"
echo "    --model-dir ${MODELS_DIR}/Qwen4-35B-A3B-GPTQ-Int4 \\"
echo "    --drafter mtp --mtp-k 2 --no-vision --port 8000"
echo ""
