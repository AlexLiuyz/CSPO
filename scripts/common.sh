#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CONFIG_FILE=${CONFIG_FILE:-$DEFAULT_ROOT/configs/gsm8k_llama3_8b.env}
[[ -f "$CONFIG_FILE" ]] || { echo "[error] config missing: $CONFIG_FILE" >&2; exit 1; }
set -a
# shellcheck disable=SC1090
source "$CONFIG_FILE"
set +a
PROJECT_ROOT=${PROJECT_ROOT:-$DEFAULT_ROOT}
SRC_DIR="$PROJECT_ROOT/src"
LOG_DIR=${LOG_DIR:-$PROJECT_ROOT/logs}
PID_DIR=${PID_DIR:-$PROJECT_ROOT/pids}
mkdir -p "$LOG_DIR" "$PID_DIR" "$RUN_ROOT" "$HF_HOME"

if [[ -n "${PYTHON:-}" && "$PYTHON" != "auto" && -x "$PYTHON" ]]; then
  PYTHON_BIN="$PYTHON"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python)"
else
  PYTHON_BIN="$(command -v python3 || echo python3)"
fi
[[ -x "$PYTHON_BIN" ]] || { echo "[error] Python unavailable: $PYTHON_BIN" >&2; exit 1; }

export PYTHONPATH="$SRC_DIR:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
if [[ "${OFFLINE_MODE:-1}" == "1" ]]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
fi

require_file(){ [[ -s "$1" ]] || { echo "[error] missing/empty: $1" >&2; exit 1; }; }
require_dir(){ [[ -d "$1" ]] || { echo "[error] missing directory: $1" >&2; exit 1; }; }
backup_dir(){ if [[ -e "$1" ]]; then mv "$1" "$1.backup_$(date +%Y%m%d_%H%M%S)"; fi; }
patch_adapter(){
  if [[ -s "$1/adapter_config.json" ]]; then
    "$PYTHON_BIN" "$SRC_DIR/patch_adapter_base.py" --adapter-dir "$1" --base-model "$BASE_MODEL"
  fi
}
