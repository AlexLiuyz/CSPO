#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_FILE=${CONFIG_FILE:-$ROOT/configs/gsm8k_llama3_8b.env}
GPU_ID=${GPU_ID:-0}
LOG_DIR=${LOG_DIR:-$ROOT/logs}
PID_DIR=${PID_DIR:-$ROOT/pids}
mkdir -p "$LOG_DIR" "$PID_DIR"
LOG="$LOG_DIR/cspo_$(date +%Y%m%d_%H%M%S).log"
RUNNER="$ROOT/scripts/run_cspo.sh"
nohup env CUDA_VISIBLE_DEVICES="$GPU_ID" CONFIG_FILE="$CONFIG_FILE" \
  GPU_ID="$GPU_ID" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  bash -lc "$RUNNER" >"$LOG" 2>&1 < /dev/null &
PID=$!
printf '%s\n%s\n' "$PID" "$LOG" > "$PID_DIR/cspo.pid"
echo "[started] CSPO PID=$PID GPU=$GPU_ID"
echo "[log] $LOG"
echo "tail -f '$LOG'"
