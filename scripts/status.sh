#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIDFILE="$ROOT/pids/cspo.pid"
if [[ ! -s "$PIDFILE" ]]; then echo "[not found] $PIDFILE"; exit 1; fi
PID=$(sed -n '1p' "$PIDFILE")
LOG=$(sed -n '2p' "$PIDFILE")
if kill -0 "$PID" 2>/dev/null; then echo "[running] PID=$PID"; ps -fp "$PID"; else echo "[finished/stopped] PID=$PID"; fi
echo "[log] $LOG"
tail -n 30 "$LOG" 2>/dev/null || true
