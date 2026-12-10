#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
mkdir -p "$MEAN_SPLIT"
for which in support unlabeled; do
  rollouts="$EXISTING_SPLIT/${which}_rollouts.jsonl"
  hidden="$MEAN_SPLIT/${which}_hidden.pt"
  if [[ -s "$hidden" ]]; then
    echo "[skip] existing hidden: $hidden"
  else
    echo "[extract] $which response-token mean hidden states"
    "$PYTHON_BIN" -u "$SRC_DIR/rollout_pipeline.py" extract_mean \
      --rollouts-jsonl "$rollouts" --output-pt "$hidden" \
      --model-name "$BASE_MODEL" \
      --batch-size "$EXTRACT_BATCH_SIZE" --shard-size "$EXTRACT_SHARD_SIZE" \
      --max-length "$EXTRACT_MAX_LENGTH" --dtype "$MODEL_DTYPE" --save-dtype float16
  fi
done
