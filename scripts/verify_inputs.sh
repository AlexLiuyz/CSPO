#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
errors=0
for f in support_prompts.jsonl support_rollouts.jsonl unlabeled_rollouts.jsonl dev.jsonl test.jsonl; do
  p="$EXISTING_SPLIT/$f"
  if [[ -s "$p" ]]; then printf '[ok] %-30s %s rows\n' "$f" "$(wc -l < "$p")"; else echo "[missing] $p"; errors=$((errors+1)); fi
done
[[ -d "$BASE_MODEL" ]] || { echo "[missing] base model: $BASE_MODEL"; errors=$((errors+1)); }
if [[ "$errors" -ne 0 ]]; then exit 1; fi
cat <<EOF
[ok] data root: $DATA_ROOT
[ok] split:     $EXISTING_SPLIT
[ok] base:      $BASE_MODEL
[sft]           $SFT_MODEL_DIR
[hidden]        $MEAN_SPLIT
EOF
