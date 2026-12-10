#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"
if [[ -s "$SFT_MODEL_DIR/adapter_config.json" && "${FORCE_RETRAIN_SFT:-0}" != "1" ]]; then
  patch_adapter "$SFT_MODEL_DIR"
  echo "[skip] reuse shared SFT-600: $SFT_MODEL_DIR"
  exit 0
fi
[[ "$RUN_SFT_IF_MISSING" == "1" ]] || { echo "[error] SFT missing: $SFT_MODEL_DIR" >&2; exit 1; }
if [[ -e "$SFT_MODEL_DIR" ]]; then backup_dir "$SFT_MODEL_DIR"; fi
"$PYTHON_BIN" -u "$SRC_DIR/train_sft.py" \
  --model-name "$BASE_MODEL" \
  --train-jsonl "$EXISTING_SPLIT/support_prompts.jsonl" \
  --output-dir "$SFT_MODEL_DIR" \
  --max-length "$SFT_MAX_LENGTH" --epochs "$SFT_EPOCHS" \
  --batch-size "$SFT_BATCH_SIZE" --grad-accum "$SFT_GRAD_ACCUM" \
  --lr "$SFT_LR" --dtype "$MODEL_DTYPE" \
  --lora-r "$SFT_LORA_R" --lora-alpha "$SFT_LORA_ALPHA" \
  --lora-dropout "$SFT_LORA_DROPOUT" --gradient-checkpointing --seed 42 --force
patch_adapter "$SFT_MODEL_DIR"
