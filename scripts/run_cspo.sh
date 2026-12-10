#!/usr/bin/env bash
# Full CSPO run: inputs -> SFT-600 -> hidden states -> pairs -> reference
# log-probabilities -> weighted DPO + NLL training -> greedy test evaluation.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

bash "$SCRIPT_DIR/verify_inputs.sh"
bash "$SCRIPT_DIR/ensure_sft.sh"
bash "$SCRIPT_DIR/ensure_hidden.sh"

OUT="$CSPO_OUT"
if [[ "$RESET_OUTPUT" == "1" && -e "$OUT" ]]; then backup_dir "$OUT"; fi
RAW_PAIR_DIR="$OUT/pairs/raw"
PAIR_DIR="$OUT/pairs"
WEIGHTED_PAIRS="$PAIR_DIR/pairs_weighted.jsonl"
REF_PAIRS="$PAIR_DIR/pairs_weighted_with_ref.jsonl"
MODEL_OUT="$OUT/model"
VAL_OUT="$OUT/val"
FINAL_GREEDY_OUT="$OUT/final_greedy"
mkdir -p "$RAW_PAIR_DIR" "$PAIR_DIR" "$MODEL_OUT" "$VAL_OUT" "$FINAL_GREEDY_OUT"

echo "[stage 1/4] CSPO pair construction (cloud scoring + top 30%)"
"$PYTHON_BIN" -u "$SRC_DIR/build_cspo_pairs.py" \
  --support-rollouts-jsonl "$EXISTING_SPLIT/support_rollouts.jsonl" \
  --support-hidden-pt "$MEAN_SPLIT/support_hidden.pt" \
  --unlabeled-rollouts-jsonl "$EXISTING_SPLIT/unlabeled_rollouts.jsonl" \
  --unlabeled-hidden-pt "$MEAN_SPLIT/unlabeled_hidden.pt" \
  --output-dir "$RAW_PAIR_DIR" --prompt-pool "$CLOUD_PROMPT_POOL" \
  --support-prompts "$CLOUD_SUPPORT_PROMPTS" --banks "$CLOUD_BANKS" --balanced \
  --lambda-score "$CLOUD_LAMBDA_SCORE" --merge-frac "$CLOUD_MERGE_FRAC" \
  --top-m "$CLOUD_TOP_M" --bandwidth "$CLOUD_BANDWIDTH" --power "$CLOUD_POWER" \
  --min-core-size "$CLOUD_MIN_CORE_SIZE" --score-batch-size "$CLOUD_SCORE_BATCH_SIZE" \
  --l2-normalize-points --keep-pair-frac "$KEEP_PAIR_FRAC" \
  --min-valid-rollouts "$MIN_VALID_ROLLOUTS" \
  --pair-filter-min-chars "$PAIR_FILTER_MIN_CHARS" --pair-filter-max-chars "$PAIR_FILTER_MAX_CHARS" \
  --pair-filter-fail-if-empty --seed "$CLOUD_SEED"

cat "$RAW_PAIR_DIR/dpo_pair_summary.json"

echo "[stage 2/4] append vote-margin weights (pairs are not modified)"
"$PYTHON_BIN" -u "$SRC_DIR/add_pair_weights.py" \
  --input-pairs-jsonl "$RAW_PAIR_DIR/dpo_pairs.jsonl" \
  --rollouts-jsonl "$EXISTING_SPLIT/unlabeled_rollouts.jsonl" \
  --output-jsonl "$WEIGHTED_PAIRS" \
  --summary-json "$PAIR_DIR/pair_weight_summary.json" \
  --nll-alpha "$DPO_NLL_ALPHA" --expected-rollouts "$NUM_ROLLOUTS"

PAIR_COUNT=$(wc -l < "$WEIGHTED_PAIRS")
echo "[pairs] preference training uses $PAIR_COUNT unlabeled pairs"

echo "[stage 3/4] precompute reference log-probabilities from SFT-600"
patch_adapter "$SFT_MODEL_DIR"
"$PYTHON_BIN" -u "$SRC_DIR/train_weighted_dpo.py" precompute \
  --model-name "$SFT_MODEL_DIR" \
  --pairs-jsonl "$WEIGHTED_PAIRS" --output-jsonl "$REF_PAIRS" \
  --max-length "$DPO_MAX_LENGTH" \
  --batch-size "$DPO_BATCH_SIZE" --dtype "$MODEL_DTYPE" --seed 44

echo "[stage 4/4] weighted DPO + length-normalized chosen NLL, then greedy test evaluation"
"$PYTHON_BIN" -u "$SRC_DIR/train_weighted_dpo.py" train \
  --model-name "$SFT_MODEL_DIR" \
  --pairs-jsonl "$REF_PAIRS" --output-dir "$MODEL_OUT" \
  --max-length "$DPO_MAX_LENGTH" \
  --batch-size "$DPO_BATCH_SIZE" --grad-accum "$DPO_GRAD_ACCUM" \
  --epochs "$DPO_EPOCHS" --lr "$DPO_LR" --warmup-ratio "$DPO_WARMUP_RATIO" \
  --scheduler "$DPO_SCHEDULER" --beta "$DPO_BETA" --dtype "$MODEL_DTYPE" \
  --gradient-checkpointing --val-jsonl "$EXISTING_SPLIT/dev.jsonl" \
  --test-jsonl "$EXISTING_SPLIT/test.jsonl" --val-output-dir "$VAL_OUT" \
  --final-eval-output-dir "$FINAL_GREEDY_OUT" --val-num-examples "$DEV_NUM" \
  --eval-batch-size "$EVAL_BATCH_SIZE" --max-input-length "$MAX_INPUT_LENGTH" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --early-stopping-patience "$DPO_EARLY_STOPPING_PATIENCE" \
  --early-stopping-min-delta "$DPO_EARLY_STOPPING_MIN_DELTA" --seed 45

cat <<EOF
============================================================
[done] pair summary:    $RAW_PAIR_DIR/dpo_pair_summary.json
[done] weight summary:  $PAIR_DIR/pair_weight_summary.json
[done] weighted pairs:  $WEIGHTED_PAIRS
[done] model:           $MODEL_OUT
[done] test accuracy:   $FINAL_GREEDY_OUT/eval_summary.json
============================================================
EOF
