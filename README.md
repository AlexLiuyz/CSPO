# CSPO: Hidden-State Cloud Geometry for Semi-Supervised Preference Optimization in LLM Reasoning

Code for **CSPO** (Cloud-guided Semi-supervised Preference Optimization) on
**GSM8K with Meta-Llama-3-8B** (AAAI 2027).

This release covers the GSM8K / Llama-3-8B experiment only.

## Method overview

| Step | What happens | Paper | Code |
|---|---|---|---|
| 1. Split | 600 labeled problems, 773 dev, 6,100 unlabeled, 1,319 test | Setup | `src/rollout_pipeline.py prepare` |
| 2. Rollouts | The base model samples K = 8 rollouts per labeled and unlabeled problem (`generate` defaults: temperature 1.0, top-p 0.95, top-k 50; at most 512 new tokens) | Problem Setup | `src/rollout_pipeline.py generate` |
| 3. SFT-600 | LoRA SFT of the base model on the gold solutions of the 600 labeled problems; the result π_SFT initializes preference training and is the reference policy | Problem Setup | `scripts/ensure_sft.sh`, `src/train_sft.py` |
| 4. Embeddings | Mean of the final-layer response-token hidden states of the frozen base model, L2-normalized | Eq. (1) | `src/rollout_pipeline.py extract_mean` |
| 5. Cloud score | Labeled rollouts form correct / incorrect pools; R = 20 balanced banks of 200 labeled problems; early-H0 components (ρ = 0.2, min size 2); size-weighted kernel over the q = 5 nearest components (p = 2, τ = 2.0); s = S⁺ − λ_neg·S⁻ (λ_neg = 1) averaged over banks | Eqs. (2)–(3) | `src/cloud_scoring.py` |
| 6. Pairs | Majority cluster → chosen (highest cloud score); least-frequent cluster → rejected (lowest cloud score); rank by r_x; keep the top ⌈α·N⌉ (α = 0.30); final pair-validity check | Eqs. (5)–(6), Alg. 2 | `src/build_cspo_pairs.py` |
| 7. Training | Loss w(x)·(DPO + λ_NLL·NLL) with w(x) = (V(a⁺) − V(a⁻)) / K and a length-normalized NLL on the chosen response | Eqs. (7), (11) | `src/add_pair_weights.py`, `src/train_weighted_dpo.py` |
| 8. Evaluation | Greedy decoding, exact match of the final numeric answer | Setup | `src/train_weighted_dpo.py` |

Ranking tuple used to retain pairs (descending, lexicographic):

```
r_x = ( (V(a+) - V(a-)) / N_x ,  V(a+) / N_x ,  c_x ,  N_x )
```

where `V(a)` counts valid rollouts with answer `a`, `N_x` is the number of valid
rollouts of problem `x`, and `c_x = s(y+) - s(y-)` is the cloud margin.
Problems without a unique majority answer are skipped. No gold answer of an
unlabeled problem is used to build pairs; gold-based correctness fields in the
outputs are post-hoc diagnostics only.

### Main settings (`configs/gsm8k_llama3_8b.env`)

| | Value |
|---|---|
| Rollouts per problem K | 8 |
| Retention ratio α | 0.30 |
| DPO β | 0.5 |
| NLL weight λ_NLL | 1.0 |
| Learning rate | 5e-6, cosine schedule, 3% warmup |
| Effective batch size | 16 (micro batch 1 × gradient accumulation 16) |
| Epochs | up to 10, early stopping on dev accuracy with patience 5 |
| Policy | LoRA (r = 16, α = 32), continued from the SFT-600 adapter |
| Seeds | split 42, cloud banks 44, training 45 |

## Setup

Python 3.12 and PyTorch 2.8 were used (exact versions are listed under
*Released outputs of the reported run*). Install PyTorch for your CUDA version
first, then:

```bash
pip install -r requirements.txt
bash tests/run_tests.sh        # CPU-only checks, including pair construction on synthetic data
```

Download `meta-llama/Meta-Llama-3-8B` from the Hugging Face Hub (gated; accept
the license first) to a local directory and point `BASE_MODEL` to it. One 80 GB
GPU is enough for every step.

## Data

Edit `configs/gsm8k_llama3_8b.env` and replace every `/path/to/...`. Then set
up the split and generate the rollouts (the scripts expect them in
`$DATA_ROOT/existing_split`). The first command copies the exact split used in
the paper from `data/existing_split` (file hashes are listed in its
`split_manifest.json`):

```bash
set -a; source configs/gsm8k_llama3_8b.env; set +a
python src/rollout_pipeline.py prepare  --output-root $DATA_ROOT --reuse-split-from data
python src/rollout_pipeline.py generate --output-root $DATA_ROOT --which support \
    --model-name $BASE_MODEL --num-rollouts $NUM_ROLLOUTS
python src/rollout_pipeline.py generate --output-root $DATA_ROOT --which unlabeled \
    --model-name $BASE_MODEL --num-rollouts $NUM_ROLLOUTS
```

To draw a new split from `openai/gsm8k` instead, run `prepare` with
`--support-num $SUPPORT_NUM --dev-num $DEV_NUM --num-rollouts $NUM_ROLLOUTS --seed 42`
in place of `--reuse-split-from data`.

Rollout generation is not seeded, so regenerated rollouts, and therefore the
pairs built from them, differ from the ones used in the paper. The rollouts
used in the paper are released in `data/existing_split/`. To start from them,
point `EXISTING_SPLIT` in the config at that directory (or copy its files to
your `$EXISTING_SPLIT`) and skip the two `generate` commands; the SFT-600
adapter, hidden states and pairs are then computed from the released rollouts.
The pairs that were actually used for training are released in
`results/cspo_pairs/` (see below).

The SFT-600 adapter (step 3) and the hidden states (step 4) are created
automatically on the first run if they do not exist yet. Existing files are
reused without checking them against the rollouts, so delete
`$MEAN_SPLIT/*_hidden.pt` (and its shard directory) after regenerating rollouts.

## Running

```bash
export CONFIG_FILE=$PWD/configs/gsm8k_llama3_8b.env
GPU_ID=0 bash scripts/launch.sh          # runs scripts/run_cspo.sh in the background
bash scripts/status.sh                   # progress and log tail
```

A run goes through: input check → SFT-600 (reused if present) → hidden states
(reused if present) → pair construction → reference log-probabilities →
training with dev-based checkpoint selection → greedy test evaluation.

Outputs, under `$CSPO_OUT`:

```
pairs/raw/dpo_pairs.jsonl          retained preference pairs
pairs/raw/dpo_pair_summary.json    candidate counts, retention, post-hoc pair diagnostics
pairs/pairs_weighted.jsonl         pairs with vote-margin weights
model/best_val_model/              LoRA adapter selected on the dev set
model/train_summary.json           training history and final test accuracy
final_greedy/eval_summary.json     test accuracy
```

## Expected results

Test accuracy on GSM8K (1,319 problems, greedy decoding) reported in the paper
(Table 1, Llama-3-8B, single run):

| Method | Accuracy | # Pairs |
|---|---|---|
| CSPO | 52.24% | 1,329 |

In that run, dev accuracy peaked at epoch 3 (412/773 = 53.30%), training
stopped early after epoch 8, and the epoch-3 checkpoint scored 689/1,319 on the
test set. Results vary somewhat between runs because rollout sampling is
unseeded and GPU kernels are nondeterministic.

## Released outputs of the reported run

| File | Contents |
|---|---|
| `data/existing_split/*_prompts.jsonl`, `dev.jsonl`, `test.jsonl` | The split used in the paper: 600 labeled, 773 dev, 6,100 unlabeled and 1,319 test problems from `openai/gsm8k` (`main`), with `source_index` pointing to the original row |
| `data/existing_split/support_rollouts.jsonl`, `unlabeled_rollouts.jsonl` | The K = 8 rollouts per problem sampled from Meta-Llama-3-8B for the labeled (4,800) and unlabeled (48,800) problems, unchanged; every retained pair's chosen and rejected text is one of these rollouts |
| `data/existing_split/*_rollouts_summary.json` | Rollout counts and accuracy; two output-path fields removed |
| `results/cspo_pairs/dpo_pairs.jsonl` | The 1,329 retained preference pairs used for training, unchanged (SHA-256 `4c5aff83c384360be5f2a74ec69a5e36dc2379db105fe6df0a332d5d121569f3`) |
| `results/cspo_pairs/dpo_pair_summary.json` | Candidate counts (4,428 eligible problems), rollout and problem filter counts, post-hoc pair diagnostics; two output-path fields removed |
| `results/cspo_pairs/bank_stats.json` | Correct / incorrect point counts of the 20 reference banks |
| `results/training_history.json` | Per-epoch training loss, DPO and NLL terms, preference accuracy and dev accuracy |
| `results/test_predictions.jsonl` | Greedy prediction, extracted answer, gold answer and correctness for each of the 1,319 test problems |
| `results/test_summary.json` | Test accuracy of the selected checkpoint |
| `results/SHA256SUMS` | Checksums of all files above |

Gold-answer fields are kept in the released files for analysis only: in the
unlabeled rollouts, `solution`, `gold_answer` and `is_correct` come from GSM8K,
and in `dpo_pairs.jsonl`, `chosen_is_correct_analysis` and
`rejected_is_correct_analysis` compare each side with the gold answer. None of
them is used to select or weight pairs.

To train from the released pairs instead of rebuilding them, run
`scripts/ensure_sft.sh`, copy `results/cspo_pairs/dpo_pairs.jsonl` to
`$CSPO_OUT/pairs/raw/dpo_pairs.jsonl`, and run the stage 2–4 commands of
`scripts/run_cspo.sh` (weights, reference log-probabilities, training);
running the whole script would rebuild the pairs. Stage 2 reads the unlabeled
rollout file only to count the rollouts of each selected problem, which must be
exactly K = 8; each weight is (chosen_count − rejected_count) / 8, using the
vote counts stored in the pair.

The reported run used Python 3.12.3, torch 2.8.0 (CUDA 12.8),
transformers 4.57.1, peft 0.19.1, accelerate 1.11.0, datasets 3.6.0,
tokenizers 0.22.1 and numpy 2.3.2, with training and evaluation on one NVIDIA
A800 80 GB GPU.

## Implementation notes

These details are part of the setup that produced the reported numbers.

- **Prompt.** Zero-shot completion prompt, no chat template:
  `Answer the following question step-by-step. When you are ready, place the final answer in a new line as #### number.\nQ: {problem}\nA: Let's think step by step.`
- **Rollout validity.** Before answer clustering, a rollout is dropped if it has
  fewer than 20 or more than 6,000 characters, or contains any marker in
  `pair_quality_filter.BAD_MARKERS` (substring match on the lowercased text,
  aimed at web-scrape continuations). The same checks are applied again to both
  sides of every retained pair.
- **Answer extraction.** The number after the first `####`; otherwise the last
  `\boxed{}`; otherwise an "answer is" pattern; otherwise the last number in the
  response. Text after a new `Q:`/`Problem:` is ignored.
- **Response text.** Generated responses are cut after the first `#### <number>`,
  stored with surrounding whitespace stripped, and appended directly after the
  prompt (followed by the EOS token) when computing SFT, DPO and NLL
  log-probabilities and the mean-pooled hidden states.

## Repository layout

```
configs/gsm8k_llama3_8b.env    all settings
data/existing_split/           the split and rollouts used in the paper
results/                       pairs, training history and test predictions of the reported run
scripts/                       launch.sh, run_cspo.sh and helpers
src/
  rollout_pipeline.py          split, rollout generation, mean-pooled hidden states
  train_sft.py                 SFT-600 (LoRA)
  cloud_scoring.py             early-H0 components and component-level cloud score
  build_cspo_pairs.py          CSPO pair construction
  pair_quality_filter.py       rollout- and pair-level validity checks
  add_pair_weights.py          vote-margin weights
  train_weighted_dpo.py        reference log-probs, weighted DPO + NLL training, evaluation
  gsm8k.py                     prompt, answer extraction and normalization
  cspo_utils.py                I/O and model loading
  patch_adapter_base.py        points a copied LoRA adapter at a local base model
tests/                         CPU-only tests
```

## License

The code is released under the MIT License (see `LICENSE`). Meta-Llama-3-8B is
subject to the Meta Llama 3 Community License. The problems and solutions in
`data/` and `results/` come from GSM8K, which is released under the MIT License.
The responses in `results/` were generated by Meta-Llama-3-8B and models
fine-tuned from it.
