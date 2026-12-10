#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build CSPO preference pairs (paper Eqs. 5-7, Algorithm 2).

Selection uses NO gold labels of the unlabeled prompts.

For each unlabeled prompt:
  1. Keep only valid rollouts: 20-6000 characters, free of the web-scrape
     markers in pair_quality_filter.BAD_MARKERS, and with a parseable final
     answer (the number after "####", else \\boxed{}, else an "answer is"
     pattern, else the last number in the response).
  2. Group them into answer clusters. Skip the prompt if there are fewer than
     two clusters or the majority cluster is not unique.
  3. Chosen: the highest-cloud-score rollout of the majority cluster (Eq. 5).
  4. Rejected: the lowest-cloud-score rollout of the least-frequent cluster;
     ties between least-frequent clusters go to the cluster containing the
     lowest cloud score.

Candidates are ranked lexicographically in descending order of
  r_x = (vote-share gap, majority share, cloud margin c_x, #valid rollouts),
the top ceil(alpha * #candidates) are kept, and final pair-validity checks are
applied to the kept pairs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from cspo_utils import (  # noqa: E402
    set_seed,
    read_jsonl,
    write_jsonl,
    save_json,
    load_hidden,
)
from cloud_scoring import l2_normalize, score_one_bank  # noqa: E402
from gsm8k import GSM8K  # noqa: E402
from pair_quality_filter import filter_pair_rows, response_quality_reason  # noqa: E402


def _rate(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def _extract_rollout_answer(task: GSM8K, row: dict[str, Any]) -> tuple[str, str]:
    """Return (raw_pred, canonical_answer) without using the gold answer.

    We allow task.extract_prediction(response), but we intentionally do not
    canonicalize the full response as a fallback because that can convert prompt
    leakage or repeated text into fake answers.
    """
    response = str(row.get("response", "") or "")
    pred = row.get("pred_answer", None)
    if pred is None or not str(pred).strip():
        pred = task.extract_prediction(response)
    pred = str(pred or "").strip()
    ans = task.canonical_answer(pred) if pred else ""
    return pred, ans


def compute_cloud_scores(args, support_rows, unlabeled_rows, support_hidden, unlabeled_hidden):
    """Compute Cloud score for every unlabeled rollout using labeled support clouds."""
    if args.l2_normalize_points:
        support_hidden = l2_normalize(support_hidden)
        unlabeled_hidden = l2_normalize(unlabeled_hidden)

    by_prompt: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(support_rows):
        by_prompt[str(row["prompt_id"])].append(i)

    support_pids = sorted(by_prompt.keys())
    if args.prompt_pool > len(support_pids):
        print(f"[warn] prompt_pool={args.prompt_pool} > available={len(support_pids)}; using all available", flush=True)
        args.prompt_pool = len(support_pids)

    rng = np.random.RandomState(args.seed)
    pool = list(rng.choice(support_pids, size=args.prompt_pool, replace=False))

    c_sum = np.zeros(unlabeled_hidden.shape[0], dtype=np.float64)
    w_sum = np.zeros(unlabeled_hidden.shape[0], dtype=np.float64)
    effective = 0
    bank_stats = []

    for b in range(args.banks):
        supp_prompts = list(rng.choice(pool, size=min(args.support_prompts, len(pool)), replace=False))
        idxs = [i for pid in supp_prompts for i in by_prompt[pid]]
        c_idx = np.asarray([i for i in idxs if support_rows[i].get("is_correct") is True], dtype=np.int64)
        w_idx = np.asarray([i for i in idxs if support_rows[i].get("is_correct") is False], dtype=np.int64)

        if len(c_idx) < 2 or len(w_idx) < 2:
            print(f"[skip bank {b}] c={len(c_idx)} w={len(w_idx)}", flush=True)
            continue

        if args.balanced:
            m = min(len(c_idx), len(w_idx))
            c_idx = rng.choice(c_idx, size=m, replace=False)
            w_idx = rng.choice(w_idx, size=m, replace=False)

        C, W = score_one_bank(
            unlabeled_hidden,
            support_hidden[torch.tensor(c_idx)],
            support_hidden[torch.tensor(w_idx)],
            args,
        )
        c_sum += C
        w_sum += W
        effective += 1
        stat = {
            "bank": b,
            "correct_points": int(len(c_idx)),
            "wrong_points": int(len(w_idx)),
            "support_prompts": int(len(supp_prompts)),
        }
        bank_stats.append(stat)
        print(f"[bank {b+1}/{args.banks}] {stat}", flush=True)

    if effective == 0:
        raise RuntimeError("No effective Cloud banks.")

    scores = c_sum / effective - args.lambda_score * (w_sum / effective)
    return scores, bank_stats, effective


def build_pairs(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    task = GSM8K()

    support_rows = read_jsonl(args.support_rollouts_jsonl)
    unlabeled_rows = read_jsonl(args.unlabeled_rollouts_jsonl)
    support_hidden = load_hidden(args.support_hidden_pt)
    unlabeled_hidden = load_hidden(args.unlabeled_hidden_pt)

    if support_hidden.shape[0] != len(support_rows):
        raise ValueError(f"support hidden rows {support_hidden.shape[0]} != support rows {len(support_rows)}")
    if unlabeled_hidden.shape[0] != len(unlabeled_rows):
        raise ValueError(f"unlabeled hidden rows {unlabeled_hidden.shape[0]} != unlabeled rows {len(unlabeled_rows)}")

    cloud_score, bank_stats, effective = compute_cloud_scores(
        args, support_rows, unlabeled_rows, support_hidden, unlabeled_hidden
    )

    by_prompt: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(unlabeled_rows):
        by_prompt[str(row.get("prompt_id", row.get("id", "")))].append(i)

    candidates: list[dict[str, Any]] = []
    skipped = Counter()
    rollout_skipped = Counter()
    valid_rollout_histogram = Counter()
    answer_cluster_histogram = Counter()

    for prompt_id, idxs in by_prompt.items():
        answer_to_idxs: dict[str, list[int]] = defaultdict(list)
        pred_by_idx: dict[int, str] = {}

        for i in idxs:
            row = unlabeled_rows[i]
            response = str(row.get("response", "") or "")
            reason = response_quality_reason(
                response,
                min_chars=args.pair_filter_min_chars,
                max_chars=args.pair_filter_max_chars,
            )
            if reason != "ok":
                rollout_skipped[f"rollout_{reason}"] += 1
                continue
            pred, ans = _extract_rollout_answer(task, row)
            if not pred:
                rollout_skipped["rollout_empty_pred_answer"] += 1
                continue
            if not ans:
                rollout_skipped["rollout_invalid_pred_answer"] += 1
                continue
            answer_to_idxs[ans].append(i)
            pred_by_idx[i] = pred

        num_valid = sum(len(v) for v in answer_to_idxs.values())
        valid_rollout_histogram[num_valid] += 1
        answer_cluster_histogram[len(answer_to_idxs)] += 1

        if num_valid < args.min_valid_rollouts:
            skipped["too_few_valid_rollouts"] += 1
            continue
        if len(answer_to_idxs) < 2:
            skipped["only_one_answer_cluster"] += 1
            continue

        counts = Counter({ans: len(items) for ans, items in answer_to_idxs.items()})
        max_count = max(counts.values())
        majority_answers = sorted(ans for ans, cnt in counts.items() if cnt == max_count)
        if len(majority_answers) != 1:
            skipped["tied_majority"] += 1
            continue
        majority_answer = majority_answers[0]
        majority_count = counts[majority_answer]
        majority_ratio = majority_count / max(1, num_valid)

        minority_answers = [ans for ans in counts if ans != majority_answer]
        if not minority_answers:
            skipped["no_minority_answer"] += 1
            continue

        # Self-consistency picks the majority answer (as in ScPO); the cloud
        # score picks the best response within that majority-answer cluster.
        maj_idxs = answer_to_idxs[majority_answer]
        chosen_i = max(maj_idxs, key=lambda j: (float(cloud_score[j]), len(str(unlabeled_rows[j].get("response", "")))))

        # For the rejected side, prefer the least frequent answer cluster. If
        # there is a tie, choose the cluster containing the lowest Cloud score.
        def _minority_key(ans: str):
            min_score = min(float(cloud_score[j]) for j in answer_to_idxs[ans])
            return (counts[ans], min_score, ans)

        rejected_answer = sorted(minority_answers, key=_minority_key)[0]
        rej_idxs = answer_to_idxs[rejected_answer]
        rejected_i = min(rej_idxs, key=lambda j: (float(cloud_score[j]), -len(str(unlabeled_rows[j].get("response", "")))))

        if chosen_i == rejected_i:
            skipped["same_rollout"] += 1
            continue

        chosen_row = unlabeled_rows[chosen_i]
        rejected_row = unlabeled_rows[rejected_i]
        rejected_count = counts[rejected_answer]
        rejected_ratio = rejected_count / max(1, num_valid)
        consistency_gap = majority_ratio - rejected_ratio
        score_gap = float(cloud_score[chosen_i] - cloud_score[rejected_i])

        candidate = {
            "id": f"hybrid_{prompt_id}",
            "prompt_id": prompt_id,
            "dataset": task.name,
            "problem": str(chosen_row.get("problem", rejected_row.get("problem", ""))),
            "prompt": str(chosen_row.get("problem", rejected_row.get("problem", ""))),
            "chosen": str(chosen_row.get("response", "")),
            "rejected": str(rejected_row.get("response", "")),
            "chosen_answer": majority_answer,
            "rejected_answer": rejected_answer,
            "chosen_pred_answer": pred_by_idx.get(chosen_i, ""),
            "rejected_pred_answer": pred_by_idx.get(rejected_i, ""),
            "chosen_count": int(majority_count),
            "rejected_count": int(rejected_count),
            "num_valid_rollouts": int(num_valid),
            "num_answer_clusters": int(len(answer_to_idxs)),
            "majority_ratio": float(majority_ratio),
            "rejected_ratio": float(rejected_ratio),
            "consistency_gap": float(consistency_gap),
            "chosen_rollout_id": chosen_row.get("rollout_id"),
            "rejected_rollout_id": rejected_row.get("rollout_id"),
            "chosen_cloud_score": float(cloud_score[chosen_i]),
            "rejected_cloud_score": float(cloud_score[rejected_i]),
            "score_gap": score_gap,
            "source": "scpo_majority_cloud_best",
            # Post-hoc diagnostics only; never used for selection.
            "chosen_is_correct_analysis": chosen_row.get("is_correct"),
            "rejected_is_correct_analysis": rejected_row.get("is_correct"),
        }
        candidates.append(candidate)

    # Ranking tuple r_x (Eq. 6), descending and lexicographic:
    #   (V(a+) - V(a-)) / N_x,  V(a+) / N_x,  c_x,  N_x
    # where N_x is the number of valid rollouts of prompt x.
    candidates.sort(
        key=lambda row: (
            float(row["consistency_gap"]),
            float(row["majority_ratio"]),
            float(row["score_gap"]),
            int(row["num_valid_rollouts"]),
        ),
        reverse=True,
    )

    if not 0 < args.keep_pair_frac <= 1:
        raise ValueError("--keep-pair-frac must be in (0, 1]")
    keep_n = min(len(candidates), max(1, int(np.ceil(len(candidates) * args.keep_pair_frac))))
    selection_rule = f"top keep_pair_frac={args.keep_pair_frac}"

    selected_raw = candidates[:keep_n]
    selected, pair_filter_summary = filter_pair_rows(
        selected_raw,
        min_chars=args.pair_filter_min_chars,
        max_chars=args.pair_filter_max_chars,
    )
    if args.pair_filter_fail_if_empty and not selected:
        raise RuntimeError(f"All CSPO pairs were filtered out. Summary: {pair_filter_summary}")

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    write_jsonl(outdir / "dpo_pairs.raw_before_filter.jsonl", selected_raw)
    write_jsonl(outdir / "dpo_pairs.jsonl", selected)
    save_json(outdir / "bank_stats.json", bank_stats)
    save_json(outdir / "pair_filter_summary.json", pair_filter_summary)

    chosen_correct = [
        bool(row["chosen_is_correct_analysis"])
        for row in selected
        if row.get("chosen_is_correct_analysis") is not None
    ]
    rejected_wrong = [
        not bool(row["rejected_is_correct_analysis"])
        for row in selected
        if row.get("rejected_is_correct_analysis") is not None
    ]
    pure_pairs = [
        bool(row["chosen_is_correct_analysis"]) and not bool(row["rejected_is_correct_analysis"])
        for row in selected
        if row.get("chosen_is_correct_analysis") is not None and row.get("rejected_is_correct_analysis") is not None
    ]
    bad_reverse = [
        (not bool(row["chosen_is_correct_analysis"])) and bool(row["rejected_is_correct_analysis"])
        for row in selected
        if row.get("chosen_is_correct_analysis") is not None and row.get("rejected_is_correct_analysis") is not None
    ]

    summary = {
        "dataset": task.name,
        "method": "cspo",
        "selection_uses_gold_labels": False,
        "support_rollouts": len(support_rows),
        "unlabeled_rollouts": len(unlabeled_rows),
        "unlabeled_prompts": len(by_prompt),
        "eligible_pair_candidates": len(candidates),
        "selected_pairs_before_filter": len(selected_raw),
        "selected_pairs": len(selected),
        "selection_rule": selection_rule,
        "keep_pair_frac": args.keep_pair_frac,
        "min_valid_rollouts": args.min_valid_rollouts,
        "require_unique_majority": True,
        "effective_banks": effective,
        "pair_filter": pair_filter_summary,
        "rollout_prefilter": {
            "enabled": True,
            "require_explicit_pred_answer": True,
            "skipped_rollouts": dict(sorted(rollout_skipped.items())),
            "prompt_skipped": dict(sorted(skipped.items())),
            "valid_rollout_histogram": dict(sorted((str(k), v) for k, v in valid_rollout_histogram.items())),
            "answer_cluster_histogram": dict(sorted((str(k), v) for k, v in answer_cluster_histogram.items())),
        },
        "posthoc_chosen_correct_rate": _rate(chosen_correct),
        "posthoc_rejected_wrong_rate": _rate(rejected_wrong),
        "posthoc_pure_pair_rate": _rate(pure_pairs),
        "posthoc_bad_reverse_rate": _rate(bad_reverse),
        "output_pairs": str(outdir / "dpo_pairs.jsonl"),
        "output_dir": str(outdir),
    }
    save_json(outdir / "dpo_pair_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--support-rollouts-jsonl", required=True)
    ap.add_argument("--support-hidden-pt", required=True)
    ap.add_argument("--unlabeled-rollouts-jsonl", required=True)
    ap.add_argument("--unlabeled-hidden-pt", required=True)
    ap.add_argument("--output-dir", required=True)

    # Cloud scoring settings (Eqs. 2-3).
    ap.add_argument("--prompt-pool", type=int, default=600)
    ap.add_argument("--support-prompts", type=int, default=200)
    ap.add_argument("--banks", type=int, default=20)
    ap.add_argument("--balanced", action="store_true")
    ap.add_argument("--lambda-score", type=float, default=1.0)
    ap.add_argument("--merge-frac", type=float, default=0.2)
    ap.add_argument("--top-m", type=int, default=5)
    ap.add_argument("--bandwidth", type=float, default=2.0)
    ap.add_argument("--power", type=float, default=2.0)
    ap.add_argument("--min-core-size", type=int, default=2)
    ap.add_argument("--score-batch-size", type=int, default=2048)
    ap.add_argument("--l2-normalize-points", action="store_true")

    # Pair selection settings. A unique majority answer is always required.
    ap.add_argument("--keep-pair-frac", type=float, default=0.30)
    ap.add_argument("--min-valid-rollouts", type=int, default=2)

    # Pair quality filter settings.
    ap.add_argument("--pair-filter-min-chars", type=int, default=int(os.environ.get("PAIR_FILTER_MIN_CHARS", "20")))
    ap.add_argument("--pair-filter-max-chars", type=int, default=int(os.environ.get("PAIR_FILTER_MAX_CHARS", "6000")))
    ap.add_argument("--pair-filter-fail-if-empty", action="store_true")
    ap.add_argument("--seed", type=int, default=44)
    return ap.parse_args()


def main() -> None:
    build_pairs(parse_args())


if __name__ == "__main__":
    main()
