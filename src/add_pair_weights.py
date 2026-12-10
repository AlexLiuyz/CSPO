#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Append the vote-margin weight (paper Eq. 7) and loss metadata to a pair file.

This script does not select, reorder, remove, or rewrite any existing pair field.
It only appends:
  num_total_rollouts, vote_margin, pair_weight, nll_alpha,
  selection_uses_gold_label, and loss_metadata.

Weighting:
  pair_weight = (chosen_count - rejected_count) / num_total_rollouts
where num_total_rollouts is the nominal rollout count K, not the valid count.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def digest_projected(rows: list[dict[str, Any]], fields: list[str]) -> str:
    payload = [{k: row.get(k) for k in fields} for row in rows]
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def get_pid(row: dict[str, Any]) -> str:
    return str(row.get("prompt_id", row.get("id", ""))).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-pairs-jsonl", required=True)
    ap.add_argument("--rollouts-jsonl", required=True)
    ap.add_argument("--output-jsonl", required=True)
    ap.add_argument("--summary-json", required=True)
    ap.add_argument("--nll-alpha", type=float, default=1.0)
    ap.add_argument("--expected-rollouts", type=int, default=8)
    args = ap.parse_args()

    pairs = read_jsonl(args.input_pairs_jsonl)
    rollouts = read_jsonl(args.rollouts_jsonl)
    total_by_pid: Counter[str] = Counter(get_pid(row) for row in rollouts)

    original_fields = sorted({key for row in pairs for key in row.keys()})
    digest_before = digest_projected(pairs, original_fields)

    output: list[dict[str, Any]] = []
    weights: list[float] = []
    rollout_hist: Counter[int] = Counter()

    for idx, before in enumerate(pairs):
        row = dict(before)
        pid = str(row.get("prompt_id", "")).strip()
        if not pid:
            raise ValueError(f"Pair {idx} has no prompt_id")
        total = int(total_by_pid.get(pid, 0))
        if total <= 0:
            raise ValueError(f"No source rollouts found for selected prompt_id={pid}")
        if args.expected_rollouts > 0 and total != args.expected_rollouts:
            raise ValueError(
                f"Selected prompt {pid} has {total} rollouts; expected exactly {args.expected_rollouts}"
            )
        chosen_count = int(row["chosen_count"])
        rejected_count = int(row["rejected_count"])
        margin = chosen_count - rejected_count
        if margin <= 0:
            raise ValueError(f"Non-positive vote margin at prompt_id={pid}: {margin}")
        weight = margin / total
        if not (0.0 < weight <= 1.0):
            raise ValueError(f"Invalid pair weight at prompt_id={pid}: {weight}")

        # Append metadata only. Existing pair fields remain untouched.
        row["num_total_rollouts"] = total
        row["vote_margin"] = margin
        row["pair_weight"] = float(weight)
        row["nll_alpha"] = float(args.nll_alpha)
        row["selection_uses_gold_label"] = False
        row["loss_metadata"] = {
            "loss": "weighted_dpo_plus_length_normalized_chosen_nll",
            "pair_weight_formula": "(chosen_count - rejected_count) / num_total_rollouts",
            "pair_method": "cspo",
        }
        output.append(row)
        weights.append(weight)
        rollout_hist[total] += 1

    if len(output) != len(pairs):
        raise RuntimeError("Pair count changed")
    if [r.get("id") for r in output] != [r.get("id") for r in pairs]:
        raise RuntimeError("Pair ordering changed")

    digest_after_original_fields = digest_projected(output, original_fields)
    if digest_after_original_fields != digest_before:
        raise RuntimeError("An original pair field changed")

    write_jsonl(args.output_jsonl, output)
    summary = {
        "method": "cspo",
        "input_pairs": str(Path(args.input_pairs_jsonl)),
        "output_pairs": str(Path(args.output_jsonl)),
        "pair_count": len(output),
        "pair_count_unchanged": len(output) == len(pairs),
        "pair_order_unchanged": True,
        "pair_fields_unchanged": True,
        "pair_digest_before": digest_before,
        "pair_digest_after": digest_after_original_fields,
        "nll_alpha": args.nll_alpha,
        "weight_formula": "(chosen_count - rejected_count) / num_total_rollouts",
        "weight_min": min(weights) if weights else None,
        "weight_max": max(weights) if weights else None,
        "weight_mean": sum(weights) / len(weights) if weights else None,
        "source_rollout_count_histogram": {str(k): v for k, v in sorted(rollout_hist.items())},
        "expected_rollouts": args.expected_rollouts,
    }
    save_json(args.summary_json, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
