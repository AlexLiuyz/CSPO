#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validity checks used by CSPO pair construction (build_cspo_pairs.py).

response_quality_reason() is the rollout-level validity check applied before
answer clustering; filter_pair_rows() is the final pair-validity check applied
to the retained pairs. The goal is to avoid trivial/degenerate pairs such as:
  chosen = non-empty response, rejected = ""
which would otherwise teach DPO only "write anything > empty".
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from gsm8k import GSM8K

BAD_MARKERS = [
    "related posts",
    "comments on",
    "new comments",
    "comments",
    "discussion",
    "video solution",
    "recommended posts",
    "problem set",
    "homework",
    "try this",
    "you might also like",
    "create a free account",
    "sign up to our newsletter",
    "you are not logged in",
    "click here",
    "learn how your comment data is processed",
    "this site uses akismet",
    "worksheet",
    "google slides",
    "shopping cart",
    "saved items",
    "ixl",
    "chalkdust",
    "blog",
    "facebook",
    "newsletter",
    "http",
    "www.",
    "solve the following grade-school math word problem",
]


def response_quality_reason(text: Any, *, min_chars: int = 20, max_chars: int = 6000) -> str:
    s = str(text or "").strip()
    if not s:
        return "empty_text"
    if len(s) < min_chars:
        return "too_short"
    if max_chars > 0 and len(s) > max_chars:
        return "too_long"
    low = s.lower()
    for marker in BAD_MARKERS:
        if marker in low:
            return "web_noise"
    return "ok"


def extract_pair_answer(row: dict[str, Any], side: str, task: GSM8K) -> str:
    """Return canonical answer for a chosen/rejected side.

    Prefer explicit side-specific answer fields if present, but fall back to
    extracting from the full response text.
    """
    for key in (f"{side}_answer", f"{side}_pred_answer", f"{side}_final_answer"):
        value = row.get(key)
        if value is not None and str(value).strip():
            ans = task.canonical_answer(value)
            if ans:
                return ans

    text = row.get(side, "")
    pred = task.extract_prediction(text)
    ans = task.canonical_answer(pred)
    if ans:
        return ans
    return task.canonical_answer(text)


def filter_pair_rows(
    rows: list[dict[str, Any]],
    *,
    min_chars: int = 20,
    max_chars: int = 6000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    task = GSM8K()
    kept: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()

    for row in rows:
        chosen_reason = response_quality_reason(
            row.get("chosen", ""),
            min_chars=min_chars,
            max_chars=max_chars,
        )
        if chosen_reason != "ok":
            skipped[f"chosen_{chosen_reason}"] += 1
            continue

        rejected_reason = response_quality_reason(
            row.get("rejected", ""),
            min_chars=min_chars,
            max_chars=max_chars,
        )
        if rejected_reason != "ok":
            skipped[f"rejected_{rejected_reason}"] += 1
            continue

        chosen_text = str(row.get("chosen", "")).strip()
        rejected_text = str(row.get("rejected", "")).strip()
        if chosen_text == rejected_text:
            skipped["same_text"] += 1
            continue

        chosen_ans = extract_pair_answer(row, "chosen", task)
        rejected_ans = extract_pair_answer(row, "rejected", task)
        if not chosen_ans:
            skipped["empty_chosen_answer"] += 1
            continue
        if not rejected_ans:
            skipped["empty_rejected_answer"] += 1
            continue
        if chosen_ans == rejected_ans:
            skipped["same_answer"] += 1
            continue

        new_row = dict(row)
        new_row["chosen_answer_filtered"] = chosen_ans
        new_row["rejected_answer_filtered"] = rejected_ans
        kept.append(new_row)

    summary = {
        "dataset": task.name,
        "num_input": len(rows),
        "num_kept": len(kept),
        "keep_rate": len(kept) / max(1, len(rows)),
        "min_chars": min_chars,
        "max_chars": max_chars,
        "skipped": dict(sorted(skipped.items())),
    }
    return kept, summary
