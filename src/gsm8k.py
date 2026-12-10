#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GSM8K prompt, SFT target, answer extraction and normalization.

All scripts consume a common row schema:
  id, prompt_id, dataset, split, problem, solution, gold_answer, source_index
"""
from __future__ import annotations

import math
import re
from typing import Any

HF_SOURCE = "openai/gsm8k"
HF_CONFIG = "main"

_NUMBER_RE = re.compile(r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)")


def _strip_outer_dollars(text: str) -> str:
    s = text.strip()
    while len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        s = s[1:-1].strip()
    return s


def extract_last_boxed(text: Any) -> str:
    r"""Extract the last balanced \boxed{...} or \fbox{...} expression."""
    s = str(text or "")
    starts: list[tuple[int, int]] = []
    for marker in (r"\boxed{", r"\fbox{"):
        pos = 0
        while True:
            idx = s.find(marker, pos)
            if idx < 0:
                break
            starts.append((idx, idx + len(marker)))
            pos = idx + 1
    if not starts:
        return ""

    for _, content_start in sorted(starts, reverse=True):
        depth = 1
        i = content_start
        while i < len(s):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
                if depth == 0:
                    return s[content_start:i].strip()
            i += 1
    return ""


def clean_numeric(text: Any) -> str:
    s = str(text or "").strip()
    s = _strip_outer_dollars(s)
    s = s.replace(",", "").replace("$", "")
    s = re.sub(r"\s+", " ", s).strip()
    s = s.rstrip(" .")
    return s


def normalize_numeric(text: Any) -> str:
    s = clean_numeric(text)
    if not s:
        return ""
    try:
        value = float(s)
        if math.isfinite(value):
            if abs(value - round(value)) < 1e-9:
                return str(int(round(value)))
            return format(value, ".12g")
    except Exception:
        pass
    return s.lower()


class GSM8K:
    name = "gsm8k"

    def extract_gold(self, solution: Any) -> str:
        text = str(solution or "")
        if "####" in text:
            return normalize_numeric(text.rsplit("####", 1)[-1])
        boxed = extract_last_boxed(text)
        if boxed:
            return normalize_numeric(boxed)
        numbers = _NUMBER_RE.findall(text)
        return normalize_numeric(numbers[-1]) if numbers else normalize_numeric(text)

    def extract_prediction(self, response: Any) -> str:
        text = str(response or "")
        # If a completion model keeps writing a new problem after the first answer,
        # ignore everything after that continuation marker.
        text = re.split(r"\n\s*(?:Q|Problem)\s*:", text, maxsplit=1)[0]
        # The answer is after ####. Prefer the first #### in the truncated
        # current response.
        if "####" in text:
            tail = text.split("####", 1)[-1]
            nums = _NUMBER_RE.findall(tail)
            if nums:
                return normalize_numeric(nums[0])
        boxed = extract_last_boxed(text)
        if boxed:
            return normalize_numeric(boxed)
        patterns = [
            r"(?:final\s+answer|answer\s+is|answer)\s*[:=]?\s*([-+]?\$?[\d,]+(?:\.\d+)?)",
            r"([-+]?\$?[\d,]+(?:\.\d+)?)",
        ]
        for pattern in patterns:
            matches = re.findall(pattern, text, flags=re.IGNORECASE)
            if matches:
                return normalize_numeric(matches[-1])
        return ""

    def canonical_answer(self, answer: Any) -> str:
        text = str(answer or "").strip()
        if not text:
            return ""
        # Raw GSM8K gold sometimes appears as "#### 18" or as a full solution.
        # Normalize that path here so all callers, including eval and pair filters,
        # compare the final numeric answer rather than the raw string.
        if "####" in text:
            return self.extract_gold(text)
        boxed = extract_last_boxed(text)
        if boxed:
            return normalize_numeric(boxed)
        numbers = _NUMBER_RE.findall(text)
        if numbers:
            return normalize_numeric(numbers[-1])
        return normalize_numeric(text)

    def is_correct(self, prediction: Any, gold: Any) -> bool:
        p = self.canonical_answer(prediction)
        g = self.canonical_answer(gold)
        return bool(p and g and p == g)

    def build_prompt(self, problem: str) -> str:
        # Zero-shot chain-of-thought completion prompt; the final answer follows ####.
        return (
            "Answer the following question step-by-step. "
            "When you are ready, place the final answer in a new line as #### number.\n"
            f"Q: {problem}\n"
            "A: Let's think step by step."
        )

    def format_sft_target(self, solution: Any, gold: Any) -> str:
        # GSM8K reference solutions already end with "#### <answer>".
        raw = str(solution or "").strip()
        if "####" in raw:
            return raw
        final = normalize_numeric(gold or self.extract_gold(raw))
        return f"{raw}\n#### {final}" if raw else f"#### {final}"

    def standardize_row(self, row: dict[str, Any], split: str, source_index: int) -> dict[str, Any]:
        problem = str(row.get("question", row.get("problem", ""))).strip()
        solution = str(row.get("answer", row.get("solution", ""))).strip()
        gold = self.extract_gold(solution)
        pid = f"gsm8k_{split}_{source_index}"
        return {
            "id": pid,
            "prompt_id": pid,
            "dataset": self.name,
            "split": split,
            "problem": problem,
            "solution": solution,
            "gold_answer": gold,
            "source_index": source_index,
        }


class PromptFormatter:
    """Prompt and prompt+response strings fed to the tokenizer.

    The response is appended directly after the prompt, followed by the EOS
    token, for SFT, reference log-probabilities, DPO training and the
    mean-pooled hidden states.
    """

    def __init__(self, tokenizer, task: GSM8K):
        self.tokenizer = tokenizer
        self.task = task

    def prompt_text(self, problem: str) -> str:
        return self.task.build_prompt(problem)

    def full_text(self, problem: str, response: str) -> str:
        eos = self.tokenizer.eos_token or ""
        return self.task.build_prompt(problem) + str(response) + eos
