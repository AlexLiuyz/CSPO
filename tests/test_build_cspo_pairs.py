#!/usr/bin/env python3
"""End-to-end check of build_cspo_pairs.py on small synthetic data (CPU only).

Checks, against an independent recomputation from the rollouts:
  - which prompts are eligible (>= 2 answer clusters, unique majority);
  - vote statistics of every retained pair (majority / least-frequent cluster);
  - descending lexicographic order of
    r_x = (vote-share gap, majority share, cloud margin, #valid rollouts);
  - top-alpha retention: ceil(alpha * #eligible) pairs, and no pair outside the
    retained set has strictly better vote statistics than a retained one.
"""
import json
import math
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "src" / "build_cspo_pairs.py"
ALPHA = 0.30
DIM = 16
TEXT = "Let us solve this step by step carefully. Rollout {k}.\n#### {ans}"

# Answer patterns over 8 rollouts; None marks an invalid (empty) rollout.
PATTERNS = [
    [10] * 8,                                  # one cluster -> skipped
    [10] * 4 + [11] * 4,                       # tied majority -> skipped
    [10] * 3 + [11] * 3 + [12] * 2,            # tied majority -> skipped
    [10] * 7 + [11],
    [10] * 6 + [11] + [12],
    [10] * 5 + [11] * 3,
    [10] * 5 + [11] * 2 + [12],
    [10] * 5 + [11, 12, 13],
    [10] * 4 + [11] * 2 + [12] * 2,
    [10] * 4 + [11, 12, 13, 14],
    [10] * 5 + [11] + [None] * 2,              # 6 valid rollouts
    [10] * 3 + [11] + [None] * 4,              # 4 valid rollouts
    [10] * 2 + [11] + [None] * 5,              # 3 valid rollouts
]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main():
    rng = random.Random(0)
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        support, support_h = [], []
        for p in range(40):
            for k in range(8):
                ok = k < 4
                support.append({"prompt_id": f"s{p:03d}", "rollout_id": k, "is_correct": ok,
                                "response": TEXT.format(k=k, ans=1), "pred_answer": "1"})
                support_h.append(torch.randn(DIM) + (1.0 if ok else -1.0))

        unlabeled, unlabeled_h = [], []
        for p in range(78):
            pattern = list(PATTERNS[p % len(PATTERNS)])
            rng.shuffle(pattern)
            for k, ans in enumerate(pattern):
                unlabeled.append({
                    "prompt_id": f"u{p:03d}", "rollout_id": k, "problem": f"problem {p}",
                    "response": "" if ans is None else TEXT.format(k=k, ans=ans),
                    "pred_answer": "" if ans is None else str(ans),
                })
                unlabeled_h.append(torch.randn(DIM))

        write_jsonl(td / "support.jsonl", support)
        write_jsonl(td / "unlabeled.jsonl", unlabeled)
        torch.save(torch.stack(support_h), td / "support.pt")
        torch.save(torch.stack(unlabeled_h), td / "unlabeled.pt")

        out = td / "out"
        subprocess.check_call([
            sys.executable, str(SCRIPT),
            "--support-rollouts-jsonl", str(td / "support.jsonl"),
            "--support-hidden-pt", str(td / "support.pt"),
            "--unlabeled-rollouts-jsonl", str(td / "unlabeled.jsonl"),
            "--unlabeled-hidden-pt", str(td / "unlabeled.pt"),
            "--output-dir", str(out), "--prompt-pool", "40", "--support-prompts", "10",
            "--banks", "3", "--balanced", "--l2-normalize-points",
            "--keep-pair-frac", str(ALPHA), "--seed", "44",
        ], stdout=subprocess.DEVNULL)

        raw = [json.loads(x) for x in (out / "dpo_pairs.raw_before_filter.jsonl").read_text().splitlines()]
        kept = [json.loads(x) for x in (out / "dpo_pairs.jsonl").read_text().splitlines()]
        summary = json.loads((out / "dpo_pair_summary.json").read_text())

    # Independent recomputation of vote statistics from the rollouts.
    counts = {}
    for row in unlabeled:
        if row["pred_answer"]:
            counts.setdefault(row["prompt_id"], Counter())[row["pred_answer"]] += 1
    votes = {}
    for pid, c in counts.items():
        n = sum(c.values())
        top = max(c.values())
        if len(c) < 2 or n < 2 or sum(v == top for v in c.values()) != 1:
            continue
        rej = min(v for a, v in c.items() if v != top)
        votes[pid] = ((top - rej) / n, top / n, n, top, rej)

    eligible = summary["eligible_pair_candidates"]
    assert eligible == len(votes), (eligible, len(votes))
    assert len(raw) == math.ceil(ALPHA * eligible), (len(raw), eligible)
    assert len(kept) == len(raw), "synthetic pairs should all pass the pair-validity check"

    keys = []
    for row in raw:
        cg, mr, n, top, rej = votes[row["prompt_id"]]
        assert row["chosen_count"] == top and row["rejected_count"] == rej, row["prompt_id"]
        assert row["num_valid_rollouts"] == n
        assert math.isclose(row["consistency_gap"], cg) and math.isclose(row["majority_ratio"], mr)
        assert math.isclose(row["score_gap"], row["chosen_cloud_score"] - row["rejected_cloud_score"], abs_tol=1e-12)
        assert row["chosen_answer"] != row["rejected_answer"]
        keys.append((row["consistency_gap"], row["majority_ratio"], row["score_gap"], row["num_valid_rollouts"]))
    assert keys == sorted(keys, reverse=True), "retained pairs are not in descending r_x order"

    retained = {row["prompt_id"] for row in raw}
    worst_kept = min(votes[p][:2] for p in retained)
    best_dropped = max((votes[p][:2] for p in votes if p not in retained), default=None)
    assert best_dropped is None or best_dropped <= worst_kept, (best_dropped, worst_kept)

    print(f"build_cspo_pairs: PASS ({eligible} eligible, {len(raw)} retained)")


if __name__ == "__main__":
    main()
