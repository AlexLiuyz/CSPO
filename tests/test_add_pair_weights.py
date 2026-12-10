#!/usr/bin/env python3
import json, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
script = ROOT / "src" / "add_pair_weights.py"
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    rollouts = []
    for pid in ["p0", "p1"]:
        for i in range(8):
            rollouts.append({"prompt_id": pid, "rollout_id": i, "response": str(i)})
    pairs = [
        {"id":"hybrid_p0","prompt_id":"p0","problem":"q0","chosen":"a","rejected":"b","chosen_count":5,"rejected_count":1,"x":7},
        {"id":"hybrid_p1","prompt_id":"p1","problem":"q1","chosen":"c","rejected":"d","chosen_count":4,"rejected_count":2,"x":8},
    ]
    for name, rows in [("r.jsonl", rollouts), ("p.jsonl", pairs)]:
        with (td/name).open("w") as f:
            for row in rows: f.write(json.dumps(row)+"\n")
    subprocess.check_call([sys.executable, str(script), "--input-pairs-jsonl", str(td/"p.jsonl"), "--rollouts-jsonl", str(td/"r.jsonl"), "--output-jsonl", str(td/"o.jsonl"), "--summary-json", str(td/"s.json")])
    out=[json.loads(x) for x in (td/"o.jsonl").read_text().splitlines()]
    assert out[0]["pair_weight"] == 0.5
    assert out[1]["pair_weight"] == 0.25
    assert [r["x"] for r in out] == [7,8]
    assert all(r["nll_alpha"] == 1.0 and r["loss_metadata"]["pair_method"] == "cspo" for r in out)
print("add_pair_weights: PASS")
