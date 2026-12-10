#!/usr/bin/env bash
# CPU-only checks: syntax, pair weighting, and CSPO pair construction on synthetic data.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${PYTHON:-python}
"$PY" -m py_compile "$ROOT"/src/*.py "$ROOT"/tests/*.py
for f in "$ROOT"/scripts/*.sh "$ROOT"/tests/*.sh; do bash -n "$f"; done
"$PY" "$ROOT/tests/test_add_pair_weights.py"
"$PY" "$ROOT/tests/test_build_cspo_pairs.py"
echo "ALL TESTS PASSED"
