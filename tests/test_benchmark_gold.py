"""Gold benchmark file sanity check."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.metrics import run_eval_bundle

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "benchmarks" / "gold_eval.jsonl"


def test_gold_eval_jsonl_exists_and_runs():
    assert GOLD.exists(), "benchmarks/gold_eval.jsonl should exist"
    n = 0
    for line in GOLD.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        sc = run_eval_bundle(row["query"], row["answer"], row["context"], [])
        d = sc.to_dict()
        assert 0.0 <= d["faithfulness"] <= 1.0
        n += 1
    assert n >= 1
