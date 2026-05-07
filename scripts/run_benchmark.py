#!/usr/bin/env python3
"""
Run the lexical evaluation bundle over benchmarks/gold_eval.jsonl (offline, no API calls).

Usage (from repo root):
  python scripts/run_benchmark.py
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import run_eval_bundle  # noqa: E402


def main() -> int:
    gold = PROJECT_ROOT / "benchmarks" / "gold_eval.jsonl"
    if not gold.exists():
        print(f"Missing {gold}", file=sys.stderr)
        return 1

    rows = []
    faith = []
    rel = []
    rec = []
    hall = []

    for line in gold.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        q = row["query"]
        a = row["answer"]
        c = row["context"]
        sc = run_eval_bundle(q, a, c, [])
        d = sc.to_dict()
        rows.append({"query": q[:60] + ("…" if len(q) > 60 else ""), **d})
        faith.append(d["faithfulness"])
        rel.append(d["answer_relevance"])
        rec.append(d["retrieval_recall"])
        hall.append(d["hallucination_risk"])

    print("# Lexical benchmark (gold_eval.jsonl)\n")
    print("| Query (trimmed) | Faithfulness | Relevance | Recall | Halluc. risk |")
    print("|------------------|-------------:|----------:|-------:|-------------:|")
    for r in rows:
        print(
            f"| {r['query']} | {r['faithfulness']:.3f} | {r['answer_relevance']:.3f} | "
            f"{r['retrieval_recall']:.3f} | {r['hallucination_risk']:.3f} |"
        )
    print()
    print(
        f"**Means** - faithfulness {statistics.mean(faith):.3f}, relevance {statistics.mean(rel):.3f}, "
        f"recall {statistics.mean(rec):.3f}, hallucination_risk {statistics.mean(hall):.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
