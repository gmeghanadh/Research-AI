"""Retrieval K-sweep: shows how Recall/MRR/nDCG change with K.

Writes eval/results/k_sweep.md without disturbing eval/results/latest.*
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from researchiq.evaluate import _mean, retrieval_metrics  # noqa: E402
from researchiq.service import ResearchIQ  # noqa: E402


def main() -> int:
    iq = ResearchIQ(root=ROOT)
    items = [json.loads(line) for line in (ROOT / "eval" / "questions.jsonl").read_text("utf-8").splitlines()
             if line.strip()]
    items = [i for i in items if i.get("expected_sources")]
    ks = [1, 3, 5, 8, 10]
    lines = ["# Retrieval K-sweep", "",
             f"Questions with gold evidence: {len(items)}", "",
             "| K | Recall@K | Precision@K | MRR@K | nDCG@K | Page Recall@K |", "|---|---|---|---|---|---|"]
    for k in ks:
        rows = []
        for item in items:
            hits = iq.retriever.search(item["question"], k=k)
            rows.append(retrieval_metrics(hits, item["expected_sources"], k))
        lines.append(
            f"| {k} | {_mean([r['recall'] for r in rows]):.3f} | "
            f"{_mean([r['precision'] for r in rows]):.3f} | "
            f"{_mean([r['mrr'] for r in rows]):.3f} | "
            f"{_mean([r['ndcg'] for r in rows]):.3f} | "
            f"{_mean([r['page_recall'] for r in rows]):.3f} |"
        )
    out = ROOT / "eval" / "results" / "k_sweep.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
