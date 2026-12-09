"""Run the demo questions from the challenge brief and print cited answers.

    python scripts/demo_queries.py
    python scripts/demo_queries.py --mode extractive
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from researchiq.service import ResearchIQ  # noqa: E402

DEMOS = [
    ("cross-paper overview",
     "What are the main research problems addressed by the selected papers, and how do their approaches differ?"),
    ("architecture comparison",
     "Compare how Pix2Evidence and MCite-RL improve the reliability of visual evidence."),
    ("benchmark comparison",
     "Which papers evaluate on HotpotQA, and what do they use it for?"),
    ("figure interpretation",
     "What does Figure 2 of MCite-RL show, and what are its main components?"),
    ("chart trend",
     "Explain the trend in Figure 3 of Pix2Evidence."),
    ("table reading",
     "What does Table 1 of Balancing the Blend report?"),
    ("limitations",
     "Which limitations are explicitly acknowledged by the authors of Pix2Evidence?"),
    ("conflicting findings",
     "Do the papers agree that adding more retrieval paths always improves accuracy?"),
    ("missing evidence (should refuse)",
     "What is the carbon footprint in kg CO2e of training these systems?"),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="auto", choices=["auto", "llm", "extractive"])
    parser.add_argument("--k", type=int, default=8)
    args = parser.parse_args(argv)

    iq = ResearchIQ(root=ROOT)
    print(f"Answering mode: {iq.answering_mode} | papers: {iq.stats()['papers']}\n")
    for title, question in DEMOS:
        print("=" * 100)
        print(f"{title.upper()}\nQ: {question}\n")
        answer = iq.ask(question, k=args.k, mode=args.mode)
        print(answer.text)
        print(f"\n[mode={answer.mode} refused={answer.refused} confidence={iq.retriever.last_confidence:.2f}]")
        for c in answer.citations[:5]:
            fig = f" {c.figure_label}" if c.figure_label else ""
            print(f"  [{c.source_id}] {c.paper_title[:60]} p.{c.page}{fig}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
