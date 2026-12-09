"""Command-line interface.

Examples
--------
    researchiq stats
    researchiq ingest --catalogue --force
    researchiq ask "How does Pix2Evidence fuse image and text evidence?" --json
    researchiq compare 2610.41335v1 2608.21808v1
    researchiq figure-ask 2608.21808v1 "Figure 2" "Explain the two-stage pipeline"
    researchiq eval --mode extractive --limit 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .service import ResearchIQ


def _print_answer(answer, as_json: bool) -> None:
    if as_json:
        print(json.dumps(
            {
                "question": answer.question,
                "answer": answer.text,
                "refused": answer.refused,
                "mode": answer.mode,
                "citations": answer.citation_table(),
                "warnings": answer.warnings,
                "security_flags": answer.security_flags,
                "latency_ms": answer.latency_ms,
            },
            indent=2,
            ensure_ascii=False,
        ))
        return
    print(answer.text)
    print()
    print(f"[mode={answer.mode} refused={answer.refused} latency={answer.latency_ms} ms]")
    if answer.citations:
        print("\nSources:")
        for c in answer.citations:
            fig = f" {c.figure_label}" if c.figure_label else ""
            print(f"  [{c.source_id}] {c.paper_title} - page {c.page}{fig} ({c.kind}, support {c.support:.2f})")
    for warning in answer.warnings:
        print(f"  ! {warning}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="researchiq", description="ResearchIQ CLI")
    parser.add_argument("--root", default=".", help="project root (default: current directory)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("stats", help="show index statistics")
    sub.add_parser("papers", help="list indexed papers")

    p_ingest = sub.add_parser("ingest", help="ingest PDFs")
    p_ingest.add_argument("--catalogue", action="store_true", help="ingest every catalogued paper found in data/papers")
    p_ingest.add_argument("--paper", action="append", default=[], help="path to a PDF (repeatable)")
    p_ingest.add_argument("--force", action="store_true", help="re-index already indexed papers")

    p_ask = sub.add_parser("ask", help="ask a question")
    p_ask.add_argument("question")
    p_ask.add_argument("-k", type=int, default=None)
    p_ask.add_argument("--paper", action="append", default=[], help="restrict to paper id (repeatable)")
    p_ask.add_argument("--mode", default="auto", choices=["auto", "llm", "extractive"])
    p_ask.add_argument("--json", action="store_true")

    p_cmp = sub.add_parser("compare", help="compare two or more papers")
    p_cmp.add_argument("paper_ids", nargs="+")
    p_cmp.add_argument("--json", action="store_true")

    p_fig = sub.add_parser("figures", help="list extracted figures/tables")
    p_fig.add_argument("--paper", default=None)

    p_figask = sub.add_parser("figure-ask", help="ask about a specific figure")
    p_figask.add_argument("paper_id")
    p_figask.add_argument("label", help='e.g. "Figure 2"')
    p_figask.add_argument("question")

    p_eval = sub.add_parser("eval", help="run the evaluation set")
    p_eval.add_argument("--limit", type=int, default=None)
    p_eval.add_argument("--mode", default="auto", choices=["auto", "llm", "extractive"])
    p_eval.add_argument("--k", type=int, default=5)
    p_eval.add_argument("--questions", default="eval/questions.jsonl")

    sub.add_parser("serve", help="launch the Streamlit UI")

    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(args.root) / "src"))

    if args.command == "serve":
        import subprocess

        app = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)])

    iq = ResearchIQ(root=args.root)

    if args.command == "stats":
        print(json.dumps(iq.stats(), indent=2))
    elif args.command == "papers":
        for p in iq.papers():
            print(f"{p.paper_id:28s} {p.year}  {p.title[:80]}")
    elif args.command == "ingest":
        reports = []
        if args.catalogue:
            reports += iq.ingest_all(force=args.force)
        for path in args.paper:
            reports.append(iq.ingest(path))
        if not reports:
            print("Nothing ingested. Use --catalogue or --paper <path>.")
        for r in reports:
            print(f"{r.paper_id}: {r.pages} pages, {r.chunks} chunks, {r.figures} figures, "
                  f"{r.scanned_pages} scanned pages")
            for w in r.warnings[:5]:
                print(f"  ! {w}")
    elif args.command == "ask":
        _print_answer(iq.ask(args.question, k=args.k, paper_ids=args.paper or None, mode=args.mode), args.json)
    elif args.command == "compare":
        result = iq.compare(args.paper_ids)
        if args.json:
            print(json.dumps(
                {
                    "paper_ids": result.paper_ids,
                    "mode": result.mode,
                    "summary": result.summary,
                    "rows": [
                        {"aspect": r.aspect,
                         "cells": {iq.paper_title(pid): text for pid, text in r.cells.items()}}
                        for r in result.rows
                    ],
                    "warnings": result.warnings,
                },
                indent=2, ensure_ascii=False,
            ))
        else:
            print(result.summary, "\n")
            for row in result.rows:
                print(f"{row.aspect}:")
                for pid, cell in row.cells.items():
                    print(f"  - {iq.paper_title(pid)}: {cell}")
            for w in result.warnings:
                print(f"! {w}")
    elif args.command == "figures":
        for f in iq.figures(args.paper):
            print(f"{f.paper_id:28s} p{f.page_no:<3d} {f.label:12s} {f.kind:6s} "
                  f"img={'yes' if f.image_path else 'no ':3s} {f.caption[:70]}")
    elif args.command == "figure-ask":
        result = iq.ask_figure(args.paper_id, args.label, args.question)
        print(result.answer)
        print(f"\n[method={result.method}]")
        for lim in result.limitations:
            print(f"  ! {lim}")
    elif args.command == "eval":
        from .evaluate import run_evaluation

        report = run_evaluation(iq, mode=args.mode, k=args.k, limit=args.limit,
                                questions_path=args.questions)
        print(report["summary_markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
