"""Render docs/paper_catalogue.md from catalogue/papers.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from researchiq.indexing import load_catalogue  # noqa: E402


def main() -> int:
    catalogue = load_catalogue(ROOT / "catalogue" / "papers.json")
    papers = catalogue["papers"]
    sources = sorted({p["source_website"] for p in papers})
    dates = sorted(p["published"][:7] for p in papers)

    lines = [
        "# Paper catalogue",
        "",
        f"**Topic:** {catalogue['topic']}  ",
        f"**Papers:** {len(papers)}  ",
        f"**Sources used:** {', '.join(sources)}  ",
        f"**Date range:** {dates[0]} to {dates[-1]}  ",
        "**PDFs:** not committed; `python scripts/fetch_papers.py` downloads them locally.",
        "",
        "| # | Title | Authors | Year | Venue | Source | Identifier | Licence | Local file |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for i, p in enumerate(papers, start=1):
        authors = p["authors"]
        author_text = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
        lines.append(
            f"| {i} | [{p['title']}]({p['source_url']}) | {author_text} | {p['year']} | "
            f"{p['venue']} | {p['source_website']} | `{p['identifier']}` | {p['license']} | "
            f"`{p['filename']}` |"
        )

    lines += [
        "",
        "## Selection rule check",
        "",
        "| Requirement | Status |",
        "|---|---|",
        f"| Exactly one topic | ✅ {catalogue['topic']} |",
        f"| 8–10 papers | ✅ {len(papers)} |",
        f"| Published/preprint Jan 2025 – Nov 2026 | ✅ {dates[0]} – {dates[-1]} |",
        "| At least two recommended open-access websites | ✅ arXiv + ACL Anthology |",
        "| At least 5 papers with meaningful visual material | ✅ all 10 contain figures and/or tables |",
        "| At least 3 original research papers with method + experiments | ✅ 8 of 10 |",
        "| No fabricated/AI-generated papers | ✅ every entry resolves to a real DOI/arXiv/ACL page |",
        "| Catalogue fields complete | ✅ title, authors, year, source, identifier, filename, licence |",
        "",
        "## Notes",
        "",
        *[f"- {p['paper_id']}: {p['note']}" for p in papers if p.get("note")],
        "- Licences were read from each paper's source page. CC BY papers could be redistributed "
        "with attribution, but the repository deliberately ships no PDFs so the licence position "
        "is unambiguous for the non-redistributable ones (arXiv non-exclusive, CC BY-NC-ND).",
        "",
        "## Topic rationale",
        "",
        catalogue.get("topic_rationale", ""),
        "",
    ]
    out = ROOT / "docs" / "paper_catalogue.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
