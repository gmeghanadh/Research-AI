"""Download the catalogue PDFs into data/papers/ (never committed).

Why a script instead of committing PDFs?
----------------------------------------
Open access does not automatically grant redistribution rights. Some of our
papers are CC BY 4.0 (redistribution allowed with attribution), others use the
arXiv non-exclusive licence or CC BY-NC-ND. To keep the public repository
unambiguously compliant, we ship the catalogue (title, authors, source URL,
licence) and fetch the PDFs locally on demand.

Usage:
    python scripts/fetch_papers.py            # download missing papers
    python scripts/fetch_papers.py --force    # re-download everything
    python scripts/fetch_papers.py --only 2610.41335v1
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from researchiq.indexing import load_catalogue  # noqa: E402

USER_AGENT = "ResearchIQ/1.0 (hackathon project; respectful downloader)"
MAX_BYTES = 80 * 1024 * 1024


def download(url: str, dest: Path, timeout: int = 120) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise RuntimeError(f"refusing oversized download from {url}")
    if not data.startswith(b"%PDF-"):
        raise RuntimeError(f"not a PDF: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the paper catalogue PDFs")
    parser.add_argument("--catalogue", default=str(ROOT / "catalogue" / "papers.json"))
    parser.add_argument("--out", default=str(ROOT / "data" / "papers"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--delay", type=float, default=1.5, help="seconds between downloads")
    args = parser.parse_args(argv)

    catalogue = load_catalogue(args.catalogue)
    out_dir = Path(args.out)
    failures = 0
    for entry in catalogue.get("papers", []):
        pid = entry["paper_id"]
        if args.only and pid not in args.only:
            continue
        dest = out_dir / entry.get("filename", f"{pid}.pdf")
        if dest.exists() and not args.force:
            print(f"[skip] {pid}: {dest.name} already present")
            continue
        url = entry.get("pdf_url") or entry.get("source_url")
        try:
            data = download(url, dest)
            digest = hashlib.sha256(data).hexdigest()[:16]
            print(f"[ok]   {pid}: {len(data)//1024} KB  sha256:{digest}  <- {url}")
        except Exception as exc:
            failures += 1
            print(f"[fail] {pid}: {exc}")
        time.sleep(args.delay)

    print("\nNext step: python -m researchiq.cli ingest --catalogue")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
