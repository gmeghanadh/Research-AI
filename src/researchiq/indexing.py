"""Ingestion pipeline: validate -> parse -> persist -> chunk -> embed -> index."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .chunking import chunk_document
from .config import Settings
from .db import Database
from .embeddings import Embedder, embedder_stamp, get_embedder, serialize
from .parsing import parse_pdf
from .schema import Chunk, Figure, IngestReport, Page, Paper
from .security import validate_pdf

PARSER_VERSION = "1.1"
CATALOGUE_PATH = Path("catalogue") / "papers.json"


def load_catalogue(path: str | Path = CATALOGUE_PATH) -> dict:
    p = Path(path)
    if not p.exists():
        return {"topic": "Advanced Retrieval-Augmented Generation", "papers": []}
    return json.loads(p.read_text(encoding="utf-8"))


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _paper_from_entry(entry: dict, parsed, pdf_path: Path, paper_id: str) -> Paper:
    year = int(entry.get("year") or 0)
    if not year:
        year = int((entry.get("published") or "2025")[:4])
    return Paper(
        paper_id=paper_id,
        title=entry.get("title") or parsed.title,
        authors=entry.get("authors") or parsed.authors,
        year=year,
        venue=entry.get("venue", ""),
        source_website=entry.get("source_website", ""),
        source_url=entry.get("source_url", ""),
        identifier=entry.get("identifier", paper_id),
        filename=pdf_path.name,
        license=entry.get("license", ""),
        sha256=parsed.metadata.get("sha256", ""),
        n_pages=parsed.n_pages,
        added_at=_now(),
        topic=entry.get("topic", "Advanced Retrieval-Augmented Generation"),
        abstract=entry.get("abstract") or parsed.abstract,
    )


def ingest_pdf(
    db: Database,
    settings: Settings,
    pdf_path: str | Path,
    entry: dict | None = None,
    *,
    embedder: Embedder | None = None,
    quiet: bool = False,
) -> IngestReport:
    """Ingest one PDF end-to-end. Safe to re-run (replaces previous rows)."""
    pdf_path = Path(pdf_path)
    validate_pdf(pdf_path, settings.max_upload_mb, settings.max_pdf_pages)
    entry = entry or {}
    paper_id = entry.get("paper_id") or pdf_path.stem

    parsed = parse_pdf(pdf_path, figures_dir=settings.figures_dir, paper_id=paper_id)
    paper = _paper_from_entry(entry, parsed, pdf_path, paper_id)

    db.delete_paper(paper_id)
    db.upsert_paper(paper)
    db.add_pages(
        Page(
            paper_id=paper_id,
            page_no=p.page_no,
            text=p.text,
            n_chars=len(p.text),
            n_images=p.n_images,
            is_scanned=p.is_scanned,
            quality=p.quality,
        )
        for p in parsed.pages
    )
    for record in parsed.figures:
        db.add_figure(Figure(**record))

    chunks = chunk_document(parsed, paper_id, paper.title)
    db.add_chunks(chunks)

    embedder = embedder or get_embedder(settings)
    texts = [c.text for c in chunks]
    vectors = embedder.encode(texts) if texts else None
    if vectors is not None:
        with db.tx() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO embeddings (chunk_id, dim, vec) VALUES (?,?,?)",
                [
                    (c.chunk_id, embedder.dim, serialize(vectors[i]))
                    for i, c in enumerate(chunks)
                ],
            )
    db.set_meta("embedder", embedder_stamp(embedder))
    db.set_meta("parser_version", PARSER_VERSION)

    scanned = sum(1 for p in parsed.pages if p.is_scanned)
    warnings = list(parsed.warnings)
    if not parsed.figures:
        warnings.append("No figures/tables detected.")
    report = IngestReport(
        paper_id=paper_id,
        title=paper.title,
        pages=parsed.n_pages,
        chunks=len(chunks),
        figures=len(parsed.figures),
        scanned_pages=scanned,
        warnings=warnings,
    )
    if not quiet:
        print(f"[ingest] {paper_id}: {report.pages}p {report.chunks} chunks {report.figures} figures"
              + (f" ({scanned} scanned)" if scanned else ""))
    return report


def ingest_catalogue(
    db: Database,
    settings: Settings,
    papers_dir: str | Path | None = None,
    catalogue: str | Path = CATALOGUE_PATH,
    *,
    only: list[str] | None = None,
    force: bool = False,
) -> list[IngestReport]:
    """Ingest every catalogue paper whose PDF exists locally."""
    cat = load_catalogue(catalogue)
    pdf_dir = Path(papers_dir or settings.papers_dir)
    settings.ensure_dirs()
    embedder = get_embedder(settings)
    reports: list[IngestReport] = []
    for entry in cat.get("papers", []):
        pid = entry.get("paper_id") or entry.get("identifier", "").replace("/", "-")
        if only and pid not in only:
            continue
        pdf = pdf_dir / (entry.get("filename") or f"{pid}.pdf")
        if not pdf.exists():
            print(f"[skip] {pid}: {pdf} not found (run scripts/fetch_papers.py)")
            continue
        if not force and db.get_paper(pid) and db.get_meta(f"ingested:{pid}") == str(int(pdf.stat().st_mtime)):
            print(f"[skip] {pid}: already indexed (use --force to redo)")
            continue
        reports.append(ingest_pdf(db, settings, pdf, entry, embedder=embedder))
        db.set_meta(f"ingested:{pid}", str(int(pdf.stat().st_mtime)))
    return reports


def stats(db: Database) -> dict:
    pages = db.page_stats()
    return {
        "papers": db.count("papers"),
        "pages": pages["pages"],
        "scanned_pages": pages["scanned"],
        "avg_chars_per_page": round(float(pages["avg_chars"]), 1),
        "figures": db.count("figures"),
        "chunks": db.count("chunks"),
        "embeddings": db.count("embeddings"),
        "embedder": db.get_meta("embedder", "unknown"),
    }
