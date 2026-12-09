"""SQLite persistence: papers, pages, figures, chunks, FTS5 index and vectors.

Design notes
------------
* One file, zero servers. Makes the demo portable and the evaluation
  reproducible on any machine.
* BM25 comes from SQLite's built-in FTS5 module (no Elasticsearch needed) and
  dense vectors are stored as float32 BLOBs. For collections of this size
  (10 papers ≈ 2-5k chunks) an in-process cosine scan is sub-10 ms, so a
  separate vector database would add operational cost without benefit.
* Chunks are immutable once written; re-ingesting a paper deletes all of its
  rows by `paper_id` first (cascade handled explicitly).
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from .schema import Chunk, Figure, Page, Paper

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    paper_id        TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    authors         TEXT NOT NULL,
    year            INTEGER NOT NULL,
    venue           TEXT,
    source_website  TEXT,
    source_url      TEXT,
    identifier      TEXT,
    filename        TEXT,
    license         TEXT,
    sha256          TEXT,
    n_pages         INTEGER,
    added_at        TEXT,
    topic           TEXT,
    abstract        TEXT
);

CREATE TABLE IF NOT EXISTS pages (
    paper_id    TEXT NOT NULL,
    page_no     INTEGER NOT NULL,
    text        TEXT NOT NULL,
    n_chars     INTEGER NOT NULL,
    n_images    INTEGER NOT NULL,
    is_scanned  INTEGER NOT NULL DEFAULT 0,
    quality     TEXT NOT NULL DEFAULT 'high',
    PRIMARY KEY (paper_id, page_no)
);

CREATE TABLE IF NOT EXISTS figures (
    figure_id     TEXT PRIMARY KEY,
    paper_id      TEXT NOT NULL,
    page_no       INTEGER NOT NULL,
    kind          TEXT NOT NULL,
    label         TEXT NOT NULL,
    caption       TEXT NOT NULL,
    section       TEXT,
    image_path    TEXT,
    bbox          TEXT,
    image_source  TEXT,
    ocr_text      TEXT DEFAULT '',
    linked_text   TEXT DEFAULT '',
    vlm_description TEXT DEFAULT '',
    vlm_model     TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_figures_paper ON figures(paper_id);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id      TEXT PRIMARY KEY,
    paper_id      TEXT NOT NULL,
    page_no       INTEGER NOT NULL,
    section       TEXT,
    kind          TEXT NOT NULL,
    ord           INTEGER NOT NULL,
    text          TEXT NOT NULL,
    n_words       INTEGER NOT NULL,
    figure_id     TEXT,
    content_hash  TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunks_paper ON chunks(paper_id);
CREATE INDEX IF NOT EXISTS idx_chunks_kind ON chunks(kind);
CREATE INDEX IF NOT EXISTS idx_chunks_figure ON chunks(figure_id);

-- Standalone FTS table (not external-content) to keep re-indexing simple.
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    chunk_id UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id  TEXT PRIMARY KEY,
    dim       INTEGER NOT NULL,
    vec       BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS index_meta (
    key    TEXT PRIMARY KEY,
    value  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id      TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    config      TEXT,
    metrics     TEXT,
    report_path TEXT
);

CREATE TABLE IF NOT EXISTS query_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    question    TEXT NOT NULL,
    mode        TEXT,
    refused     INTEGER,
    latency_ms  INTEGER,
    n_sources   INTEGER,
    flags       TEXT
);
"""


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    # ------------------------------------------------------------------ infra
    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        try:
            yield self._conn
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def execute(self, sql: str, params: Sequence = ()) -> sqlite3.Cursor:
        return self._conn.execute(sql, params)

    # ----------------------------------------------------------------- papers
    def upsert_paper(self, paper: Paper) -> None:
        with self.tx() as c:
            c.execute(
                """INSERT INTO papers (paper_id,title,authors,year,venue,source_website,source_url,
                       identifier,filename,license,sha256,n_pages,added_at,topic,abstract)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(paper_id) DO UPDATE SET
                       title=excluded.title, authors=excluded.authors, year=excluded.year,
                       venue=excluded.venue, source_website=excluded.source_website,
                       source_url=excluded.source_url, identifier=excluded.identifier,
                       filename=excluded.filename, license=excluded.license,
                       sha256=excluded.sha256, n_pages=excluded.n_pages,
                       topic=excluded.topic, abstract=excluded.abstract""",
                (
                    paper.paper_id, paper.title, json.dumps(paper.authors, ensure_ascii=False),
                    paper.year, paper.venue, paper.source_website, paper.source_url,
                    paper.identifier, paper.filename, paper.license, paper.sha256,
                    paper.n_pages, paper.added_at, paper.topic, paper.abstract,
                ),
            )

    def get_paper(self, paper_id: str) -> Paper | None:
        row = self.execute("SELECT * FROM papers WHERE paper_id=?", (paper_id,)).fetchone()
        return self._row_to_paper(row) if row else None

    def papers(self) -> list[Paper]:
        rows = self.execute("SELECT * FROM papers ORDER BY year, title").fetchall()
        return [self._row_to_paper(r) for r in rows]

    @staticmethod
    def _row_to_paper(row: sqlite3.Row) -> Paper:
        d = dict(row)
        d["authors"] = json.loads(d.get("authors") or "[]")
        for k in ("venue", "source_website", "source_url", "identifier", "filename", "license", "sha256", "topic", "abstract"):
            d[k] = d.get(k) or ""
        return Paper(**d)

    def delete_paper(self, paper_id: str) -> None:
        with self.tx() as c:
            chunk_ids = [r[0] for r in c.execute("SELECT chunk_id FROM chunks WHERE paper_id=?", (paper_id,))]
            for cid in chunk_ids:
                c.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (cid,))
                c.execute("DELETE FROM embeddings WHERE chunk_id=?", (cid,))
            c.execute("DELETE FROM chunks WHERE paper_id=?", (paper_id,))
            c.execute("DELETE FROM figures WHERE paper_id=?", (paper_id,))
            c.execute("DELETE FROM pages WHERE paper_id=?", (paper_id,))
            c.execute("DELETE FROM papers WHERE paper_id=?", (paper_id,))

    # ------------------------------------------------------------------ pages
    def add_pages(self, pages: Iterable[Page]) -> None:
        with self.tx() as c:
            c.executemany(
                """INSERT OR REPLACE INTO pages (paper_id,page_no,text,n_chars,n_images,is_scanned,quality)
                   VALUES (?,?,?,?,?,?,?)""",
                [(p.paper_id, p.page_no, p.text, p.n_chars, p.n_images, int(p.is_scanned), p.quality) for p in pages],
            )

    def page_text(self, paper_id: str, page_no: int) -> str:
        row = self.execute("SELECT text FROM pages WHERE paper_id=? AND page_no=?", (paper_id, page_no)).fetchone()
        return row["text"] if row else ""

    def page_stats(self) -> dict:
        row = self.execute(
            """SELECT COUNT(*) AS pages, COALESCE(SUM(is_scanned),0) AS scanned,
                      COALESCE(AVG(n_chars),0) AS avg_chars FROM pages"""
        ).fetchone()
        return dict(row)

    # ---------------------------------------------------------------- figures
    def add_figure(self, fig: Figure) -> None:
        with self.tx() as c:
            c.execute(
                """INSERT OR REPLACE INTO figures
                   (figure_id,paper_id,page_no,kind,label,caption,section,image_path,bbox,image_source,
                    ocr_text,linked_text,vlm_description,vlm_model)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    fig.figure_id, fig.paper_id, fig.page_no, fig.kind, fig.label, fig.caption,
                    fig.section, fig.image_path, json.dumps(fig.bbox) if fig.bbox else None,
                    fig.image_source, fig.ocr_text, fig.linked_text, fig.vlm_description, fig.vlm_model,
                ),
            )

    def get_figure(self, figure_id: str) -> Figure | None:
        row = self.execute("SELECT * FROM figures WHERE figure_id=?", (figure_id,)).fetchone()
        return self._row_to_figure(row) if row else None

    def find_figure(self, paper_id: str, label: str) -> Figure | None:
        label = label.strip().rstrip(".:")
        row = self.execute(
            "SELECT * FROM figures WHERE paper_id=? AND lower(label)=lower(?) LIMIT 1", (paper_id, label)
        ).fetchone()
        return self._row_to_figure(row) if row else None

    def figures(self, paper_id: str | None = None) -> list[Figure]:
        if paper_id:
            rows = self.execute("SELECT * FROM figures WHERE paper_id=? ORDER BY page_no", (paper_id,)).fetchall()
        else:
            rows = self.execute("SELECT * FROM figures ORDER BY paper_id, page_no").fetchall()
        return [self._row_to_figure(r) for r in rows]

    @staticmethod
    def _row_to_figure(row: sqlite3.Row) -> Figure:
        d = dict(row)
        d["bbox"] = tuple(json.loads(d["bbox"])) if d.get("bbox") else None
        for k in ("section", "image_path", "image_source", "ocr_text", "linked_text", "vlm_description", "vlm_model"):
            d[k] = d.get(k) or ""
        return Figure(**d)

    def save_vlm_description(self, figure_id: str, description: str, model: str) -> None:
        with self.tx() as c:
            c.execute(
                "UPDATE figures SET vlm_description=?, vlm_model=? WHERE figure_id=?",
                (description, model, figure_id),
            )

    # ----------------------------------------------------------------- chunks
    def add_chunks(self, chunks: Iterable[Chunk]) -> None:
        chunks = list(chunks)
        with self.tx() as c:
            c.executemany(
                """INSERT OR REPLACE INTO chunks
                   (chunk_id,paper_id,page_no,section,kind,ord,text,n_words,figure_id,content_hash)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                [
                    (ch.chunk_id, ch.paper_id, ch.page_no, ch.section, ch.kind, ch.ord, ch.text,
                     ch.n_words, ch.figure_id, ch.content_hash)
                    for ch in chunks
                ],
            )
            c.executemany(
                "INSERT INTO chunks_fts (text, chunk_id) VALUES (?,?)",
                [(f"{ch.section}. {ch.text}" if ch.section else ch.text, ch.chunk_id) for ch in chunks],
            )

    def chunks(self, paper_id: str | None = None) -> list[Chunk]:
        if paper_id:
            rows = self.execute("SELECT * FROM chunks WHERE paper_id=? ORDER BY ord", (paper_id,)).fetchall()
        else:
            rows = self.execute("SELECT * FROM chunks ORDER BY paper_id, ord").fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def chunk(self, chunk_id: str) -> Chunk | None:
        row = self.execute("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        return self._row_to_chunk(row) if row else None

    def chunks_by_ids(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        if not chunk_ids:
            return {}
        marks = ",".join("?" * len(chunk_ids))
        rows = self.execute(f"SELECT * FROM chunks WHERE chunk_id IN ({marks})", tuple(chunk_ids)).fetchall()
        return {r["chunk_id"]: self._row_to_chunk(r) for r in rows}

    def _row_to_chunk(self, row: sqlite3.Row) -> Chunk:
        d = dict(row)
        d["section"] = d.get("section") or ""
        d["figure_id"] = d.get("figure_id") or None
        return Chunk(**d)

    def fts_search(self, match_query: str, limit: int = 200) -> list[tuple[str, float]]:
        if not match_query.strip():
            return []
        try:
            rows = self.execute(
                "SELECT chunk_id, bm25(chunks_fts) AS s FROM chunks_fts WHERE chunks_fts MATCH ? "
                "ORDER BY s LIMIT ?",
                (match_query, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        # bm25() returns a negative score where lower is better.
        return [(r["chunk_id"], -float(r["s"])) for r in rows]

    def count(self, table: str) -> int:
        if table not in {"papers", "pages", "figures", "chunks", "embeddings"}:
            raise ValueError("unknown table")
        return int(self.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"])

    # ------------------------------------------------------------- embeddings
    def set_meta(self, key: str, value: str) -> None:
        with self.tx() as c:
            c.execute("INSERT OR REPLACE INTO index_meta (key,value) VALUES (?,?)", (key, value))

    def get_meta(self, key: str, default: str = "") -> str:
        row = self.execute("SELECT value FROM index_meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    # --------------------------------------------------------------- misc log
    def log_query(self, question: str, mode: str, refused: bool, latency_ms: int, n_sources: int,
                  flags: list[str], created_at: str) -> None:
        with self.tx() as c:
            c.execute(
                """INSERT INTO query_log (created_at,question,mode,refused,latency_ms,n_sources,flags)
                   VALUES (?,?,?,?,?,?,?)""",
                (created_at, question, mode, int(refused), latency_ms, n_sources, json.dumps(flags)),
            )

    def recent_queries(self, limit: int = 20) -> list[dict]:
        rows = self.execute(
            "SELECT * FROM query_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def add_eval_run(self, run_id: str, created_at: str, config: dict, metrics: dict, report_path: str) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO eval_runs (run_id,created_at,config,metrics,report_path) VALUES (?,?,?,?,?)",
                (run_id, created_at, json.dumps(config), json.dumps(metrics), report_path),
            )

    def eval_runs(self, limit: int = 10) -> list[dict]:
        rows = self.execute("SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["config"] = json.loads(d.get("config") or "{}")
            d["metrics"] = json.loads(d.get("metrics") or "{}")
            out.append(d)
        return out
