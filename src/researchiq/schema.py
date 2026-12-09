"""Typed records shared across ingestion, retrieval, answering and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Paper:
    paper_id: str
    title: str
    authors: list[str]
    year: int
    venue: str
    source_website: str
    source_url: str
    identifier: str
    filename: str
    license: str
    sha256: str
    n_pages: int
    added_at: str
    topic: str = "Advanced Retrieval-Augmented Generation"
    abstract: str = ""


@dataclass
class Page:
    paper_id: str
    page_no: int
    text: str
    n_chars: int
    n_images: int
    is_scanned: bool
    quality: str  # "high" | "medium" | "low"


@dataclass
class Figure:
    figure_id: str
    paper_id: str
    page_no: int
    kind: str  # "figure" | "table"
    label: str  # "Figure 3" / "Table 2"
    caption: str
    section: str
    image_path: str | None
    bbox: tuple[float, float, float, float] | None
    image_source: str  # "embedded" | "page_region" | "none"
    ocr_text: str = ""
    linked_text: str = ""
    vlm_description: str = ""
    vlm_model: str = ""


@dataclass
class Chunk:
    chunk_id: str
    paper_id: str
    page_no: int
    section: str
    kind: str  # "text" | "figure" | "table"
    ord: int
    text: str
    n_words: int
    figure_id: str | None
    content_hash: str
    paper_title: str = ""
    figure_label: str = ""


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    bm25: float = 0.0
    cosine: float = 0.0
    lexical_rank: int | None = None
    dense_rank: int | None = None
    rerank: float = 0.0
    reason: str = ""


@dataclass
class Citation:
    source_id: str  # "S1"
    chunk_id: str
    paper_id: str
    paper_title: str
    page: int
    section: str
    kind: str
    figure_label: str
    snippet: str
    score: float
    support: float = 0.0  # overlap between the claim and the source text


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    refusal_reason: str = ""
    mode: str = "extractive"  # "llm" | "extractive"
    warnings: list[str] = field(default_factory=list)
    security_flags: list[str] = field(default_factory=list)
    latency_ms: int = 0

    def citation_table(self) -> list[dict]:
        return [
            {
                "source": c.source_id,
                "paper": c.paper_title,
                "page": c.page,
                "section": c.section,
                "kind": c.kind,
                "figure": c.figure_label,
                "support": round(c.support, 3),
            }
            for c in self.citations
        ]


@dataclass
class ComparisonRow:
    aspect: str
    cells: dict[str, str]  # paper_id -> grounded statement (with [S#] markers)
    citations: list[Citation] = field(default_factory=list)


@dataclass
class Comparison:
    paper_ids: list[str]
    rows: list[ComparisonRow]
    summary: str
    mode: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class IngestReport:
    paper_id: str
    title: str
    pages: int
    chunks: int
    figures: int
    scanned_pages: int
    warnings: list[str] = field(default_factory=list)


@dataclass
class FigureAnswer:
    question: str
    figure: Figure
    description: str
    answer: str
    method: str  # "vlm" | "ocr+caption" | "caption"
    limitations: list[str] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
