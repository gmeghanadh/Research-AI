"""Service facade used by the CLI, the Streamlit app and the evaluation harness.

Keeping one entry point means the demo, the tests and the evaluation all exercise
exactly the same code path (a common source of "works in the demo" failures).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .answering import Answerer
from .config import Settings, load_settings
from .db import Database
from .embeddings import get_embedder
from .indexing import ingest_catalogue, ingest_pdf, stats as _stats
from .llm import LLMClient
from .retrieval import Retriever
from .schema import Answer, Comparison, Figure, FigureAnswer, IngestReport


class ResearchIQ:
    def __init__(self, root: str | Path | None = None, settings: Settings | None = None):
        self.settings = settings or load_settings(root)
        self.settings.ensure_dirs()
        self.db = Database(self.settings.db_path)
        self.llm = LLMClient(self.settings)
        self.embedder = get_embedder(self.settings)
        self.retriever = Retriever(self.db, self.settings, self.embedder)
        self.answerer = Answerer(self.db, self.settings, self.retriever, self.llm)

    # ------------------------------------------------------------------ data
    @property
    def answering_mode(self) -> str:
        return "llm" if self.llm.available else "extractive"

    def ingest(self, pdf_path: str | Path, entry: dict | None = None) -> IngestReport:
        return ingest_pdf(self.db, self.settings, pdf_path, entry, embedder=self.embedder)

    def ingest_all(self, *, force: bool = False) -> list[IngestReport]:
        return ingest_catalogue(self.db, self.settings, force=force)

    def papers(self):
        return self.db.papers()

    def stats(self) -> dict:
        return _stats(self.db)

    def figures(self, paper_id: str | None = None) -> list[Figure]:
        return self.db.figures(paper_id)

    def figure(self, paper_id: str, label: str) -> Figure | None:
        return self.db.find_figure(paper_id, label)

    def paper_title(self, paper_id: str) -> str:
        paper = self.db.get_paper(paper_id)
        return paper.title if paper else paper_id

    # ------------------------------------------------------------------- ask
    def ask(self, question: str, *, k: int | None = None, paper_ids: Sequence[str] | None = None,
            mode: str = "auto") -> Answer:
        return self.answerer.ask(question, top_k=k, paper_ids=paper_ids, mode=mode)

    def compare(self, paper_ids: Sequence[str], aspects: Sequence[str] | None = None,
                mode: str = "auto") -> Comparison:
        return self.answerer.compare(paper_ids, aspects, mode=mode)

    def synthesize(self, question: str | None = None) -> Answer:
        return self.answerer.synthesize(question)

    def ask_figure(self, paper_id: str, label: str, question: str) -> FigureAnswer:
        return self.answerer.ask_figure(paper_id, label, question)

    def close(self) -> None:
        self.db.close()
