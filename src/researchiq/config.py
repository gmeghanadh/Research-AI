"""Central configuration. Everything is environment-driven; no secrets in code."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional at runtime, but listed in requirements
    from dotenv import load_dotenv
except Exception:  # pragma: no cover
    def load_dotenv(*_a, **_k):  # type: ignore
        return False


def _truthy(value: str | None) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    root: Path
    data_dir: Path
    papers_dir: Path
    figures_dir: Path
    db_path: Path
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_timeout: float
    llm_retries: int
    llm_temperature: float
    vlm_model: str
    embedding_provider: str
    embedding_model: str
    top_k: int
    candidates: int
    min_confidence: float
    max_upload_mb: int
    max_pdf_pages: int
    extra: dict = field(default_factory=dict)

    # ---- convenience -------------------------------------------------------
    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key and self.llm_model and self.llm_base_url)

    @property
    def vision_enabled(self) -> bool:
        return self.llm_enabled and bool(self.vlm_model)

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.papers_dir, self.figures_dir):
            p.mkdir(parents=True, exist_ok=True)


def load_settings(root: str | Path | None = None, *, env_file: str | Path | None = None) -> Settings:
    """Load settings from .env + environment.

    Precedence: real environment variables > .env file > defaults.
    """
    root_path = Path(root or Path.cwd()).resolve()
    candidates = [Path(env_file)] if env_file else [root_path / ".env", Path.cwd() / ".env"]
    for cand in candidates:
        if cand and cand.exists():
            load_dotenv(cand, override=False)
            break

    def get(name: str, default: str = "") -> str:
        return os.getenv(name, default).strip()

    data_dir = Path(get("RESEARCHIQ_DATA_DIR", str(root_path / "data")))
    if not data_dir.is_absolute():
        data_dir = (root_path / data_dir).resolve()

    db_path = Path(get("RESEARCHIQ_DB", str(data_dir / "researchiq.db")))
    if not db_path.is_absolute():
        db_path = (root_path / db_path).resolve()

    return Settings(
        root=root_path,
        data_dir=data_dir,
        papers_dir=data_dir / "papers",
        figures_dir=data_dir / "figures",
        db_path=db_path,
        llm_base_url=get("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        # OPENAI_API_KEY accepted as a convenience fallback.
        llm_api_key=get("LLM_API_KEY") or get("OPENAI_API_KEY"),
        llm_model=get("LLM_MODEL", ""),
        llm_timeout=float(get("LLM_TIMEOUT_SECONDS", "60") or 60),
        llm_retries=int(get("LLM_MAX_RETRIES", "2") or 2),
        llm_temperature=float(get("LLM_TEMPERATURE", "0") or 0),
        vlm_model=get("VLM_MODEL", get("LLM_MODEL", "")),
        embedding_provider=get("EMBEDDING_PROVIDER", "auto").lower(),
        embedding_model=get("EMBEDDING_MODEL", "minishlab/potion-base-8M"),
        top_k=int(get("RESEARCHIQ_TOP_K", "8") or 8),
        candidates=int(get("RESEARCHIQ_CANDIDATES", "40") or 40),
        min_confidence=float(get("RESEARCHIQ_MIN_CONFIDENCE", "0.18") or 0.18),
        max_upload_mb=int(get("MAX_UPLOAD_MB", "40") or 40),
        max_pdf_pages=int(get("MAX_PDF_PAGES", "80") or 80),
    )
