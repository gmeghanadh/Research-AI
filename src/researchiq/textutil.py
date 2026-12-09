"""Small, dependency-free text utilities shared by parsing, retrieval and evaluation."""

from __future__ import annotations

import hashlib
import re
from collections import Counter

WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9''\-]*")

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "also", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during", "each", "few",
    "for", "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "itself", "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "yourself", "yourselves", "using", "used", "use", "based", "may", "one",
    "two", "paper", "papers", "authors", "author", "study", "work", "results", "show", "shows",
}

# Query-time expansions for the RAG domain. Kept deliberately small and
# transparent (no hidden model): documented in docs/design_decisions.md.
SYNONYMS = {
    "rag": ["retrieval", "augmented", "generation"],
    "retrieval-augmented": ["retrieval", "augmented"],
    "vlm": ["vision", "language", "model"],
    "mllm": ["multimodal", "large", "language", "model"],
    "llm": ["large", "language", "model"],
    "rrf": ["reciprocal", "rank", "fusion"],
    "bm25": ["lexical", "sparse", "retrieval"],
    "ocr": ["optical", "character", "recognition"],
    "peft": ["parameter", "efficient", "fine-tuning"],
    "sota": ["state", "art"],
}

ABBREVIATIONS = {"al", "e.g", "i.e", "fig", "figs", "eq", "eqs", "vs", "cf", "sec", "tab", "no", "approx"}


def normalize(text: str) -> str:
    """Normalise unicode punctuation/quotes and collapse whitespace."""
    text = text.replace("\u00ad", "")  # soft hyphen
    text = text.replace("\ufb00", "ff").replace("\ufb01", "fi").replace("\ufb02", "fl").replace("\ufb03", "ffi")
    text = re.sub(r"[\u2018\u2019\u2032]", "'", text)
    text = re.sub(r"[\u201c\u201d]", '"', text)
    text = re.sub(r"[\u2013\u2014]", "-", text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" ?\n ?", " ", text)
    return text.strip()


def tokenize(text: str, *, keep_stop: bool = False, min_len: int = 2) -> list[str]:
    """Lowercase word tokens; drops stopwords by default."""
    out = []
    for m in WORD_RE.finditer(text.lower()):
        w = m.group(0).strip("'-")
        if len(w) < min_len:
            continue
        if not keep_stop and w in STOPWORDS:
            continue
        out.append(w)
    return out


def expand_terms(text: str) -> list[str]:
    """Tokenise a query and add transparent domain synonyms."""
    terms = tokenize(text)
    expanded: list[str] = []
    for t in terms:
        expanded.append(t)
        expanded.extend(SYNONYMS.get(t, []))
    # de-duplicate, preserve order
    return list(dict.fromkeys(expanded))


def sentences(text: str) -> list[str]:
    """Split text into sentences, guarding common academic abbreviations."""
    text = normalize(text)
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])", text)
    out: list[str] = []
    buf = ""
    for p in parts:
        buf = f"{buf} {p}".strip() if buf else p.strip()
        tail = buf.rsplit(" ", 1)[-1].lower().rstrip(".")
        if tail in ABBREVIATIONS or re.fullmatch(r"(fig|tab|eq|sec|ref)\.?\s*\d+", buf[-12:].lower()):
            continue  # keep buffering, e.g. "et al."
        out.append(buf)
        buf = ""
    if buf:
        out.append(buf)
    return [s for s in out if len(s) > 20]


def ngrams(tokens: list[str], n: int) -> list[str]:
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def keyword_overlap(query_terms: list[str], text: str) -> float:
    """Fraction of distinct query terms present in `text` (0..1)."""
    if not query_terms:
        return 0.0
    doc_terms = set(tokenize(text))
    hits = sum(1 for t in set(query_terms) if t in doc_terms)
    return hits / len(set(query_terms))


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def snippet(text: str, terms: list[str], width: int = 260) -> str:
    """Return a window around the densest occurrence of query terms."""
    text = normalize(text)
    if len(text) <= width:
        return text
    best, best_hits = 0, -1
    lowered = text.lower()
    for term in terms or [""]:
        start = 0
        while True:
            idx = lowered.find(term, start)
            if idx < 0:
                break
            window = lowered[max(0, idx - width // 3) : idx + width]
            hits = sum(window.count(t) for t in terms if t)
            if hits > best_hits:
                best, best_hits = max(0, idx - width // 3), hits
            start = idx + 1
    if best_hits <= 0:
        return text[:width].rsplit(" ", 1)[0] + "..."
    chunk = text[best : best + width]
    prefix = "..." if best > 0 else ""
    suffix = "..." if best + width < len(text) else ""
    return f"{prefix}{chunk.rsplit(' ', 1)[0]}{suffix}"


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


def top_terms(text: str, limit: int = 8) -> list[str]:
    counts = Counter(tokenize(text))
    return [w for w, _ in counts.most_common(limit)]
