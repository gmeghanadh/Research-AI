"""Pluggable embedding backends.

The system must be demonstrable with no paid keys, so the default is a *local*
embedder. Three implementations are provided:

* ``model2vec`` - static distilled embeddings (minishlab/potion-base-8M),
  CPU-only, ~30 MB download, strong enough for semantic retrieval.
* ``hashing`` - pure-numpy hashed TF-IDF n-grams. Fully offline, deterministic,
  no downloads. Used automatically if model2vec is unavailable.
* ``openai`` - any OpenAI-compatible /embeddings endpoint.

The active provider is recorded in ``index_meta`` so a mismatched index is
detected at query time instead of silently returning nonsense.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Protocol, Sequence

import numpy as np

from .config import Settings
from .textutil import tokenize


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def _l2(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class HashingEmbedder:
    """Deterministic hashed bag-of-ngrams embedding (no external model).

    This is a classic "hashing trick" feature map with sublinear term
    frequency and L2 normalisation. It is intentionally simple: it provides a
    zero-dependency fallback for offline demos and unit tests.
    """

    name = "hashing-768"

    def __init__(self, dim: int = 768):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        toks = tokenize(text)
        feats = list(toks)
        feats += [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        return feats

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts: dict[int, float] = {}
            for feat in self._features(text):
                h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(h[:4], "little") % self.dim
                sign = 1.0 if h[4] & 1 else -1.0
                counts[idx] = counts.get(idx, 0.0) + sign
            for idx, value in counts.items():
                out[row, idx] = np.sign(value) * np.log1p(abs(value))
        return _l2(out)


class Model2VecEmbedder:
    name = "model2vec"

    def __init__(self, model_name: str = "minishlab/potion-base-8M"):
        from model2vec import StaticModel  # lazy: optional dependency

        self._model = StaticModel.from_pretrained(model_name)
        self.model_name = model_name
        self.name = f"model2vec:{model_name}"
        self.dim = int(getattr(self._model, "dim", 256))

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs = np.asarray(self._model.encode(list(texts)), dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs[None, :]
        return _l2(vecs)


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, settings: Settings, model: str | None = None, timeout: float = 60.0):
        import requests

        self._requests = requests
        self.base_url = settings.llm_base_url.rstrip("/")
        self.api_key = settings.llm_api_key
        self.model = model or "text-embedding-3-small"
        self.name = f"openai:{self.model}"
        self.timeout = timeout
        probe = self._request(["_probe_"])
        self.dim = int(probe.shape[1])

    def _request(self, texts: Sequence[str]) -> np.ndarray:
        resp = self._requests.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={"model": self.model, "input": list(texts)},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()["data"]
        data = sorted(data, key=lambda d: d.get("index", 0))
        return _l2(np.asarray([d["embedding"] for d in data], dtype=np.float32))

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        batch = 64
        return np.vstack([self._request(texts[i : i + batch]) for i in range(0, len(texts), batch)])


def get_embedder(settings: Settings, *, allow_fallback: bool = True) -> Embedder:
    """Resolve the configured embedding backend, degrading gracefully."""
    choice = (settings.embedding_provider or "auto").lower()
    errors: list[str] = []

    if choice in {"auto", "model2vec"}:
        try:
            return Model2VecEmbedder(settings.embedding_model)
        except Exception as exc:  # missing package / no network / cache miss
            errors.append(f"model2vec unavailable ({type(exc).__name__})")
            if choice == "model2vec" and not allow_fallback:
                raise

    if choice in {"auto", "hashing"}:
        return HashingEmbedder()

    if choice == "openai":
        return OpenAIEmbedder(settings)

    raise ValueError(f"Unknown EMBEDDING_PROVIDER={choice!r}. Use auto|model2vec|hashing|openai.")


def serialize(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def deserialize(blob: bytes, dim: int) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32, count=dim)


def embedder_stamp(embedder: Embedder) -> str:
    return json.dumps({"name": embedder.name, "dim": embedder.dim})
