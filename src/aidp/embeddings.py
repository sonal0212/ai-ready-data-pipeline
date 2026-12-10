"""Pluggable embedding providers.

The default :class:`HashingEmbedder` is deterministic, dependency-free and offline, so the
whole pipeline and test-suite run without model downloads or API keys. Neural providers
are available behind optional extras and share the same interface.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from itertools import pairwise
from typing import Protocol, runtime_checkable

import numpy as np

from aidp.config import EmbeddingSpec

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
STOPWORDS = frozenset(
    """a an and are as at be been but by did do does for from had has have he her his how i if
    in into is it its me more most my no not of on or our over said say says she so such than
    that the their them then there these they this those to up us was we were what when where
    which while who whom why will with would you your about also any can could each other per
    should vs""".split()
)


def _fold(tok: str) -> str:
    """Very light suffix folding so 'risks'/'risk' and 'commissioned'/'commission' meet."""
    if tok[-1].isdigit() or "-" in tok or "." in tok:
        return tok  # identifiers such as hlx-204, fy2026, 3.4
    if len(tok) > 6 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 5 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in STOPWORDS or len(tok) < 2:
            continue
        tokens.append(_fold(tok))
    return tokens


@runtime_checkable
class Embedder(Protocol):
    name: str
    version: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalised vectors."""
        ...


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashingEmbedder:
    """Signed feature hashing of unigrams + bigrams with sub-linear TF weighting.

    Stateless (no fitted vocabulary), so vectors are reproducible across runs and machines,
    and documents can be embedded incrementally. It captures lexical rather than semantic
    similarity, which is adequate for identifier- and term-heavy financial text and makes
    retrieval tests meaningful offline.
    """

    name = "hashing"
    version = "hashing-v1"

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def _features(self, text: str) -> Counter[str]:
        tokens = tokenize(text)
        feats = Counter(tokens)
        feats.update(f"{a}_{b}" for a, b in pairwise(tokens))
        return feats

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float64)
        for i, text in enumerate(texts):
            for feat, count in self._features(text).items():
                digest = hashlib.blake2b(feat.encode(), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                sign = 1.0 if (h >> 63) & 1 else -1.0
                weight = (1.0 + math.log(count)) * (0.5 if "_" in feat else 1.0)
                out[i, h % self.dim] += sign * weight
        return _normalize(out)


class SentenceTransformerEmbedder:  # pragma: no cover - requires optional extra + model download
    name = "sentence-transformers"

    def __init__(self, model: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install the 'st' extra: pip install '.[st]'") from exc
        self._model = SentenceTransformer(model)
        self.version = model
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(texts, batch_size=32, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)


class OpenAICompatibleEmbedder:  # pragma: no cover - requires network + API key
    """Any server implementing the OpenAI `/embeddings` API (OpenAI, Azure, vLLM, Ollama...)."""

    name = "openai"

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        base_url: str | None = None,
        dim: int = 1536,
        batch_size: int = 64,
    ) -> None:
        import httpx

        self.version = model
        self.dim = dim
        self.batch_size = batch_size
        self._client = httpx.Client(
            base_url=base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
            timeout=60,
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            resp = self._client.post("/embeddings", json={"model": self.version, "input": batch})
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda d: d["index"])
            vectors.extend(d["embedding"] for d in data)
        matrix = np.asarray(vectors, dtype=np.float64)
        self.dim = matrix.shape[1] if matrix.size else self.dim
        return _normalize(matrix)


def build_embedder(spec: EmbeddingSpec) -> Embedder:
    if spec.provider == "hashing":
        return HashingEmbedder(spec.dim)
    if spec.provider == "sentence-transformers":
        return SentenceTransformerEmbedder(spec.model or "all-MiniLM-L6-v2")
    if spec.provider == "openai":
        return OpenAICompatibleEmbedder(
            spec.model or "text-embedding-3-small", spec.base_url, spec.dim
        )
    raise ValueError(f"Unknown embedding provider: {spec.provider}")
