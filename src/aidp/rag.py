"""Retrieval-augmented question answering with pluggable answer generators."""

from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any, Protocol

from aidp.config import LLMSpec
from aidp.embeddings import Embedder, tokenize
from aidp.text import split_sentences
from aidp.vectorstore import SearchFilters, SearchHit, VectorStore

NO_ANSWER = "I could not find an answer to that in the indexed documents."


class Answerer(Protocol):
    name: str

    def answer(self, question: str, hits: list[SearchHit]) -> str: ...


class ExtractiveAnswerer:
    """Offline answerer: returns the context sentences that best match the question.

    Sentences are scored by IDF-weighted overlap of question terms and bigrams (IDF over
    the retrieved sentences, so words common to every passage count for little). Only chunks
    scoring close to the best hit are considered. Every sentence keeps its ``[n]`` citation,
    so the answer is grounded by construction and never invents text.
    """

    name = "extractive-v1"

    def __init__(
        self, max_sentences: int = 3, min_overlap: float = 0.25, relative_floor: float = 0.75
    ) -> None:
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap
        self.relative_floor = relative_floor

    @staticmethod
    def _terms(text: str) -> set[str]:
        tokens = tokenize(text)
        return set(tokens) | {f"{a}_{b}" for a, b in pairwise(tokens)}

    def answer(self, question: str, hits: list[SearchHit]) -> str:
        q_terms = self._terms(question)
        if not hits or not q_terms:
            return NO_ANSWER
        # Entity words ("Tidewater Utilities") already did their job during retrieval; for
        # picking sentences the remaining content words ("CEO") are what matter.
        entity = set().union(
            *(
                self._terms(f"{h.metadata.get('company_name', '')} {h.metadata.get('ticker', '')}")
                for h in hits
            )
        )
        q_terms = (q_terms - entity) or q_terms
        floor = hits[0].score * self.relative_floor
        candidates = [
            (n, s)
            for n, hit in enumerate(hits, start=1)
            if hit.score >= floor
            for s in split_sentences(hit.text)
        ]
        sentence_terms = [self._terms(s) for _, s in candidates]
        doc_freq = Counter(t for terms in sentence_terms for t in terms)
        idf = {t: math.log(1 + len(candidates) / (1 + doc_freq[t])) for t in q_terms}
        total = sum(idf.values()) or 1.0

        scored = []
        for order, ((n, sentence), terms) in enumerate(
            zip(candidates, sentence_terms, strict=True)
        ):
            overlap = sum(idf[t] for t in q_terms & terms) / total
            if overlap >= self.min_overlap:
                scored.append((overlap, order, n, sentence))
        if not scored:
            return NO_ANSWER
        best = sorted(scored, key=lambda x: -x[0])[: self.max_sentences]
        top = best[0][0]
        best = [b for b in best if b[0] >= 0.7 * top]  # drop weak trailing matches
        parts, seen = [], set()
        for _, _, n, sentence in sorted(best, key=lambda x: x[1]):  # keep reading order
            if sentence not in seen:
                seen.add(sentence)
                parts.append(f"{sentence} [{n}]")
        return " ".join(parts)


class OpenAICompatibleAnswerer:  # pragma: no cover - requires network + API key
    """Generative answers from any OpenAI-compatible `/chat/completions` endpoint."""

    SYSTEM = (
        "You answer questions about companies using ONLY the numbered context passages. "
        "Cite passages like [1]. If the context does not contain the answer, say so."
    )

    def __init__(self, model: str = "gpt-4o-mini", base_url: str | None = None) -> None:
        import httpx

        self.name = model
        self._client = httpx.Client(
            base_url=base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
            timeout=60,
        )

    def answer(self, question: str, hits: list[SearchHit]) -> str:
        if not hits:
            return NO_ANSWER
        context = "\n\n".join(
            f"[{i}] ({h.metadata.get('title')}) {h.text}" for i, h in enumerate(hits, 1)
        )
        resp = self._client.post(
            "/chat/completions",
            json={
                "model": self.name,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": self.SYSTEM},
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
                ],
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


def build_answerer(spec: LLMSpec) -> Answerer:
    if spec.provider == "extractive":
        return ExtractiveAnswerer()
    if spec.provider == "openai":
        return OpenAICompatibleAnswerer(spec.model or "gpt-4o-mini", spec.base_url)
    raise ValueError(f"Unknown LLM provider: {spec.provider}")


@dataclass
class Answer:
    question: str
    answer: str
    answerer: str
    citations: list[dict[str, Any]] = field(default_factory=list)


class RAGService:
    def __init__(self, embedder: Embedder, store: VectorStore, answerer: Answerer) -> None:
        self.embedder = embedder
        self.store = store
        self.answerer = answerer

    def search(
        self, query: str, k: int = 5, filters: SearchFilters | None = None
    ) -> list[SearchHit]:
        vector = self.embedder.embed([query])[0]
        return self.store.search(vector, k, self.embedder.version, filters)

    def ask(self, question: str, k: int = 4, filters: SearchFilters | None = None) -> Answer:
        hits = self.search(question, k, filters)
        citations = [
            {
                "n": n,
                "chunk_id": h.chunk_id,
                "doc_id": h.doc_id,
                "title": h.metadata.get("title"),
                "ticker": h.metadata.get("ticker"),
                "doc_type": h.metadata.get("doc_type"),
                "date": h.metadata.get("date"),
                "score": round(h.score, 4),
            }
            for n, h in enumerate(hits, start=1)
        ]
        return Answer(question, self.answerer.answer(question, hits), self.answerer.name, citations)
