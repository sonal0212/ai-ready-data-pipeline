"""Retrieval relevance and index behaviour on the synthetic corpus."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from aidp.embeddings import HashingEmbedder
from aidp.pipeline import run_pipeline
from aidp.rag import NO_ANSWER, ExtractiveAnswerer, RAGService
from aidp.vectorstore import SearchFilters, SQLiteVectorStore

from .conftest import AS_OF

# (question, ticker expected in the top-1 hit, phrase the answer must contain)
GOLDEN = [
    ("What happened in the Phase III trial of HLX-204?", "HLXB", "primary endpoint"),
    ("Which company commissioned an offshore wind farm?", "BPEN", "Seabright"),
    ("Who opened an automated cross-dock hub in Rotterdam?", "CRVD", "Rotterdam"),
    ("What is Ostrander's combined ratio?", "OSTI", "92.5%"),
    ("Tell me about the Halo AI accelerator chip", "LARC", "Halo"),
    ("How much did cocoa input costs rise?", "SAFC", "38%"),
    ("What return on equity did the rate case allow?", "TDWU", "9.8%"),
    ("Who is the CEO of Tidewater Utilities?", "TDWU", "George Patel"),
    ("Lithium carbonate production at the Atacama brine project", "QLMT", "lithium carbonate"),
    ("Annual recurring revenue of Aurora Cloud", "AURC", "USD 2 billion"),
]


@pytest.fixture(scope="module")
def rag(run_result, cfg) -> RAGService:  # type: ignore[no-untyped-def]
    emb = HashingEmbedder(cfg.embedding.dim)
    return RAGService(emb, SQLiteVectorStore(cfg.vector_store.path), ExtractiveAnswerer())


@pytest.mark.parametrize(("question", "ticker", "phrase"), GOLDEN)
def test_golden_questions(rag: RAGService, question: str, ticker: str, phrase: str) -> None:
    hits = rag.search(question, k=5)
    assert hits[0].metadata["ticker"] == ticker
    answer = rag.ask(question)
    assert phrase in answer.answer and "[1]" in answer.answer


def test_hit_rate_at_3(rag: RAGService) -> None:
    hits_at_3 = sum(
        any(h.metadata["ticker"] == t for h in rag.search(q, k=3)) for q, t, _ in GOLDEN
    )
    assert hits_at_3 / len(GOLDEN) == 1.0


def test_unanswerable_question(rag: RAGService) -> None:
    assert rag.ask("What is the capital of France?").answer == NO_ANSWER


def test_numeric_question_hits_serialised_fundamentals(rag: RAGService) -> None:
    answer = rag.ask("What was Lumen Arc revenue in Q1 FY2026?")
    assert answer.citations[0]["doc_type"] == "fundamentals_summary"
    assert answer.answer.startswith("In Q1 FY2026, Lumen Arc Semiconductors reported revenue")


def test_metadata_filters(rag: RAGService) -> None:
    hits = rag.search("risks", k=10, filters=SearchFilters(ticker="safc"))
    assert hits and {h.metadata["ticker"] for h in hits} == {"SAFC"}
    hits = rag.search("revenue", k=10, filters=SearchFilters(doc_type="annual_report"))
    assert {h.metadata["doc_type"] for h in hits} == {"annual_report"}
    hits = rag.search("revenue", k=50, filters=SearchFilters(sector="Financials"))
    assert {h.metadata["ticker"] for h in hits} == {"NWCH", "OSTI"}
    hits = rag.search("earnings", k=50, filters=SearchFilters(date_from=date(2026, 4, 1)))
    assert hits and all(h.metadata["date"] >= "2026-04-01" for h in hits)


def test_quarantined_documents_are_not_indexed(rag: RAGService) -> None:
    hits = rag.search("Vexley strategic review sale of the company", k=50)
    assert all(h.metadata["ticker"] != "VXLY" for h in hits)
    assert all(not h.doc_id.endswith("_copy") for h in hits)


def test_rerun_is_idempotent(fresh_cfg) -> None:  # type: ignore[no-untyped-def]
    first = run_pipeline(fresh_cfg, as_of=AS_OF)
    store = SQLiteVectorStore(fresh_cfg.vector_store.path)
    count = store.count()
    second = run_pipeline(fresh_cfg, as_of=AS_OF)
    assert count == first.chunks_indexed == second.chunks_indexed == store.count()


def test_embedding_model_change_rebuilds_index(fresh_cfg) -> None:  # type: ignore[no-untyped-def]
    run_pipeline(fresh_cfg, as_of=AS_OF)
    run_pipeline(fresh_cfg, as_of=AS_OF, embedder=_RenamedEmbedder(fresh_cfg.embedding.dim))
    store = SQLiteVectorStore(fresh_cfg.vector_store.path)
    assert store.model_versions() == {"hashing-v1-test"}


def test_store_rejects_dimension_mismatch(cfg) -> None:  # type: ignore[no-untyped-def]
    store = SQLiteVectorStore(cfg.vector_store.path)
    with pytest.raises(ValueError):
        store.search(np.ones(8, dtype=np.float32), 3, "hashing-v1")


class _RenamedEmbedder(HashingEmbedder):
    version = "hashing-v1-test"
