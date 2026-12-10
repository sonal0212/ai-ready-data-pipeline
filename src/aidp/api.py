"""FastAPI service: semantic search, RAG, run lineage, quality reports, health and metrics."""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from aidp import __version__
from aidp.config import PipelineConfig, load_config
from aidp.embeddings import build_embedder
from aidp.lineage import MetadataStore
from aidp.rag import RAGService, build_answerer
from aidp.vectorstore import SearchFilters, build_vector_store


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(5, ge=1, le=50)
    filters: SearchFilters = Field(default_factory=SearchFilters)


class SearchResult(BaseModel):
    chunk_id: str
    doc_id: str
    score: float
    text: str
    metadata: dict[str, Any]


class SearchResponse(BaseModel):
    query: str
    embedding_model: str
    results: list[SearchResult]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(4, ge=1, le=20)
    filters: SearchFilters = Field(default_factory=SearchFilters)


class AskResponse(BaseModel):
    question: str
    answer: str
    answerer: str
    citations: list[dict[str, Any]]


class Metrics:
    """Minimal Prometheus text-format metrics without an extra dependency."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: dict[tuple[str, str, int], int] = defaultdict(int)
        self.latency_sum: dict[str, float] = defaultdict(float)
        self.latency_count: dict[str, int] = defaultdict(int)

    def observe(self, method: str, path: str, status: int, seconds: float) -> None:
        with self._lock:
            self.requests[(method, path, status)] += 1
            self.latency_sum[path] += seconds
            self.latency_count[path] += 1

    def render(self, gauges: dict[str, float]) -> str:
        lines = ["# TYPE aidp_http_requests_total counter"]
        with self._lock:
            for (method, path, status), n in sorted(self.requests.items()):
                lines.append(
                    f'aidp_http_requests_total{{method="{method}",path="{path}",'
                    f'status="{status}"}} {n}'
                )
            lines.append("# TYPE aidp_http_request_duration_seconds summary")
            for path in sorted(self.latency_count):
                lines.append(
                    f'aidp_http_request_duration_seconds_sum{{path="{path}"}} '
                    f"{self.latency_sum[path]:.6f}"
                )
                lines.append(
                    f'aidp_http_request_duration_seconds_count{{path="{path}"}} '
                    f"{self.latency_count[path]}"
                )
        for name, value in gauges.items():
            lines += [f"# TYPE {name} gauge", f"{name} {value}"]
        return "\n".join(lines) + "\n"


def create_app(cfg: PipelineConfig | None = None) -> FastAPI:
    cfg = cfg or load_config(os.getenv("AIDP_CONFIG", "config/pipeline.yaml"))
    embedder = build_embedder(cfg.embedding)
    store = build_vector_store(cfg.vector_store, embedder.dim)
    meta = MetadataStore(cfg.metadata_db)
    rag = RAGService(embedder, store, build_answerer(cfg.llm))
    metrics = Metrics()

    app = FastAPI(
        title="AI-ready data pipeline",
        version=__version__,
        description="Semantic search and RAG over validated, embedded financial data.",
    )

    @app.middleware("http")
    async def record_metrics(request: Request, call_next):  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        metrics.observe(request.method, path, response.status_code, time.perf_counter() - start)
        return response

    @app.get("/health")
    def health() -> dict[str, Any]:
        last = meta.last_run(mode="run")
        return {
            "status": "ok",
            "version": __version__,
            "embedding_model": embedder.version,
            "vector_count": store.count(),
            "last_run": {k: last[k] for k in ("run_id", "status", "finished_at")} if last else None,
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> str:
        last = meta.last_run(mode="run")
        gauges = {
            "aidp_vector_count": float(store.count()),
            "aidp_last_run_success": 1.0 if last and last["status"] == "success" else 0.0,
            "aidp_last_run_rows_quarantined": float(last["rows_quarantined"] or 0) if last else 0.0,
            "aidp_last_run_chunks_indexed": float(last["chunks_indexed"] or 0) if last else 0.0,
        }
        return metrics.render(gauges)

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest) -> SearchResponse:
        hits = rag.search(req.query, req.k, req.filters)
        return SearchResponse(
            query=req.query,
            embedding_model=embedder.version,
            results=[
                SearchResult(
                    chunk_id=h.chunk_id,
                    doc_id=h.doc_id,
                    score=round(h.score, 4),
                    text=h.text,
                    metadata=h.metadata,
                )
                for h in hits
            ],
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest) -> AskResponse:
        result = rag.ask(req.question, req.k, req.filters)
        return AskResponse(
            question=result.question,
            answer=result.answer,
            answerer=result.answerer,
            citations=result.citations,
        )

    @app.get("/runs")
    def list_runs(limit: int = 20) -> list[dict[str, Any]]:
        return meta.list_runs(limit=max(1, min(limit, 200)))

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        run = meta.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"run '{run_id}' not found")
        return run

    @app.get("/quality/{run_id}")
    def quality(run_id: str) -> dict[str, Any]:
        run = meta.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"run '{run_id}' not found")
        rules = meta.get_rule_results(run_id)
        return {
            "run_id": run_id,
            "status": run["status"],
            "rules_evaluated": len(rules),
            "rules_failed": sum(not r["passed"] for r in rules),
            "datasets": run["datasets"],
            "rules": rules,
        }

    return app
