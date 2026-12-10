"""Command-line interface: `pipeline seed | run | validate | serve | search | ask`."""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Annotated

import typer

from aidp.config import PipelineConfig, load_config

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="AI-ready data pipeline: ingest, validate, embed and query financial data.",
)

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", help="Pipeline YAML config.")]
RawOpt = Annotated[Path | None, typer.Option(help="Override raw input directory.")]
ArtOpt = Annotated[Path | None, typer.Option(help="Override artifacts/output directory.")]
AsOfOpt = Annotated[
    str | None, typer.Option(help="Reference date (YYYY-MM-DD) for freshness rules.")
]


def _load(config: Path, raw_dir: Path | None, artifacts_dir: Path | None) -> PipelineConfig:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    return load_config(config).with_dirs(raw_dir, artifacts_dir)


def _as_of(value: str | None) -> date | None:
    return datetime.strptime(value, "%Y-%m-%d").date() if value else None


def _summarise(result) -> None:  # type: ignore[no-untyped-def]
    s = result.report["summary"]
    typer.echo(f"run_id:            {result.run_id}")
    typer.echo(f"status:            {result.status}")
    typer.echo(
        f"rows in/out/quar.: {result.rows_in} / {result.rows_out} / {result.rows_quarantined}"
    )
    typer.echo(f"rules failed:      {s['rules_failed']} of {s['rules_evaluated']}")
    if s["critical_failures"]:
        typer.echo(f"critical failures: {', '.join(s['critical_failures'])}")
    if result.mode == "run":
        typer.echo(f"chunks indexed:    {result.chunks_indexed}")
    typer.echo(f"report:            {result.run_dir / 'quality_report.md'}")


@app.command()
def seed(
    out_dir: Annotated[Path, typer.Option(help="Where to write the synthetic raw data.")] = Path(
        "data/raw"
    ),
    end_date: AsOfOpt = None,
    random_seed: Annotated[int, typer.Option(help="RNG seed.")] = 42,
) -> None:
    """Generate the synthetic sample dataset (CSV, Excel, Parquet and text documents)."""
    from aidp.sample_data import generate

    counts = generate(out_dir, end=_as_of(end_date), seed=random_seed)
    typer.echo(json.dumps({"out_dir": str(out_dir), **counts}, indent=2))


@app.command()
def run(
    config: ConfigOpt = Path("config/pipeline.yaml"),
    raw_dir: RawOpt = None,
    artifacts_dir: ArtOpt = None,
    as_of: AsOfOpt = None,
) -> None:
    """Full pipeline: ingest, transform, validate, quarantine, chunk, embed and index."""
    from aidp.pipeline import run_pipeline

    result = run_pipeline(_load(config, raw_dir, artifacts_dir), mode="run", as_of=_as_of(as_of))
    _summarise(result)
    raise typer.Exit(code=0 if result.ok else 1)


@app.command()
def validate(
    config: ConfigOpt = Path("config/pipeline.yaml"),
    raw_dir: RawOpt = None,
    artifacts_dir: ArtOpt = None,
    as_of: AsOfOpt = None,
) -> None:
    """Data-quality checks only. Exit code 1 when a critical rule is breached."""
    from aidp.pipeline import run_pipeline

    result = run_pipeline(
        _load(config, raw_dir, artifacts_dir), mode="validate", as_of=_as_of(as_of)
    )
    _summarise(result)
    raise typer.Exit(code=0 if result.ok else 1)


@app.command()
def serve(
    config: ConfigOpt = Path("config/pipeline.yaml"),
    artifacts_dir: ArtOpt = None,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> None:
    """Start the FastAPI service."""
    import uvicorn

    from aidp.api import create_app

    uvicorn.run(create_app(_load(config, None, artifacts_dir)), host=host, port=port)


@app.command()
def search(
    query: str,
    config: ConfigOpt = Path("config/pipeline.yaml"),
    artifacts_dir: ArtOpt = None,
    k: Annotated[int, typer.Option("--k", "-k", help="Results to return.")] = 5,
    ticker: str | None = None,
    doc_type: str | None = None,
) -> None:
    """Semantic search from the terminal."""
    rag = _rag(_load(config, None, artifacts_dir))
    from aidp.vectorstore import SearchFilters

    for hit in rag.search(query, k, SearchFilters(ticker=ticker, doc_type=doc_type)):
        m = hit.metadata
        typer.echo(f"{hit.score:.3f}  {m.get('ticker')}  {m.get('doc_type')}  {m.get('title')}")
        typer.echo(f"       {hit.text[:160]}...")


@app.command()
def ask(
    question: str,
    config: ConfigOpt = Path("config/pipeline.yaml"),
    artifacts_dir: ArtOpt = None,
    k: Annotated[int, typer.Option("--k", "-k", help="Chunks to retrieve.")] = 4,
    ticker: str | None = None,
) -> None:
    """Ask a question; answers are grounded in retrieved chunks with [n] citations."""
    from aidp.vectorstore import SearchFilters

    answer = _rag(_load(config, None, artifacts_dir)).ask(question, k, SearchFilters(ticker=ticker))
    typer.echo(answer.answer)
    for c in answer.citations:
        typer.echo(
            f"  [{c['n']}] {c['ticker']} {c['doc_type']} - {c['title']} (score {c['score']})"
        )


def _rag(cfg: PipelineConfig):  # type: ignore[no-untyped-def]
    from aidp.embeddings import build_embedder
    from aidp.rag import RAGService, build_answerer
    from aidp.vectorstore import build_vector_store

    embedder = build_embedder(cfg.embedding)
    return RAGService(
        embedder, build_vector_store(cfg.vector_store, embedder.dim), build_answerer(cfg.llm)
    )


if __name__ == "__main__":
    app()
