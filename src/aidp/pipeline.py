"""Orchestration: ingest -> transform -> validate -> quarantine -> chunk -> embed -> index."""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from aidp.config import PipelineConfig
from aidp.embeddings import Embedder, build_embedder
from aidp.ingest import SourceFile, ingest_dataset
from aidp.lineage import MetadataStore, utcnow
from aidp.quality import DatasetQuality, load_rules, validate_dataset
from aidp.report import build_report, write_report
from aidp.text import chunk_text
from aidp.transform import EntityResolver, TransformStats, transform_dataset
from aidp.vectorstore import ChunkRecord, build_vector_store

log = logging.getLogger("aidp.pipeline")

MASTER_DATASET = "companies"


@dataclass
class RunResult:
    run_id: str
    mode: str
    status: str
    report: dict[str, Any]
    run_dir: Path
    rows_in: int = 0
    rows_out: int = 0
    rows_quarantined: int = 0
    chunks_indexed: int = 0
    curated: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "success"


@dataclass
class ProcessedDataset:
    stats: TransformStats
    quality: DatasetQuality
    sources: list[SourceFile]


def new_run_id() -> str:
    return f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"


def process_datasets(cfg: PipelineConfig, as_of: date | None = None) -> dict[str, ProcessedDataset]:
    """Ingest, transform and validate every configured dataset in order.

    The company master is validated first; only its *clean* rows feed entity resolution and
    referential-integrity checks for the downstream datasets.
    """
    rules = load_rules(cfg.quality_rules)
    names = sorted(cfg.datasets, key=lambda n: n != MASTER_DATASET)  # master first, rest in order
    resolver: EntityResolver | None = None
    clean: dict[str, pd.DataFrame] = {}
    out: dict[str, ProcessedDataset] = {}
    for name in names:
        spec = cfg.datasets[name]
        raw, sources = ingest_dataset(name, spec, cfg.raw_dir)
        df, stats = transform_dataset(raw, spec, resolver, cfg.text_cleaning)
        dq = validate_dataset(name, df, rules.for_dataset(name), refs=clean, as_of=as_of)
        clean[name] = dq.clean
        if name == MASTER_DATASET:
            resolver = EntityResolver(dq.clean)
        out[name] = ProcessedDataset(stats, dq, sources)
        log.info(
            "%s: %d in, %d out, %d quarantined",
            name,
            stats.rows_in,
            len(dq.clean),
            len(dq.quarantine),
        )
    return out


# -- chunk construction -------------------------------------------------------------------


def _fmt_date(value: Any) -> str | None:
    return None if value is None or pd.isna(value) else pd.Timestamp(value).date().isoformat()


def fundamentals_to_documents(fundamentals: pd.DataFrame, companies: pd.DataFrame) -> pd.DataFrame:
    """Serialise structured fundamentals into one narrative document per company.

    Turning rows into sentences lets the same retriever answer numeric questions
    ("what was X's revenue in Q2?") alongside unstructured filings.
    """
    if fundamentals.empty:
        return pd.DataFrame(columns=["doc_id", "company_id", "doc_type", "date", "title", "text"])
    names = companies.set_index("company_id")["name"].to_dict()
    docs = []
    for cid, group in fundamentals.sort_values(["fiscal_year", "fiscal_quarter"]).groupby(
        "company_id"
    ):
        name = names.get(cid, cid)
        sentences = []
        for r in group.itertuples():
            eps = f"diluted EPS of {r.eps:.2f}" if pd.notna(r.eps) else "EPS was not reported"
            sentences.append(
                f"In Q{r.fiscal_quarter} FY{r.fiscal_year}, {name} reported revenue of "
                f"{r.currency} {r.revenue:,.1f} million, net income of {r.currency} "
                f"{r.net_income:,.1f} million and {eps}."
            )
        docs.append(
            {
                "doc_id": f"fundamentals-{cid}",
                "company_id": cid,
                "doc_type": "fundamentals_summary",
                "date": None,
                "title": f"{name} quarterly fundamentals",
                "text": " ".join(sentences),
            }
        )
    return pd.DataFrame(docs)


def build_chunks(
    docs: pd.DataFrame, companies: pd.DataFrame, cfg: PipelineConfig, run_id: str
) -> list[ChunkRecord]:
    """Chunk documents and attach the metadata used for filtering, citation and lineage."""
    master = companies.set_index("company_id")
    records: list[ChunkRecord] = []
    ch = cfg.chunking
    for doc in docs.to_dict("records"):
        cid = doc["company_id"]
        company = master.loc[cid] if cid in master.index else None
        meta_base = {
            "company_id": cid,
            "ticker": company["ticker"] if company is not None else doc.get("ticker"),
            "company_name": company["name"] if company is not None else doc.get("company_name"),
            "sector": company["sector"] if company is not None else None,
            "doc_type": doc["doc_type"],
            "date": _fmt_date(doc.get("date")),
            "title": doc.get("title"),
            "source_path": doc.get("source_path"),
            "run_id": run_id,
        }
        for i, text in enumerate(chunk_text(doc["text"], ch.chunk_size, ch.overlap, ch.min_words)):
            chunk_id = hashlib.sha1(f"{doc['doc_id']}:{i}:{text}".encode()).hexdigest()[:16]
            meta = {**meta_base, "chunk_index": i, "n_words": len(text.split())}
            records.append(ChunkRecord(chunk_id, doc["doc_id"], i, text, meta))
    return records


def embedding_text(record: ChunkRecord) -> str:
    """Contextual header + chunk: short chunks lose who/what they are about without it."""
    m = record.metadata
    header = " | ".join(
        str(v)
        for v in (
            m.get("company_name"),
            m.get("ticker"),
            m.get("sector"),
            str(m.get("doc_type", "")).replace("_", " "),
            m.get("title"),
        )
        if v
    )
    return f"{header}\n{record.text}"


def index_chunks(
    records: list[ChunkRecord], embedder: Embedder, cfg: PipelineConfig, run_id: str
) -> int:
    store = build_vector_store(cfg.vector_store, embedder.dim)
    stale = store.model_versions() - {embedder.version}
    if stale:
        # vectors from different models are not comparable: rebuild instead of mixing
        log.warning("embedding model changed (%s -> %s); rebuilding index", stale, embedder.version)
        store.clear()
    if not records:
        return 0
    vectors = embedder.embed([embedding_text(r) for r in records])
    for rec, vec in zip(records, vectors, strict=True):
        rec.embedding = vec
    return store.replace_documents(records, embedder.version, run_id)


# -- entry point --------------------------------------------------------------------------


def run_pipeline(
    cfg: PipelineConfig,
    mode: str = "run",
    as_of: date | None = None,
    run_id: str | None = None,
    embedder: Embedder | None = None,
) -> RunResult:
    """Execute the pipeline. ``mode='validate'`` stops after the quality report."""
    run_id = run_id or new_run_id()
    run_dir = cfg.artifacts_dir / "runs" / run_id
    meta = MetadataStore(cfg.metadata_db)
    if mode == "run" and embedder is None:
        embedder = build_embedder(cfg.embedding)
    emb_info = (
        {"provider": embedder.name, "version": embedder.version, "dim": embedder.dim}
        if embedder
        else {}
    )
    meta.start_run(run_id, mode, cfg.fingerprint(), emb_info, cfg.chunking.model_dump())

    try:
        processed = process_datasets(cfg, as_of)
        qualities = {n: p.quality for n, p in processed.items()}
        meta.record_sources(run_id, [s for p in processed.values() for s in p.sources])
        for name, p in processed.items():
            meta.record_dataset(
                run_id, name, p.stats, len(p.quality.clean), len(p.quality.quarantine)
            )
            meta.record_rules(run_id, p.quality.results)

        for name, dq in qualities.items():
            if not dq.quarantine.empty:
                qdir = run_dir / "quarantine"
                qdir.mkdir(parents=True, exist_ok=True)
                dq.quarantine.to_parquet(qdir / f"{name}.parquet", index=False)

        critical = [r for dq in qualities.values() for r in dq.critical_failures]
        status = "failed_quality" if critical else "success"
        rows_in = {n: p.stats.rows_in for n, p in processed.items()}
        dupes = {n: p.stats.exact_duplicates_dropped for n, p in processed.items()}
        report = build_report(run_id, status, utcnow(), qualities, rows_in, dupes)
        paths = write_report(report, run_dir)

        result = RunResult(
            run_id,
            mode,
            status,
            report,
            run_dir,
            rows_in=sum(rows_in.values()),
            rows_out=sum(len(dq.clean) for dq in qualities.values()),
            rows_quarantined=sum(len(dq.quarantine) for dq in qualities.values()),
            curated={n: dq.clean for n, dq in qualities.items()},
        )

        if mode == "run" and status == "success":
            assert embedder is not None
            curated_dir = cfg.artifacts_dir / "curated"
            curated_dir.mkdir(parents=True, exist_ok=True)
            for name, df in result.curated.items():
                df.to_parquet(curated_dir / f"{name}.parquet", index=False)
            companies = result.curated[MASTER_DATASET]
            docs = pd.concat(
                [
                    result.curated.get("documents", pd.DataFrame()),
                    fundamentals_to_documents(
                        result.curated.get("fundamentals", pd.DataFrame()), companies
                    ),
                ],
                ignore_index=True,
            )
            records = build_chunks(docs, companies, cfg, run_id)
            result.chunks_indexed = index_chunks(records, embedder, cfg, run_id)
        elif critical:
            log.error(
                "quality gate failed: %s", ", ".join(f"{r.dataset}.{r.rule}" for r in critical)
            )

        meta.finish_run(
            run_id,
            status,
            rows_in=result.rows_in,
            rows_out=result.rows_out,
            rows_quarantined=result.rows_quarantined,
            chunks_indexed=result.chunks_indexed,
            report_path=str(paths["json"]),
        )
        (run_dir / "run.json").write_text(
            json.dumps(meta.get_run(run_id), indent=2, default=str), encoding="utf-8"
        )
        return result
    except Exception as exc:
        meta.finish_run(run_id, "error", error=f"{type(exc).__name__}: {exc}")
        raise
