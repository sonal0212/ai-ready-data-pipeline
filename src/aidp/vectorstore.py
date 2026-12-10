"""Pluggable vector stores: local SQLite + NumPy cosine (default) and Postgres/pgvector."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel

from aidp.config import VectorStoreSpec


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: np.ndarray | None = None


@dataclass
class SearchHit:
    chunk_id: str
    doc_id: str
    score: float
    text: str
    metadata: dict[str, Any]


class SearchFilters(BaseModel):
    company_id: str | None = None
    ticker: str | None = None
    sector: str | None = None
    doc_type: str | None = None
    date_from: date | None = None
    date_to: date | None = None

    def clauses(self, placeholder: str = "?") -> tuple[list[str], list[Any]]:
        where: list[str] = []
        params: list[Any] = []
        for col in ("company_id", "ticker", "sector", "doc_type"):
            value = getattr(self, col)
            if value:
                where.append(f"{col} = {placeholder}")
                params.append(value.upper() if col in {"company_id", "ticker"} else value)
        if self.date_from:
            where.append(f"doc_date >= {placeholder}")
            params.append(self.date_from.isoformat())
        if self.date_to:
            where.append(f"doc_date <= {placeholder}")
            params.append(self.date_to.isoformat())
        return where, params


class VectorStore(Protocol):
    def replace_documents(
        self, records: list[ChunkRecord], model_version: str, run_id: str
    ) -> int: ...
    def search(
        self, vector: np.ndarray, k: int, model_version: str, filters: SearchFilters | None = None
    ) -> list[SearchHit]: ...
    def count(self) -> int: ...
    def model_versions(self) -> set[str]: ...
    def clear(self) -> None: ...


def _row_values(rec: ChunkRecord) -> tuple[Any, ...]:
    m = rec.metadata
    return (
        rec.chunk_id,
        rec.doc_id,
        rec.chunk_index,
        rec.text,
        m.get("company_id"),
        m.get("ticker"),
        m.get("sector"),
        m.get("doc_type"),
        m.get("date"),
        json.dumps(m, default=str),
    )


class SQLiteVectorStore:
    """Vectors stored as float32 blobs; exact cosine search in NumPy.

    Exact search over a few hundred thousand 512-d vectors is well under a second, which
    keeps this backend honest for local development and CI. Swap to pgvector (or an ANN
    index) when the corpus outgrows memory.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, chunk_index INTEGER,
                    text TEXT NOT NULL, company_id TEXT, ticker TEXT, sector TEXT, doc_type TEXT,
                    doc_date TEXT, metadata TEXT, embedding BLOB NOT NULL, dim INTEGER,
                    model_version TEXT NOT NULL, run_id TEXT);
                CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(doc_id);
                CREATE INDEX IF NOT EXISTS ix_chunks_company ON chunks(company_id, doc_type);
                """
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path)
        try:
            with con:  # commit on success, rollback on error
                yield con
        finally:
            con.close()

    def replace_documents(self, records: list[ChunkRecord], model_version: str, run_id: str) -> int:
        doc_ids = sorted({r.doc_id for r in records})
        with self._connect() as con:
            con.executemany("DELETE FROM chunks WHERE doc_id = ?", [(d,) for d in doc_ids])
            con.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        *_row_values(r),
                        np.asarray(r.embedding, dtype=np.float32).tobytes(),
                        len(r.embedding),
                        model_version,
                        run_id,
                    )
                    for r in records
                ],
            )
        return len(records)

    def search(
        self, vector: np.ndarray, k: int, model_version: str, filters: SearchFilters | None = None
    ) -> list[SearchHit]:
        where, params = (filters or SearchFilters()).clauses()
        where.insert(0, "model_version = ?")
        params.insert(0, model_version)
        sql = (
            "SELECT chunk_id, doc_id, text, metadata, embedding FROM chunks WHERE "
            + " AND ".join(where)
        )
        with self._connect() as con:
            rows = con.execute(sql, params).fetchall()
        if not rows:
            return []
        matrix = np.vstack([np.frombuffer(r[4], dtype=np.float32) for r in rows])
        query = np.asarray(vector, dtype=np.float32).ravel()
        if matrix.shape[1] != query.shape[0]:
            raise ValueError(f"query dim {query.shape[0]} != index dim {matrix.shape[1]}")
        scores = matrix @ query
        top = np.argsort(-scores, kind="stable")[:k]
        return [
            SearchHit(rows[i][0], rows[i][1], float(scores[i]), rows[i][2], json.loads(rows[i][3]))
            for i in top
        ]

    def count(self) -> int:
        with self._connect() as con:
            return int(con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def model_versions(self) -> set[str]:
        with self._connect() as con:
            return {r[0] for r in con.execute("SELECT DISTINCT model_version FROM chunks")}

    def clear(self) -> None:
        with self._connect() as con:
            con.execute("DELETE FROM chunks")


class PgVectorStore:  # pragma: no cover - exercised via docker-compose, not in offline CI
    """Postgres + pgvector backend.

    Install with `pip install '.[pgvector]'` and start the database with
    `docker compose --profile pgvector up`.
    """

    def __init__(self, dsn: str, dim: int) -> None:
        import psycopg

        self._psycopg = psycopg
        self.dsn = dsn
        with psycopg.connect(dsn, autocommit=True) as con:
            con.execute("CREATE EXTENSION IF NOT EXISTS vector")
            con.execute(
                f"""CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, chunk_index INTEGER,
                    text TEXT NOT NULL, company_id TEXT, ticker TEXT, sector TEXT, doc_type TEXT,
                    doc_date DATE, metadata JSONB, embedding vector({dim}) NOT NULL,
                    model_version TEXT NOT NULL, run_id TEXT)"""
            )
            con.execute("CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(doc_id)")

    @staticmethod
    def _vec(v: np.ndarray) -> str:
        return "[" + ",".join(f"{x:.7f}" for x in np.asarray(v).ravel()) + "]"

    def replace_documents(self, records: list[ChunkRecord], model_version: str, run_id: str) -> int:
        with self._psycopg.connect(self.dsn) as con:
            con.execute(
                "DELETE FROM chunks WHERE doc_id = ANY(%s)", (sorted({r.doc_id for r in records}),)
            )
            with con.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector,%s,%s)",
                    [
                        (*_row_values(r), self._vec(r.embedding), model_version, run_id)
                        for r in records
                    ],
                )
        return len(records)

    def search(
        self, vector: np.ndarray, k: int, model_version: str, filters: SearchFilters | None = None
    ) -> list[SearchHit]:
        where, params = (filters or SearchFilters()).clauses("%s")
        where.insert(0, "model_version = %s")
        params.insert(0, model_version)
        sql = (
            "SELECT chunk_id, doc_id, text, metadata, 1 - (embedding <=> %s::vector) AS score "
            f"FROM chunks WHERE {' AND '.join(where)} ORDER BY embedding <=> %s::vector LIMIT %s"
        )
        vec = self._vec(vector)
        with self._psycopg.connect(self.dsn) as con:
            rows = con.execute(sql, [vec, *params, vec, k]).fetchall()
        return [SearchHit(r[0], r[1], float(r[4]), r[2], r[3]) for r in rows]

    def count(self) -> int:
        with self._psycopg.connect(self.dsn) as con:
            return int(con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def model_versions(self) -> set[str]:
        with self._psycopg.connect(self.dsn) as con:
            return {r[0] for r in con.execute("SELECT DISTINCT model_version FROM chunks")}

    def clear(self) -> None:
        with self._psycopg.connect(self.dsn) as con:
            con.execute("DELETE FROM chunks")


def build_vector_store(spec: VectorStoreSpec, dim: int) -> VectorStore:
    if spec.provider == "sqlite":
        return SQLiteVectorStore(spec.path)
    if spec.provider == "pgvector":
        if not spec.dsn:
            raise ValueError("vector_store.dsn is required for pgvector")
        return PgVectorStore(spec.dsn, dim)
    raise ValueError(f"Unknown vector store: {spec.provider}")
