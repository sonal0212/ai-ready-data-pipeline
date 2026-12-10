"""Run metadata and lineage, persisted in SQLite.

Every pipeline run records what went in (source files + content hashes), what happened
(row counts per stage, every rule result) and what came out (chunks indexed with which
embedding model/version). That is enough to answer "which inputs and which model produced
this vector?" and to diff two runs.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aidp.ingest import SourceFile
from aidp.quality import RuleResult
from aidp.transform import TransformStats

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, mode TEXT NOT NULL, status TEXT NOT NULL,
    started_at TEXT NOT NULL, finished_at TEXT, config_hash TEXT,
    embedding_provider TEXT, embedding_version TEXT, embedding_dim INTEGER, chunking TEXT,
    rows_in INTEGER, rows_out INTEGER, rows_quarantined INTEGER, chunks_indexed INTEGER,
    report_path TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS run_sources (
    run_id TEXT NOT NULL REFERENCES runs(run_id), dataset TEXT, path TEXT, sha256 TEXT,
    size_bytes INTEGER, rows INTEGER);
CREATE TABLE IF NOT EXISTS run_datasets (
    run_id TEXT NOT NULL REFERENCES runs(run_id), dataset TEXT, rows_in INTEGER,
    exact_duplicates_dropped INTEGER, coercion_failures TEXT, entity_matches TEXT,
    rows_out INTEGER, rows_quarantined INTEGER);
CREATE TABLE IF NOT EXISTS rule_results (
    run_id TEXT NOT NULL REFERENCES runs(run_id), dataset TEXT, rule TEXT, type TEXT,
    severity TEXT, column_name TEXT, total_rows INTEGER, failed_rows INTEGER,
    failure_rate REAL, max_failure_rate REAL, passed INTEGER, message TEXT);
"""


def utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class MetadataStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        try:
            with con:
                yield con
        finally:
            con.close()

    # -- writes ---------------------------------------------------------------------------
    def start_run(
        self,
        run_id: str,
        mode: str,
        config_hash: str,
        embedding: dict[str, Any],
        chunking: dict[str, Any],
    ) -> None:
        with self._connect() as con:
            con.execute(
                "INSERT INTO runs (run_id, mode, status, started_at, config_hash,"
                " embedding_provider, embedding_version, embedding_dim, chunking)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    mode,
                    "running",
                    utcnow(),
                    config_hash,
                    embedding.get("provider"),
                    embedding.get("version"),
                    embedding.get("dim"),
                    json.dumps(chunking),
                ),
            )

    def record_sources(self, run_id: str, sources: list[SourceFile]) -> None:
        with self._connect() as con:
            con.executemany(
                "INSERT INTO run_sources VALUES (?,?,?,?,?,?)",
                [(run_id, s.dataset, s.path, s.sha256, s.size_bytes, s.rows) for s in sources],
            )

    def record_dataset(
        self, run_id: str, dataset: str, stats: TransformStats, rows_out: int, rows_quarantined: int
    ) -> None:
        with self._connect() as con:
            con.execute(
                "INSERT INTO run_datasets VALUES (?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    dataset,
                    stats.rows_in,
                    stats.exact_duplicates_dropped,
                    json.dumps(stats.coercion_failures),
                    json.dumps(stats.entity_matches),
                    rows_out,
                    rows_quarantined,
                ),
            )

    def record_rules(self, run_id: str, results: list[RuleResult]) -> None:
        with self._connect() as con:
            con.executemany(
                "INSERT INTO rule_results VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        run_id,
                        r.dataset,
                        r.rule,
                        r.type,
                        r.severity,
                        r.column,
                        r.total_rows,
                        r.failed_rows,
                        r.failure_rate,
                        r.max_failure_rate,
                        int(r.passed),
                        r.message,
                    )
                    for r in results
                ],
            )

    def finish_run(
        self,
        run_id: str,
        status: str,
        *,
        rows_in: int = 0,
        rows_out: int = 0,
        rows_quarantined: int = 0,
        chunks_indexed: int = 0,
        report_path: str | None = None,
        error: str | None = None,
    ) -> None:
        with self._connect() as con:
            con.execute(
                "UPDATE runs SET status=?, finished_at=?, rows_in=?, rows_out=?,"
                " rows_quarantined=?, chunks_indexed=?, report_path=?, error=? WHERE run_id=?",
                (
                    status,
                    utcnow(),
                    rows_in,
                    rows_out,
                    rows_quarantined,
                    chunks_indexed,
                    report_path,
                    error,
                    run_id,
                ),
            )

    # -- reads ----------------------------------------------------------------------------
    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT * FROM runs ORDER BY started_at DESC, rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._run_dict(r) for r in rows]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as con:
            row = con.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            sources = con.execute(
                "SELECT dataset, path, sha256, size_bytes, rows FROM run_sources WHERE run_id = ?",
                (run_id,),
            ).fetchall()
            datasets = con.execute(
                "SELECT * FROM run_datasets WHERE run_id = ?", (run_id,)
            ).fetchall()
        run = self._run_dict(row)
        run["sources"] = [dict(s) for s in sources]
        run["datasets"] = [
            {
                **{k: v for k, v in dict(d).items() if k != "run_id"},
                "coercion_failures": json.loads(d["coercion_failures"] or "{}"),
                "entity_matches": json.loads(d["entity_matches"] or "{}"),
            }
            for d in datasets
        ]
        return run

    def get_rule_results(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT * FROM rule_results WHERE run_id = ? ORDER BY rowid", (run_id,)
            ).fetchall()
        return [
            {**{k: v for k, v in dict(r).items() if k != "run_id"}, "passed": bool(r["passed"])}
            for r in rows
        ]

    def last_run(self, mode: str | None = None) -> dict[str, Any] | None:
        runs = [r for r in self.list_runs(limit=50) if mode is None or r["mode"] == mode]
        return runs[0] if runs else None

    @staticmethod
    def _run_dict(row: sqlite3.Row) -> dict[str, Any]:
        out = dict(row)
        out["chunking"] = json.loads(out["chunking"]) if out.get("chunking") else None
        return out
