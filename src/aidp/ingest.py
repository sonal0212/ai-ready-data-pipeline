"""Ingestion: read raw tabular files and text documents into DataFrames, with file fingerprints."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from aidp.config import DatasetSpec

TABLE_READERS = {".csv", ".xlsx", ".xls", ".parquet", ".pq"}
_FILENAME_META = re.compile(
    r"^(?P<ticker>[A-Za-z]{1,6})_(?P<doc_type>[a-z_]+?)_(?P<date>\d{4}-\d{2}-\d{2})$"
)


@dataclass(frozen=True)
class SourceFile:
    dataset: str
    path: str
    sha256: str
    size_bytes: int
    rows: int


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def read_table(path: Path, sheet: str | None = None) -> pd.DataFrame:
    """Read CSV / Excel / Parquet as strings-or-native; typing happens later in transform."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=True)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet or 0)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported table format: {path.name}")


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Split a simple `---` delimited `key: value` header from the document body."""
    lines = text.lstrip("﻿").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    meta: dict[str, str] = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            return meta, "\n".join(lines[i + 1 :])
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip().lower()] = value.strip().strip('"').strip("'")
    return {}, text  # unterminated header: treat everything as body


def read_pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - optional extra
        raise RuntimeError("PDF ingestion needs the 'pdf' extra: pip install '.[pdf]'") from exc
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def read_documents(directory: Path, patterns: list[str]) -> pd.DataFrame:
    """Load text documents; metadata comes from front matter, falling back to the file name."""
    files = sorted({p for pattern in patterns for p in directory.glob(pattern) if p.is_file()})
    records = []
    for path in files:
        raw = (
            read_pdf_text(path)
            if path.suffix.lower() == ".pdf"
            else path.read_text(encoding="utf-8")
        )
        meta, body = parse_front_matter(raw)
        name_meta = _FILENAME_META.match(path.stem)
        fallback = name_meta.groupdict() if name_meta else {}
        records.append(
            {
                "doc_id": path.stem,
                "source_path": path.name,
                "ticker": meta.get("ticker") or fallback.get("ticker"),
                "company_name": meta.get("company"),
                "doc_type": meta.get("doc_type") or fallback.get("doc_type"),
                "date": meta.get("date") or fallback.get("date"),
                "title": meta.get("title") or path.stem.replace("_", " "),
                "text": body,
            }
        )
    columns = [
        "doc_id",
        "source_path",
        "ticker",
        "company_name",
        "doc_type",
        "date",
        "title",
        "text",
    ]
    return pd.DataFrame.from_records(records, columns=columns)


def ingest_dataset(
    name: str, spec: DatasetSpec, raw_dir: Path
) -> tuple[pd.DataFrame, list[SourceFile]]:
    """Read one configured dataset and fingerprint every file that contributed to it."""
    location = raw_dir / spec.source.path
    if not location.exists():
        raise FileNotFoundError(f"Source for dataset '{name}' not found: {location}")

    if spec.source.kind == "documents":
        df = read_documents(location, spec.source.patterns)
        sources = [
            SourceFile(
                name,
                row.source_path,
                file_sha256(location / row.source_path),
                (location / row.source_path).stat().st_size,
                1,
            )
            for row in df.itertuples()
        ]
        return df, sources

    df = read_table(location, spec.source.sheet)
    source = SourceFile(
        name, location.name, file_sha256(location), location.stat().st_size, len(df)
    )
    return df, [source]
