from __future__ import annotations

from pathlib import Path

import pandas as pd

from aidp.config import ColumnSpec, DatasetSpec, SourceSpec
from aidp.ingest import file_sha256, ingest_dataset, parse_front_matter, read_documents, read_table
from aidp.transform import (
    EntityResolver,
    coerce_types,
    drop_exact_duplicates,
    normalize_company_name,
    normalize_schema,
    snake_case,
)


def test_reads_all_three_table_formats(raw_dir: Path) -> None:
    companies = read_table(raw_dir / "companies.csv")
    prices = read_table(raw_dir / "prices.parquet")
    fundamentals = read_table(raw_dir / "fundamentals.xlsx", sheet="fundamentals")
    assert {"Company ID", "Symbol", "LEI"} <= set(companies.columns)
    assert {"Trade Date", "Close Price"} <= set(prices.columns)
    assert {"Revenue (USD m)", "Diluted EPS"} <= set(fundamentals.columns)
    assert len(companies) == 14 and len(prices) > 3000 and len(fundamentals) == 98


def test_documents_front_matter_and_filename_fallback(raw_dir: Path, tmp_path: Path) -> None:
    docs = read_documents(raw_dir / "documents", ["*.md", "*.txt"])
    assert len(docs) == 27
    call = docs[docs.doc_id.str.startswith("HLXB_earnings_call_2")].iloc[0]
    assert call.ticker == "HLXB" and call.doc_type == "earnings_call" and call.date

    (tmp_path / "ABCD_press_release_2026-01-15.txt").write_text("No header here.", encoding="utf-8")
    fallback = read_documents(tmp_path, ["*.txt"]).iloc[0]
    assert (fallback.ticker, fallback.doc_type, fallback.date) == (
        "ABCD",
        "press_release",
        "2026-01-15",
    )


def test_parse_front_matter_without_header_returns_body() -> None:
    meta, body = parse_front_matter("just text")
    assert meta == {} and body == "just text"


def test_file_hash_is_stable(raw_dir: Path) -> None:
    path = raw_dir / "companies.csv"
    assert file_sha256(path) == file_sha256(path)
    assert len(file_sha256(path)) == 64


def test_ingest_dataset_records_sources(cfg) -> None:  # type: ignore[no-untyped-def]
    df, sources = ingest_dataset("prices", cfg.datasets["prices"], cfg.raw_dir)
    assert len(sources) == 1 and sources[0].rows == len(df)
    _, doc_sources = ingest_dataset("documents", cfg.datasets["documents"], cfg.raw_dir)
    assert len(doc_sources) == 27


def test_snake_case() -> None:
    assert snake_case("Revenue (USD m)") == "revenue_usd_m"
    assert snake_case("closePrice") == "close_price"
    assert snake_case(" Trade Date ") == "trade_date"


def _spec() -> DatasetSpec:
    return DatasetSpec(
        source=SourceSpec(path="x.csv"),
        columns={
            "ticker": ColumnSpec(type="string", transform="upper", aliases=["symbol"]),
            "close": ColumnSpec(type="float", aliases=["close_price"]),
            "volume": ColumnSpec(type="int"),
            "date": ColumnSpec(type="date", aliases=["trade_date"]),
        },
    )


def test_normalize_schema_maps_aliases_and_adds_missing_columns() -> None:
    raw = pd.DataFrame(
        {"Symbol": ["abc"], "Close Price": ["1.5"], "Trade Date": ["2026-01-02"], "Unrelated": [1]}
    )
    out = normalize_schema(raw, _spec())
    assert list(out.columns) == ["ticker", "close", "volume", "date"]
    assert out["volume"].isna().all()


def test_coerce_types_counts_unparseable_values() -> None:
    raw = pd.DataFrame(
        {
            "ticker": [" abc ", "def"],
            "close": ["1,234.5", "oops"],
            "volume": ["10", "n/a"],
            "date": ["2026-01-02", "not a date"],
        }
    )
    out, failures = coerce_types(raw, _spec())
    assert out["ticker"].tolist() == ["ABC", "DEF"]
    assert out["close"].iloc[0] == 1234.5 and pd.isna(out["close"].iloc[1])
    assert out["volume"].iloc[0] == 10
    assert failures == {"close": 1, "date": 1}  # "n/a" is a null marker, not a failure


def test_drop_exact_duplicates() -> None:
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    out, dropped = drop_exact_duplicates(df)
    assert dropped == 1 and len(out) == 2


def test_entity_resolution_methods() -> None:
    master = pd.DataFrame(
        {
            "company_id": ["C1", "C2"],
            "ticker": ["NWCH", "BPEN"],
            "name": ["Northwind Capital Holdings", "Bluepeak Energy Corp"],
            "isin": ["US0000000001", "US0000000002"],
            "lei": [None, None],
        }
    )
    resolver = EntityResolver(master)
    assert resolver.resolve("ticker", " nwch ") == ("C1", "ticker")
    assert resolver.resolve("isin", "US0000000002") == ("C2", "isin")
    assert resolver.resolve("company_name", "NORTHWIND CAPITAL HOLDINGS, INC.") == (
        "C1",
        "name_exact",
    )
    assert resolver.resolve("company_name", "Bluepeak Enrgy Corporation") == ("C2", "name_fuzzy")
    assert resolver.resolve("company_name", "Unknown Widgets LLC") == (None, None)
    assert normalize_company_name("The Aurora Cloud Systems Inc") == "aurora cloud systems"
