"""Preprocessing: schema normalisation, type coercion, de-duplication and entity resolution."""

from __future__ import annotations

import difflib
import hashlib
import re
from dataclasses import dataclass, field

import pandas as pd

from aidp.config import DatasetSpec, TextCleaningSpec
from aidp.text import clean_text

_NON_ALNUM = re.compile(r"[^0-9a-zA-Z]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_LEGAL_SUFFIXES = {
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "co",
    "company",
    "plc",
    "ltd",
    "limited",
    "llc",
    "lp",
    "sa",
    "ag",
    "nv",
    "the",
}


def snake_case(name: str) -> str:
    """'Revenue (USD m)' -> 'revenue_usd_m', 'closePrice' -> 'close_price'."""
    name = _CAMEL.sub("_", str(name).strip())
    return _NON_ALNUM.sub("_", name).strip("_").lower()


@dataclass
class TransformStats:
    rows_in: int = 0
    exact_duplicates_dropped: int = 0
    coercion_failures: dict[str, int] = field(default_factory=dict)
    entity_matches: dict[str, int] = field(default_factory=dict)


def normalize_schema(df: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    """snake_case all columns, map aliases onto canonical names and project to the schema."""
    df = df.rename(columns=snake_case)
    if not spec.columns:
        return df
    rename: dict[str, str] = {}
    for canonical, col in spec.columns.items():
        if canonical in df.columns:
            continue
        for alias in col.aliases:
            alias = snake_case(alias)
            if alias in df.columns:
                rename[alias] = canonical
                break
    df = df.rename(columns=rename)
    for canonical in spec.columns:
        if canonical not in df.columns:
            df[canonical] = pd.NA
    return df[list(spec.columns)].copy()


def _strip_strings(series: pd.Series) -> pd.Series:
    as_str = series.astype("string").str.strip()
    return as_str.mask(as_str.isin(["", "nan", "None", "NULL", "null", "N/A", "n/a", "-"]))


def coerce_types(df: pd.DataFrame, spec: DatasetSpec) -> tuple[pd.DataFrame, dict[str, int]]:
    """Cast columns to their declared types. Unparseable values become null and are counted."""
    failures: dict[str, int] = {}
    df = df.copy()
    for name, col in spec.columns.items():
        raw = _strip_strings(df[name])
        if col.type == "string":
            out = raw
            if col.transform == "upper":
                out = out.str.upper()
            elif col.transform == "lower":
                out = out.str.lower()
        elif col.type == "int":
            out = pd.to_numeric(raw.str.replace(",", "", regex=False), errors="coerce")
            out = out.where(out.isna() | (out == out.round())).astype("Int64")
        elif col.type == "float":
            out = pd.to_numeric(raw.str.replace(",", "", regex=False), errors="coerce").astype(
                "Float64"
            )
        elif col.type == "date":
            out = pd.to_datetime(raw, errors="coerce", format="mixed").dt.normalize()
        else:  # bool
            out = (
                raw.str.lower()
                .map(
                    {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
                )
                .astype("boolean")
            )
        lost = int((raw.notna() & out.isna()).sum())
        if lost:
            failures[name] = lost
        df[name] = out
    return df, failures


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop byte-identical rows. Conflicting rows sharing a key are left for the quality layer."""
    before = len(df)
    df = df.drop_duplicates(ignore_index=True)
    return df, before - len(df)


def normalize_company_name(name: object) -> str:
    if name is None or (isinstance(name, float) and pd.isna(name)) or name is pd.NA:
        return ""
    tokens = _NON_ALNUM.sub(" ", str(name).lower()).split()
    return " ".join(t for t in tokens if t not in _LEGAL_SUFFIXES)


class EntityResolver:
    """Resolve tickers, ISINs, LEIs and free-text company names to a canonical ``company_id``.

    Lookup order is: exact identifier match, normalised-name match, then fuzzy name match
    (``difflib`` ratio >= ``fuzzy_cutoff``). The match method is kept for lineage/auditing.
    """

    def __init__(self, companies: pd.DataFrame, fuzzy_cutoff: float = 0.88) -> None:
        self.fuzzy_cutoff = fuzzy_cutoff
        self._by_key: dict[str, dict[str, str]] = {
            "ticker": {},
            "isin": {},
            "lei": {},
            "company_id": {},
        }
        self._by_name: dict[str, str] = {}
        for row in companies.itertuples(index=False):
            cid = getattr(row, "company_id", None)
            if cid is None or pd.isna(cid):
                continue
            for key in self._by_key:
                value = getattr(row, key, None)
                if value is not None and not pd.isna(value):
                    self._by_key[key][str(value).strip().upper()] = cid
            norm = normalize_company_name(getattr(row, "name", None))
            if norm:
                self._by_name[norm] = cid

    def resolve(self, key: str, value: object) -> tuple[str | None, str | None]:
        if value is None or value is pd.NA or (isinstance(value, float) and pd.isna(value)):
            return None, None
        if key in self._by_key:
            cid = self._by_key[key].get(str(value).strip().upper())
            return (cid, key) if cid else (None, None)
        norm = normalize_company_name(value)
        if not norm:
            return None, None
        if norm in self._by_name:
            return self._by_name[norm], "name_exact"
        close = difflib.get_close_matches(norm, self._by_name, n=1, cutoff=self.fuzzy_cutoff)
        return (self._by_name[close[0]], "name_fuzzy") if close else (None, None)

    def resolve_frame(
        self, df: pd.DataFrame, keys: list[str]
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        ids: list[str | None] = []
        methods: list[str | None] = []
        for record in df[keys].to_dict("records"):
            cid, method = None, None
            for key in keys:
                cid, method = self.resolve(key, record[key])
                if cid:
                    break
            ids.append(cid)
            methods.append(method)
        df = df.copy()
        df.insert(0, "company_id", pd.array(ids, dtype="string"))
        df["entity_match"] = pd.array(methods, dtype="string")
        counts = df["entity_match"].fillna("unresolved").value_counts().to_dict()
        return df, {str(k): int(v) for k, v in counts.items()}


def prepare_documents(df: pd.DataFrame, cleaning: TextCleaningSpec) -> pd.DataFrame:
    df = df.copy()
    df["text"] = [clean_text(t or "", cleaning.drop_line_patterns) for t in df["text"]]
    df["ticker"] = _strip_strings(df["ticker"]).str.upper()
    df["company_name"] = _strip_strings(df["company_name"])
    df["doc_type"] = _strip_strings(df["doc_type"]).str.lower()
    df["date"] = pd.to_datetime(_strip_strings(df["date"]), errors="coerce", format="mixed")
    df["word_count"] = pd.array([len(t.split()) for t in df["text"]], dtype="Int64")
    df["content_hash"] = [
        hashlib.sha256(" ".join(t.lower().split()).encode()).hexdigest()[:16] for t in df["text"]
    ]
    return df


def transform_dataset(
    df: pd.DataFrame,
    spec: DatasetSpec,
    resolver: EntityResolver | None,
    cleaning: TextCleaningSpec,
) -> tuple[pd.DataFrame, TransformStats]:
    stats = TransformStats(rows_in=len(df))
    if spec.source.kind == "documents":
        df = prepare_documents(df, cleaning)
    else:
        df = normalize_schema(df, spec)
        df, stats.coercion_failures = coerce_types(df, spec)
    df, stats.exact_duplicates_dropped = drop_exact_duplicates(df)
    if spec.resolve_entity:
        if resolver is None:
            raise ValueError("Entity resolution requested before the company master was loaded")
        df, stats.entity_matches = resolver.resolve_frame(df, spec.resolve_entity)
    return df, stats
