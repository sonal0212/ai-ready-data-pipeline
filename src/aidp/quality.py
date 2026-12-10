"""Declarative data-quality rules, evaluation and quarantine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml
from pydantic import BaseModel, Field, model_validator

Severity = Literal["warning", "error", "critical"]
RuleType = Literal[
    "not_null",
    "unique",
    "range",
    "regex",
    "accepted_values",
    "referential",
    "freshness",
    "row_count",
]
ROW_LEVEL = {"not_null", "unique", "range", "regex", "accepted_values", "referential"}


class Rule(BaseModel):
    name: str
    type: RuleType
    severity: Severity = "error"
    column: str | None = None
    columns: list[str] = Field(default_factory=list)
    max_failure_rate: float = Field(0.0, ge=0.0, le=1.0)
    min: float | None = None
    max: float | None = None
    pattern: str | None = None
    values: list[Any] = Field(default_factory=list)
    ref_dataset: str | None = None
    ref_column: str | None = None
    max_age_days: int | None = None
    keep_first: bool = False  # unique: keep the first occurrence, flag only later repeats

    @model_validator(mode="after")
    def _check_params(self) -> Rule:
        needs_column = {"not_null", "range", "regex", "accepted_values", "referential", "freshness"}
        if self.type in needs_column and not self.column:
            raise ValueError(f"rule '{self.name}' ({self.type}) needs 'column'")
        if self.type == "unique" and not (self.columns or self.column):
            raise ValueError(f"rule '{self.name}' (unique) needs 'columns'")
        if self.type == "regex" and not self.pattern:
            raise ValueError(f"rule '{self.name}' (regex) needs 'pattern'")
        if self.type == "referential" and not (self.ref_dataset and self.ref_column):
            raise ValueError(f"rule '{self.name}' (referential) needs ref_dataset and ref_column")
        if self.type == "freshness" and self.max_age_days is None:
            raise ValueError(f"rule '{self.name}' (freshness) needs max_age_days")
        if self.type == "range" and self.min is None and self.max is None:
            raise ValueError(f"rule '{self.name}' (range) needs min and/or max")
        return self

    @property
    def target(self) -> str:
        return ",".join(self.columns) if self.columns else (self.column or "")

    @property
    def quarantines(self) -> bool:
        return self.type in ROW_LEVEL and self.severity in {"error", "critical"}


class RuleSet(BaseModel):
    datasets: dict[str, list[Rule]] = Field(default_factory=dict)

    def for_dataset(self, name: str) -> list[Rule]:
        return self.datasets.get(name, [])


def load_rules(path: str | Path) -> RuleSet:
    return RuleSet.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


@dataclass
class RuleResult:
    dataset: str
    rule: str
    type: str
    severity: str
    column: str
    total_rows: int
    failed_rows: int
    failure_rate: float
    max_failure_rate: float
    passed: bool
    message: str = ""
    sample_failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetQuality:
    dataset: str
    clean: pd.DataFrame
    quarantine: pd.DataFrame
    results: list[RuleResult]

    @property
    def critical_failures(self) -> list[RuleResult]:
        return [r for r in self.results if r.severity == "critical" and not r.passed]


def _failing_mask(rule: Rule, df: pd.DataFrame, refs: dict[str, pd.DataFrame]) -> pd.Series:
    col = df[rule.column] if rule.column else None
    if rule.type == "not_null":
        return col.isna()
    if rule.type == "unique":
        cols = rule.columns or [rule.column]
        # by default every row in a conflicting group is flagged: we cannot know which is right
        keep = "first" if rule.keep_first else False
        return df.duplicated(subset=cols, keep=keep) & df[cols].notna().all(axis=1)
    if rule.type == "range":
        values = pd.to_numeric(col, errors="coerce")
        bad = pd.Series(False, index=df.index)
        if rule.min is not None:
            bad |= values < rule.min
        if rule.max is not None:
            bad |= values > rule.max
        return bad.fillna(False).astype(bool)
    if rule.type == "regex":
        matches = col.astype("string").str.fullmatch(rule.pattern)
        return col.notna() & ~matches.fillna(False).astype(bool)
    if rule.type == "accepted_values":
        allowed = {str(v) for v in rule.values}
        return col.notna() & ~col.astype("string").isin(allowed)
    if rule.type == "referential":
        ref = refs.get(rule.ref_dataset)
        if ref is None or rule.ref_column not in ref.columns:
            return pd.Series(True, index=df.index)
        return ~col.isin(set(ref[rule.ref_column].dropna()))
    raise ValueError(f"{rule.type} is not a row-level rule")


def _dataset_check(rule: Rule, df: pd.DataFrame, as_of: date) -> tuple[bool, str]:
    if rule.type == "row_count":
        ok = (rule.min is None or len(df) >= rule.min) and (rule.max is None or len(df) <= rule.max)
        return ok, f"{len(df)} rows (min={rule.min}, max={rule.max})"
    # freshness
    latest = pd.to_datetime(df[rule.column], errors="coerce").max()
    if pd.isna(latest):
        return False, f"no valid timestamps in '{rule.column}'"
    age = (pd.Timestamp(as_of) - latest.normalize()).days
    return (
        age <= rule.max_age_days,
        f"latest {latest.date()} is {age} day(s) old (max {rule.max_age_days})",
    )


def validate_dataset(
    name: str,
    df: pd.DataFrame,
    rules: list[Rule],
    refs: dict[str, pd.DataFrame] | None = None,
    as_of: date | None = None,
) -> DatasetQuality:
    """Evaluate rules, split rows into clean and quarantined, and return per-rule results."""
    refs = refs or {}
    as_of = as_of or datetime.now().date()
    df = df.reset_index(drop=True)
    reasons = pd.Series([[] for _ in range(len(df))], index=df.index, dtype=object)
    results: list[RuleResult] = []
    total = len(df)

    for rule in rules:
        missing = [c for c in (rule.columns or [rule.column]) if c and c not in df.columns]
        if missing:
            results.append(
                RuleResult(
                    name,
                    rule.name,
                    rule.type,
                    rule.severity,
                    rule.target,
                    total,
                    total,
                    1.0,
                    rule.max_failure_rate,
                    False,
                    f"missing column(s): {', '.join(missing)}",
                )
            )
            continue
        if rule.type in ROW_LEVEL:
            mask = _failing_mask(rule, df, refs).reindex(df.index, fill_value=False)
            failed = int(mask.sum())
            rate = failed / total if total else 0.0
            sample_col = rule.columns[0] if rule.columns else rule.column
            sample = df.loc[mask, sample_col].astype("string").fillna("<null>").head(5).tolist()
            results.append(
                RuleResult(
                    name,
                    rule.name,
                    rule.type,
                    rule.severity,
                    rule.target,
                    total,
                    failed,
                    round(rate, 6),
                    rule.max_failure_rate,
                    rate <= rule.max_failure_rate,
                    f"{failed} of {total} rows failed",
                    sample,
                )
            )
            if rule.quarantines and failed:
                for idx in df.index[mask]:
                    reasons.at[idx].append(rule.name)
        else:
            ok, message = _dataset_check(rule, df, as_of)
            results.append(
                RuleResult(
                    name,
                    rule.name,
                    rule.type,
                    rule.severity,
                    rule.target,
                    total,
                    0 if ok else total,
                    0.0 if ok else 1.0,
                    rule.max_failure_rate,
                    ok,
                    message,
                )
            )

    bad = reasons.map(bool)
    quarantine = df[bad].copy()
    quarantine["_failed_rules"] = reasons[bad].map(";".join)
    return DatasetQuality(
        name, df[~bad].reset_index(drop=True), quarantine.reset_index(drop=True), results
    )
