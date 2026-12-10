from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from aidp.lineage import MetadataStore
from aidp.pipeline import run_pipeline
from aidp.quality import Rule, load_rules, validate_dataset

from .conftest import AS_OF


def _rule(**kw) -> Rule:  # type: ignore[no-untyped-def]
    return Rule.model_validate({"name": kw.pop("name", "r"), **kw})


@pytest.fixture()
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["A", "B", "B", "C", None],
            "price": [10.0, -1.0, 5.0, 2000.0, 3.0],
            "code": ["AB12", "ab12", "CD34", "EF56", "GH78"],
            "kind": ["x", "y", "z", "x", "x"],
            "ts": pd.to_datetime(["2026-06-01"] * 4 + ["2026-06-28"]),
        }
    )


@pytest.mark.parametrize(
    ("rule", "expected_failed"),
    [
        (dict(type="not_null", column="id"), 1),
        (dict(type="unique", columns=["id"]), 2),
        (dict(type="unique", columns=["id"], keep_first=True), 1),
        (dict(type="range", column="price", min=0, max=1000), 2),
        (dict(type="regex", column="code", pattern=r"^[A-Z]{2}\d{2}$"), 1),
        (dict(type="accepted_values", column="kind", values=["x", "y"]), 1),
    ],
)
def test_row_level_rules(frame: pd.DataFrame, rule: dict, expected_failed: int) -> None:
    dq = validate_dataset("t", frame, [_rule(severity="error", **rule)])
    assert dq.results[0].failed_rows == expected_failed
    assert len(dq.quarantine) == expected_failed
    assert len(dq.clean) == len(frame) - expected_failed


def test_referential_integrity(frame: pd.DataFrame) -> None:
    refs = {"master": pd.DataFrame({"id": ["A", "C"]})}
    rule = _rule(type="referential", column="id", ref_dataset="master", ref_column="id")
    dq = validate_dataset("t", frame, [rule], refs=refs)
    assert dq.results[0].failed_rows == 3  # B, B and the null id


def test_freshness_and_row_count(frame: pd.DataFrame) -> None:
    rules = [
        _rule(name="fresh", type="freshness", column="ts", max_age_days=7, severity="critical"),
        _rule(name="count", type="row_count", min=10, severity="critical"),
    ]
    dq = validate_dataset("t", frame, rules, as_of=date(2026, 6, 30))
    fresh, count = dq.results
    assert fresh.passed and "2 day(s) old" in fresh.message
    assert not count.passed
    assert len(dq.quarantine) == 0  # dataset-level rules never quarantine rows
    assert [r.rule for r in dq.critical_failures] == ["count"]
    stale = validate_dataset("t", frame, rules[:1], as_of=date(2026, 8, 1))
    assert not stale.results[0].passed


def test_warning_rules_report_but_keep_rows(frame: pd.DataFrame) -> None:
    dq = validate_dataset("t", frame, [_rule(type="not_null", column="id", severity="warning")])
    assert not dq.results[0].passed and len(dq.quarantine) == 0 and len(dq.clean) == 5


def test_critical_threshold(frame: pd.DataFrame) -> None:
    lenient = _rule(type="not_null", column="id", severity="critical", max_failure_rate=0.25)
    strict = _rule(type="not_null", column="id", severity="critical")
    assert validate_dataset("t", frame, [lenient]).critical_failures == []
    assert len(validate_dataset("t", frame, [strict]).critical_failures) == 1


def test_quarantine_records_every_failed_rule(frame: pd.DataFrame) -> None:
    rules = [
        _rule(name="pos", type="range", column="price", min=0),
        _rule(name="fmt", type="regex", column="code", pattern=r"^[A-Z]{2}\d{2}$"),
    ]
    dq = validate_dataset("t", frame, rules)
    assert dq.quarantine.loc[dq.quarantine.code == "ab12", "_failed_rules"].item() == "pos;fmt"


def test_missing_column_fails_rule(frame: pd.DataFrame) -> None:
    dq = validate_dataset("t", frame, [_rule(type="not_null", column="nope")])
    assert not dq.results[0].passed and "missing column" in dq.results[0].message


def test_invalid_rule_definitions_are_rejected() -> None:
    with pytest.raises(ValidationError):
        _rule(type="regex", column="x")  # no pattern
    with pytest.raises(ValidationError):
        _rule(type="range", column="x")  # no bounds


def test_project_rules_file_loads(cfg) -> None:  # type: ignore[no-untyped-def]
    rules = load_rules(cfg.quality_rules)
    assert set(rules.datasets) == {"companies", "prices", "fundamentals", "documents"}


# -- end-to-end quality behaviour on the synthetic data ------------------------------------


def test_sample_run_quarantines_injected_defects(run_result) -> None:  # type: ignore[no-untyped-def]
    assert run_result.status == "success"
    ds = run_result.report["datasets"]
    assert ds["companies"]["rows_quarantined"] == 1  # invalid LEI
    assert ds["prices"]["rows_quarantined"] == 16  # nulls, negatives, unknown ticker, conflict
    assert ds["fundamentals"]["rows_quarantined"] == 2  # negative revenue, unresolved company
    assert ds["documents"]["rows_quarantined"] == 3  # unknown company, empty stub, duplicate
    q = pd.read_parquet(run_result.run_dir / "quarantine" / "documents.parquet")
    assert set(q["_failed_rules"]) == {"resolved_to_master", "has_content", "no_duplicate_text"}


def test_report_files_written(run_result) -> None:  # type: ignore[no-untyped-def]
    report = json.loads((run_result.run_dir / "quality_report.json").read_text(encoding="utf-8"))
    assert report["run_id"] == run_result.run_id and report["summary"]["rules_evaluated"] == 25
    md = (run_result.run_dir / "quality_report.md").read_text(encoding="utf-8")
    assert "| lei_format | regex | lei | error | 1 / 13 | FAIL |" in md
    assert "eps_present" in md and "WARN" in md
    assert (
        (run_result.run_dir / "quality_report.html")
        .read_text(encoding="utf-8")
        .startswith("<!DOCTYPE html>")
    )


def test_critical_breach_fails_run_and_skips_indexing(fresh_cfg, tmp_path) -> None:  # type: ignore[no-untyped-def]
    rules = yaml.safe_load(fresh_cfg.quality_rules.read_text(encoding="utf-8"))
    for rule in rules["datasets"]["prices"]:
        if rule["name"] == "close_present":
            rule["max_failure_rate"] = 0.0  # 6 null closes now breach a critical rule
    strict = tmp_path / "strict_rules.yaml"
    strict.write_text(yaml.safe_dump(rules), encoding="utf-8")
    cfg = fresh_cfg.model_copy(update={"quality_rules": strict})

    result = run_pipeline(cfg, mode="run", as_of=AS_OF)
    assert result.status == "failed_quality" and not result.ok
    assert result.report["summary"]["critical_failures"] == ["prices.close_present"]
    assert result.chunks_indexed == 0
    assert not (cfg.artifacts_dir / "curated").exists()  # nothing published
    assert MetadataStore(cfg.metadata_db).get_run(result.run_id)["status"] == "failed_quality"


def test_stale_data_fails_freshness(fresh_cfg) -> None:  # type: ignore[no-untyped-def]
    result = run_pipeline(fresh_cfg, mode="validate", as_of=date(2026, 9, 30))
    assert "prices.prices_fresh" in result.report["summary"]["critical_failures"]


def test_validate_mode_does_not_index(fresh_cfg) -> None:  # type: ignore[no-untyped-def]
    result = run_pipeline(fresh_cfg, mode="validate", as_of=AS_OF)
    assert result.ok and result.chunks_indexed == 0
    assert not fresh_cfg.vector_db.exists()
