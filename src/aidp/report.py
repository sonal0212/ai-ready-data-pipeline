"""Render validation results as JSON, Markdown and HTML."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from aidp.quality import DatasetQuality


def _verdict(rule: dict[str, Any]) -> str:
    if rule["passed"]:
        return "PASS"
    return "WARN" if rule["severity"] == "warning" else "FAIL"


def build_report(
    run_id: str,
    status: str,
    generated_at: str,
    results: dict[str, DatasetQuality],
    rows_in: dict[str, int],
    duplicates_dropped: dict[str, int] | None = None,
) -> dict[str, Any]:
    duplicates_dropped = duplicates_dropped or {}
    datasets = {}
    for name, dq in results.items():
        datasets[name] = {
            "rows_in": rows_in.get(name, len(dq.clean) + len(dq.quarantine)),
            "exact_duplicates_dropped": duplicates_dropped.get(name, 0),
            "rows_out": len(dq.clean),
            "rows_quarantined": len(dq.quarantine),
            "rules": [r.to_dict() for r in dq.results],
        }
    all_rules = [r for dq in results.values() for r in dq.results]
    return {
        "run_id": run_id,
        "status": status,
        "generated_at": generated_at,
        "summary": {
            "rules_evaluated": len(all_rules),
            "rules_failed": sum(not r.passed for r in all_rules),
            "critical_failures": [
                f"{r.dataset}.{r.rule}"
                for r in all_rules
                if r.severity == "critical" and not r.passed
            ],
            "rows_quarantined": sum(d["rows_quarantined"] for d in datasets.values()),
        },
        "datasets": datasets,
    }


def to_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        f"# Data quality report - run `{report['run_id']}`",
        "",
        f"**Status:** {report['status'].upper()}  ",
        f"**Generated:** {report['generated_at']}  ",
        f"**Rules evaluated:** {s['rules_evaluated']} | **failed:** {s['rules_failed']} | "
        f"**rows quarantined:** {s['rows_quarantined']}",
    ]
    if s["critical_failures"]:
        lines.append(f"**Critical failures:** {', '.join(s['critical_failures'])}")
    for name, ds in report["datasets"].items():
        lines += [
            "",
            f"## {name}",
            "",
            f"rows in: {ds['rows_in']} | exact duplicates dropped: "
            f"{ds['exact_duplicates_dropped']} | quarantined: {ds['rows_quarantined']} | "
            f"rows out: {ds['rows_out']}",
            "",
            "| rule | type | column | severity | failed / total | result |",
            "|---|---|---|---|---|---|",
        ]
        for r in ds["rules"]:
            result = _verdict(r)
            failed = f"{r['failed_rows']} / {r['total_rows']}"
            if r["type"] in {"freshness", "row_count"}:
                failed = r["message"]
            lines.append(
                f"| {r['rule']} | {r['type']} | {r['column']} | {r['severity']} | "
                f"{failed} | {result} |"
            )
    return "\n".join(lines) + "\n"


def to_html(report: dict[str, Any]) -> str:
    esc = html.escape
    rows_html = []
    for name, ds in report["datasets"].items():
        body = "".join(
            f"<tr class='{_verdict(r).lower()}'><td>{esc(r['rule'])}</td>"
            f"<td>{esc(r['type'])}</td><td>{esc(r['column'])}</td><td>{esc(r['severity'])}</td>"
            f"<td>{r['failed_rows']} / {r['total_rows']}</td><td>{esc(r['message'])}</td>"
            f"<td>{_verdict(r)}</td></tr>"
            for r in ds["rules"]
        )
        rows_html.append(
            f"<h2>{esc(name)}</h2><p>rows in {ds['rows_in']} &middot; duplicates dropped "
            f"{ds['exact_duplicates_dropped']} &middot; quarantined {ds['rows_quarantined']}"
            f" &middot; rows out {ds['rows_out']}</p><table><thead><tr><th>rule</th>"
            f"<th>type</th><th>column</th><th>severity</th><th>failed</th><th>detail</th>"
            f"<th>result</th></tr></thead><tbody>{body}</tbody></table>"
        )
    s = report["summary"]
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>Quality report {esc(report['run_id'])}</title><style>"
        "body{font-family:system-ui,sans-serif;margin:2rem;color:#1f2933}"
        "table{border-collapse:collapse;width:100%;margin-bottom:1.5rem}"
        "th,td{border:1px solid #d9e2ec;padding:.35rem .6rem;text-align:left;font-size:.9rem}"
        "th{background:#f0f4f8}tr.fail td{background:#fde8e8}tr.warn td{background:#fff7e0}"
        ".status{font-weight:600}"
        "</style></head><body>"
        f"<h1>Data quality report</h1><p>run <code>{esc(report['run_id'])}</code> &middot; "
        f"<span class='status'>{esc(report['status'].upper())}</span> &middot; "
        f"{s['rules_evaluated']} rules, {s['rules_failed']} failed, "
        f"{s['rows_quarantined']} rows quarantined</p>{''.join(rows_html)}</body></html>"
    )


def write_report(report: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": out_dir / "quality_report.json",
        "markdown": out_dir / "quality_report.md",
        "html": out_dir / "quality_report.html",
    }
    paths["json"].write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    paths["markdown"].write_text(to_markdown(report), encoding="utf-8")
    paths["html"].write_text(to_html(report), encoding="utf-8")
    return paths
