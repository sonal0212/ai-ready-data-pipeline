from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from aidp.cli import app

from .conftest import ROOT

runner = CliRunner()


def test_seed_validate_and_run(tmp_path: Path) -> None:
    raw, art = tmp_path / "raw", tmp_path / "artifacts"
    result = runner.invoke(app, ["seed", "--out-dir", str(raw), "--end-date", "2026-06-30"])
    assert result.exit_code == 0, result.output
    common = [
        "--config",
        str(ROOT / "config" / "pipeline.yaml"),
        "--raw-dir",
        str(raw),
        "--artifacts-dir",
        str(art),
    ]

    ok = runner.invoke(app, ["validate", *common, "--as-of", "2026-06-30"])
    assert ok.exit_code == 0, ok.output
    assert "status:            success" in ok.output

    stale = runner.invoke(app, ["validate", *common, "--as-of", "2026-12-31"])
    assert stale.exit_code == 1
    assert "prices.prices_fresh" in stale.output

    run = runner.invoke(app, ["run", *common, "--as-of", "2026-06-30"])
    assert run.exit_code == 0, run.output
    assert "chunks indexed:" in run.output

    ask = runner.invoke(
        app,
        [
            "ask",
            "How much did cocoa input costs rise?",
            "--config",
            str(ROOT / "config" / "pipeline.yaml"),
            "--artifacts-dir",
            str(art),
        ],
    )
    assert ask.exit_code == 0 and "38%" in ask.output
