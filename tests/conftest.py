"""Shared fixtures: one synthetic dataset and one pipeline run per test session."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from aidp.config import PipelineConfig, load_config
from aidp.pipeline import RunResult, run_pipeline
from aidp.sample_data import generate

ROOT = Path(__file__).resolve().parents[1]
AS_OF = date(2026, 6, 30)  # fixed reference date keeps the suite deterministic


def make_config(raw_dir: Path, artifacts_dir: Path) -> PipelineConfig:
    cfg = load_config(ROOT / "config" / "pipeline.yaml")
    return cfg.model_copy(
        update={"quality_rules": ROOT / "config" / "quality_rules.yaml"}
    ).with_dirs(raw_dir, artifacts_dir)


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("raw")
    generate(path, end=AS_OF, seed=42)
    return path


@pytest.fixture(scope="session")
def cfg(raw_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> PipelineConfig:
    return make_config(raw_dir, tmp_path_factory.mktemp("artifacts"))


@pytest.fixture(scope="session")
def run_result(cfg: PipelineConfig) -> RunResult:
    return run_pipeline(cfg, mode="run", as_of=AS_OF)


@pytest.fixture()
def fresh_cfg(raw_dir: Path, tmp_path: Path) -> PipelineConfig:
    """Config with its own empty artifacts dir, for tests that mutate state."""
    return make_config(raw_dir, tmp_path / "artifacts")
