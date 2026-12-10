"""Typed pipeline configuration loaded from YAML."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

ColumnType = Literal["string", "int", "float", "date", "bool"]


class ColumnSpec(BaseModel):
    type: ColumnType = "string"
    aliases: list[str] = Field(default_factory=list)
    transform: Literal["upper", "lower"] | None = None


class SourceSpec(BaseModel):
    path: str
    kind: Literal["table", "documents"] = "table"
    sheet: str | None = None
    patterns: list[str] = Field(default_factory=lambda: ["*.md", "*.txt", "*.pdf"])


class DatasetSpec(BaseModel):
    source: SourceSpec
    primary_key: list[str] = Field(default_factory=list)
    columns: dict[str, ColumnSpec] = Field(default_factory=dict)
    resolve_entity: list[str] = Field(default_factory=list)


class TextCleaningSpec(BaseModel):
    drop_line_patterns: list[str] = Field(default_factory=list)


class ChunkingSpec(BaseModel):
    chunk_size: int = Field(120, gt=0)
    overlap: int = Field(30, ge=0)
    min_words: int = Field(8, ge=0)


class EmbeddingSpec(BaseModel):
    provider: Literal["hashing", "sentence-transformers", "openai"] = "hashing"
    dim: int = 512
    model: str | None = None
    base_url: str | None = None


class VectorStoreSpec(BaseModel):
    provider: Literal["sqlite", "pgvector"] = "sqlite"
    path: str = "artifacts/vectors.db"
    dsn: str | None = None


class LLMSpec(BaseModel):
    provider: Literal["extractive", "openai"] = "extractive"
    model: str | None = None
    base_url: str | None = None


class PipelineConfig(BaseModel):
    raw_dir: Path = Path("data/raw")
    artifacts_dir: Path = Path("artifacts")
    quality_rules: Path = Path("config/quality_rules.yaml")
    datasets: dict[str, DatasetSpec]
    text_cleaning: TextCleaningSpec = Field(default_factory=TextCleaningSpec)
    chunking: ChunkingSpec = Field(default_factory=ChunkingSpec)
    embedding: EmbeddingSpec = Field(default_factory=EmbeddingSpec)
    vector_store: VectorStoreSpec = Field(default_factory=VectorStoreSpec)
    llm: LLMSpec = Field(default_factory=LLMSpec)

    @property
    def metadata_db(self) -> Path:
        return self.artifacts_dir / "metadata.db"

    @property
    def vector_db(self) -> Path:
        return Path(self.vector_store.path)

    def fingerprint(self) -> str:
        """Stable hash of the effective configuration, recorded with every run."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def with_dirs(
        self, raw_dir: Path | None = None, artifacts_dir: Path | None = None
    ) -> PipelineConfig:
        """Return a copy pointing at different input/output directories (used by tests and CLI)."""
        update: dict[str, Any] = {}
        if raw_dir is not None:
            update["raw_dir"] = Path(raw_dir)
        if artifacts_dir is not None:
            artifacts_dir = Path(artifacts_dir)
            update["artifacts_dir"] = artifacts_dir
            vs = self.vector_store.model_copy(update={"path": str(artifacts_dir / "vectors.db")})
            update["vector_store"] = vs
        return self.model_copy(update=update)


def load_config(path: str | Path = "config/pipeline.yaml") -> PipelineConfig:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = PipelineConfig.model_validate(data)
    # Let the rules file sit next to the pipeline config when the cwd is elsewhere.
    if not cfg.quality_rules.is_absolute() and not cfg.quality_rules.exists():
        sibling = path.parent / cfg.quality_rules.name
        if sibling.exists():
            cfg = cfg.model_copy(update={"quality_rules": sibling})
    return cfg
