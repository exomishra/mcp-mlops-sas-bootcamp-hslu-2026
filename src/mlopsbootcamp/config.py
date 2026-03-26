"""YAML configuration loader for RAG pipeline experiments."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


# ---------------------------------------------------------------------------
# Dataclasses that mirror configs/rag_pipeline.yaml
# ---------------------------------------------------------------------------

@dataclass
class LLMConfig:
    provider: str = "groq"                            # "groq" or "ollama"
    model: str = "llama-3.3-70b-versatile"            # Groq default
    temperature: float = 0.3
    base_url: str = "https://api.groq.com/openai/v1"  # Groq default


@dataclass
class EmbeddingConfig:
    model: str = "all-MiniLM-L6-v2"
    alternative: str = "all-mpnet-base-v2"


@dataclass
class ChunkingConfig:
    chunk_size: int = 500
    chunk_overlap: int = 50


@dataclass
class RetrievalConfig:
    top_k: int = 5
    collection_name: str = "financebench"


@dataclass
class VectorStoreConfig:
    type: str = "qdrant"
    path: str = ":memory:"


@dataclass
class MLflowConfig:
    tracking_uri: str = "sqlite:///mlruns.db"
    experiment_name: str = "rag-bootcamp"


@dataclass
class PipelineConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)


# ---------------------------------------------------------------------------
# Project root (resolved once, used everywhere)
# ---------------------------------------------------------------------------

PROJECT_ROOT = str(Path(os.path.dirname(__file__)).resolve().parent.parent)

_DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs", "rag_pipeline.yaml")


def _dict_to_dataclass(cls, data: dict[str, Any]):
    """Recursively convert a dict to a dataclass instance."""
    if data is None:
        return cls()
    fieldtypes = {f.name: f.type for f in cls.__dataclass_fields__.values()}
    kwargs = {}
    for key, value in data.items():
        if key in fieldtypes and isinstance(value, dict):
            # Resolve the nested dataclass type from the annotation
            nested_cls = cls.__dataclass_fields__[key].default_factory
            # Fall back to matching by name
            nested_cls = globals().get(fieldtypes[key], None)
            if nested_cls and hasattr(nested_cls, "__dataclass_fields__"):
                kwargs[key] = _dict_to_dataclass(nested_cls, value)
            else:
                kwargs[key] = value
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str | Path | None = None) -> PipelineConfig:
    """Load a YAML configuration file and return a ``PipelineConfig``.

    Parameters
    ----------
    path:
        Path to a YAML file.  When *None* the default
        ``configs/rag_pipeline.yaml`` (relative to the project root) is used.

    Returns
    -------
    PipelineConfig
        A fully-typed configuration dataclass.
    """
    if path is None:
        path = Path(_DEFAULT_CONFIG_PATH).resolve()
    else:
        path = Path(path)

    with open(path) as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    # Map each top-level key to its corresponding dataclass
    section_map = {
        "llm": LLMConfig,
        "embedding": EmbeddingConfig,
        "chunking": ChunkingConfig,
        "retrieval": RetrievalConfig,
        "vector_store": VectorStoreConfig,
        "mlflow": MLflowConfig,
    }

    kwargs: dict[str, Any] = {}
    for key, cls in section_map.items():
        section_data = raw.get(key, {})
        if isinstance(section_data, dict):
            kwargs[key] = cls(**{k: v for k, v in section_data.items() if k in cls.__dataclass_fields__})
        else:
            kwargs[key] = cls()

    config = PipelineConfig(**kwargs)

    # Resolve relative paths to absolute (relative to project root)
    # This ensures MLflow, Qdrant, etc. always write to the same location
    # regardless of which directory a notebook runs from.
    uri = config.mlflow.tracking_uri
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        db_name = uri.replace("sqlite:///", "")
        config.mlflow.tracking_uri = f"sqlite:///{os.path.join(PROJECT_ROOT, db_name)}"
    elif not uri.startswith(("http://", "https://", "sqlite:", "/", "file:")):
        # File-based backend with relative path
        config.mlflow.tracking_uri = os.path.join(PROJECT_ROOT, uri)

    if config.vector_store.path != ":memory:" and not os.path.isabs(config.vector_store.path):
        config.vector_store.path = os.path.join(PROJECT_ROOT, config.vector_store.path)

    return config
