from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:9b"
    ollama_temperature: float = 0.1
    ollama_timeout: int = 3
    chunk_size: int = 1200
    chunk_overlap: int = 200
    retrieval_k: int = 4
    graph_max_hops: int = 2

    project_root: Path = Path(__file__).resolve().parents[2]
    raw_data_dir: Path = project_root / "data" / "raw"
    processed_dir: Path = project_root / "data" / "processed"
    graph_path: Path = processed_dir / "graph.pkl"
    chroma_dir: Path = processed_dir / "chroma_db"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
