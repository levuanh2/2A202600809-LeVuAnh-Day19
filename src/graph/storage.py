from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import networkx as nx

from src.utils.config import get_settings


def save_graph(graph: nx.MultiDiGraph, path: Optional[Path] = None) -> Path:
    destination = path or get_settings().graph_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        pickle.dump(graph, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return destination


def load_graph(path: Optional[Path] = None) -> nx.MultiDiGraph:
    source = path or get_settings().graph_path
    if not source.exists():
        raise FileNotFoundError(f"Graph pickle not found: {source}")
    with source.open("rb") as handle:
        return pickle.load(handle)
