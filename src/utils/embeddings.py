from __future__ import annotations

from typing import Sequence

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)
    return np.clip((a @ b.T) / (a_norm * b_norm.T + 1e-9), -1.0, 1.0)


def normalize_embeddings(embeddings: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / (norms + 1e-9)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed texts using Ollama's embedding endpoint.

    Falls back to chromadb's DefaultEmbeddingFunction if the endpoint is unavailable.
    """
    import requests

    from src.utils.config import get_settings

    settings = get_settings()
    url = f"{settings.ollama_base_url}/api/embeddings"
    vectors: list[np.ndarray] = []

    for text in texts:
        try:
            response = requests.post(
                url,
                json={"model": settings.ollama_model, "prompt": text},
                timeout=5,
            )
            response.raise_for_status()
            embedding = response.json().get("embedding", [])
            if not embedding:
                raise ValueError("Empty embedding")
            vectors.append(np.asarray(embedding, dtype=np.float32))
        except Exception:
            try:
                from chromadb.utils import embedding_functions
                default_ef = embedding_functions.DefaultEmbeddingFunction()
                fallback_embeddings = default_ef([text])
                vectors.append(np.asarray(fallback_embeddings[0], dtype=np.float32))
            except Exception:
                dim = 384
                vectors.append(np.zeros(dim, dtype=np.float32))

    if not vectors:
        return np.zeros((0, 1), dtype=np.float32)
    return np.vstack(vectors)
