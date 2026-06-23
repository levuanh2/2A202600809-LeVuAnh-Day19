from __future__ import annotations

from pathlib import Path
from typing import Sequence

import chromadb

from src.utils.config import get_settings


from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

class OllamaEmbeddingFunction(EmbeddingFunction):
    def __call__(self, input: Documents) -> Embeddings:
        from src.utils.embeddings import embed_texts
        vectors = embed_texts(list(input))
        return vectors.tolist()


class ChromaFlatRAG:
    def __init__(self, collection_name: str = "company_chunks", persist_directory: Path | None = None) -> None:
        self.settings = get_settings()
        self.persist_directory = persist_directory or self.settings.chroma_dir
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.persist_directory))
        try:
            self.collection = client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=OllamaEmbeddingFunction(),
            )
        except ValueError as e:
            if "Embedding function conflict" in str(e) or "already exists" in str(e):
                try:
                    client.delete_collection(name=collection_name)
                except Exception:
                    pass
                self.collection = client.get_or_create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"},
                    embedding_function=OllamaEmbeddingFunction(),
                )
            else:
                raise e

    def index_chunks(self, chunks: Sequence[tuple[str, str]]) -> None:
        try:
            existing = self.collection.get()
            if existing and existing.get("ids"):
                self.collection.delete(ids=existing["ids"])
        except Exception:
            pass

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict] = []
        for chunk_id, text in chunks:
            ids.append(chunk_id)
            documents.append(text)
            metadatas.append({"chunk_id": chunk_id})
        self.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    def query(self, query_text: str, k: int | None = None) -> list[str]:
        top_k = k or self.settings.retrieval_k
        result = self.collection.query(query_texts=[query_text], n_results=top_k)
        documents = result.get("documents") or [[]]
        return documents[0]
