from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from src.utils.config import get_settings


def iter_documents(data_dir: Path | None = None) -> Iterable[tuple[str, str]]:
    base = data_dir or get_settings().raw_data_dir
    if not base.exists():
        raise FileNotFoundError(f"Raw data directory not found: {base}")

    target = base / "sample_corpus.txt"
    if target.exists():
        yield target.stem, target.read_text(encoding="utf-8")
    else:
        for path in sorted(base.glob("*.txt")):
            yield path.stem, path.read_text(encoding="utf-8")


def load_documents(data_dir: Path | None = None) -> List[dict]:
    documents = []
    for doc_id, text in iter_documents(data_dir):
        documents.append({"id": doc_id, "text": text})
    return documents
