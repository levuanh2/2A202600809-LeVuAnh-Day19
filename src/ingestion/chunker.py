from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from src.utils.config import get_settings


@dataclass(frozen=True)
class TextChunk:
    doc_id: str
    chunk_id: int
    text: str
    start_char: int
    end_char: int


def chunk_text(doc_id: str, text: str) -> List[TextChunk]:
    settings = get_settings()
    chunk_size = settings.chunk_size
    overlap = settings.chunk_overlap

    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []

    chunks: List[TextChunk] = []
    start = 0
    chunk_index = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        chunks.append(
            TextChunk(
                doc_id=doc_id,
                chunk_id=chunk_index,
                text=normalized[start:end],
                start_char=start,
                end_char=end,
            )
        )
        chunk_index += 1
        if end == len(normalized):
            break
        start = end - overlap
    return chunks
