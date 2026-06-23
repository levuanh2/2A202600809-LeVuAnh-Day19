from __future__ import annotations

import re
from typing import List

from pydantic import ValidationError

from src.extraction.schemas import Entity
from src.utils.llm import call_llm_json
from src.utils.prompts import ENTITY_EXTRACTION_PROMPT


def extract_entities_from_chunk(text: str) -> List[Entity]:
    prompt = ENTITY_EXTRACTION_PROMPT.format(text=text)
    payload = call_llm_json(prompt)
    raw_entities = payload.get("entities", [])
    entities: List[Entity] = []
    seen: set[str] = set()
    for item in raw_entities:
        try:
            entity = Entity.model_validate(item)
        except ValidationError:
            continue
        key = _normalize(entity.name)
        if key in seen:
            continue
        seen.add(key)
        entity.source_text = entity.source_text or text[:240]
        entities.append(entity)
    return entities


def _normalize(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip().lower()
