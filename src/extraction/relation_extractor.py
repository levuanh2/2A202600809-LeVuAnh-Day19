from __future__ import annotations

from typing import List

from pydantic import ValidationError

from src.extraction.schemas import Relation, Triple
from src.utils.llm import call_llm_json
from src.utils.prompts import RELATION_EXTRACTION_PROMPT


def extract_relations_from_chunk(text: str, entities: List["Entity"]) -> List[Relation]:  # type: ignore[name-defined] # noqa: F821
    if not entities:
        return []

    prompt = RELATION_EXTRACTION_PROMPT.format(text=text)
    payload = call_llm_json(prompt)
    raw_triples = payload.get("triples", [])
    relations: List[Relation] = []
    triples: List[Triple] = []
    seen_relations: set[tuple[str, str, str]] = set()
    seen_triples: set[tuple[str, str, str]] = set()
    for item in raw_triples:
        try:
            triple = Triple.model_validate(item)
        except ValidationError:
            continue
        key = (
            triple.subject.strip().lower(),
            triple.predicate.strip().lower(),
            triple.object.strip().lower(),
        )
        if key in seen_triples:
            continue
        seen_triples.add(key)
        triple.description = triple.description or text[:240]
        triples.append(triple)
        relation = Relation(
            source=triple.subject,
            target=triple.object,
            relation=triple.predicate,
            description=triple.description or text[:240],
        )
        relation_key = (
            relation.source.strip().lower(),
            relation.target.strip().lower(),
            relation.relation.strip().lower(),
        )
        if relation_key in seen_relations:
            continue
        seen_relations.add(relation_key)
        relations.append(relation)
    return relations
