from __future__ import annotations

from src.extraction.schemas import Relation, Triple


def build_triples(relations: list[Relation]) -> list[Triple]:
    triples: list[Triple] = []
    for relation in relations:
        triples.append(
            Triple(
                subject=relation.source,
                predicate=relation.relation,
                object=relation.target,
                description=relation.description,
            )
        )
    return triples
