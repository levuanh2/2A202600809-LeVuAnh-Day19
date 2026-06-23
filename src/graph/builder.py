from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

import networkx as nx

from src.extraction.schemas import Entity, Relation, Triple


Graph = nx.MultiDiGraph


def build_graph(
    entities: Iterable[Entity],
    relations: Iterable[Relation],
    triples: Iterable[Triple] | None = None,
) -> Graph:
    graph = Graph()
    for entity in entities:
        graph.add_node(
            entity.name,
            type=entity.type,
            description=entity.description,
            source_text=entity.source_text,
        )
    for relation in relations:
        graph.add_edge(
            relation.source,
            relation.target,
            relation=relation.relation,
            description=relation.description,
            source_text=relation.description,
        )
    if triples:
        for triple in triples:
            graph.add_edge(
                triple.subject,
                triple.object,
                relation=triple.predicate,
                description=triple.description or "",
                source_text=triple.description or "",
            )
    return graph


def summarize_graph(graph: Graph) -> dict[str, Any]:
    node_types = Counter(dict(graph.nodes(data="type", default="Unknown")).values())
    relation_counts = Counter(
        edge_data.get("relation", "unknown")
        for _, _, edge_data in graph.edges(data=True)
    )
    return {
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
        "node_types": dict(node_types),
        "relation_counts": dict(relation_counts),
        "density": nx.density(graph),
        "is_directed": graph.is_directed(),
    }
