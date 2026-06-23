from __future__ import annotations

import re
from typing import Sequence

import networkx as nx

from src.graph.storage import load_graph
from src.utils.config import get_settings
from src.utils.llm import call_llm_json
from src.utils.prompts import GRAPH_RAG_ANSWER_PROMPT


def _normalize(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip().lower()


def extract_query_entities(query: str) -> list[str]:
    prompt = f"""
From the query below, extract the most relevant entity mentions that could appear in a knowledge graph.
Return a JSON object: {{"entities": ["Entity A", "Entity B"]}}.
Use concise canonical names. If no entity is present, return an empty list.

Query:
{query}
"""
    payload = call_llm_json(prompt)
    entities = payload.get("entities", payload.get("entity", []))
    if isinstance(entities, str):
        entities = [entities]
    return [entity.strip() for entity in entities if isinstance(entity, str) and entity.strip()]


def _collect_hop_context(graph: nx.MultiDiGraph, start_nodes: Sequence[str], max_hops: int) -> tuple[str, int]:
    from src.rag.graph_query import find_node

    seen_nodes: set[str] = set()
    seen_edges: set[tuple[str, str, str]] = set()
    segments: list[str] = []
    visited_nodes = 0

    frontier = list(start_nodes)
    for _ in range(max_hops + 1):
        next_frontier: list[str] = []
        for node in frontier:
            matched = find_node(graph, node)
            if matched is None or matched in seen_nodes:
                continue
            seen_nodes.add(matched)
            visited_nodes += 1
            node_data = graph.nodes[matched]
            segments.append(
                f"- Entity: {matched} | Type: {node_data.get('type', 'Unknown')} | {node_data.get('description', '')}"
            )
            for source, target, edge_key, edge_data in graph.edges(matched, keys=True, data=True):
                relation = edge_data.get("relation", "related_to")
                reverse_match = find_node(graph, target)
                target_name = reverse_match or target
                edge_key_tuple = (matched, target_name, relation)
                if edge_key_tuple not in seen_edges:
                    seen_edges.add(edge_key_tuple)
                    segments.append(
                        f"  - Relation: {matched} -> [{relation}] -> {target_name} | {edge_data.get('description', '')}"
                    )
                if reverse_match not in seen_nodes:
                    next_frontier.append(reverse_match or target)
        frontier = next_frontier

    return "\n".join(segments), visited_nodes


def build_graph_context(query: str, graph: nx.MultiDiGraph | None = None, max_hops: int | None = None) -> tuple[str, int]:
    settings = get_settings()
    max_hops = max_hops if max_hops is not None else settings.graph_max_hops
    graph = graph or load_graph()
    entities = extract_query_entities(query)
    if not entities:
        return "", 0
    return _collect_hop_context(graph, entities, max_hops=max_hops)


def graph_rag_answer(query: str, *, graph: nx.MultiDiGraph | None = None, max_hops: int | None = None) -> str:
    context, _ = build_graph_context(query, graph=graph, max_hops=max_hops)
    prompt = GRAPH_RAG_ANSWER_PROMPT.format(context=context or "No relevant graph context was found.", question=query)
    from src.utils.llm import call_llm_text

    return call_llm_text(prompt)
