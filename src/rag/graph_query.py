from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import networkx as nx

from src.graph.storage import load_graph
from src.utils.config import get_settings
from src.utils.llm import call_llm_json, call_llm_text
from src.utils.prompts import GRAPH_RAG_ANSWER_PROMPT


def _normalize(name: str) -> str:
    return re.sub(r"\s+", " ", name).strip().lower()


def extract_query_entity(query: str) -> str:
    """Extract the primary entity from a natural language query."""
    prompt = f"""From the query below, extract the primary entity mention that could appear in a knowledge graph. Return a JSON object: {{"entity": "Entity Name"}}. Use concise canonical names. If no entity is present, return empty string.

Query: {query}"""
    payload = call_llm_json(prompt)
    entity = payload.get("entity", payload.get("entities", ""))
    if isinstance(entity, list) and entity:
        entity = entity[0]
    return entity.strip() if isinstance(entity, str) else ""


def find_node(graph: nx.MultiDiGraph, entity_name: str) -> Optional[str]:
    """Find a node in the graph by normalized fuzzy matching."""
    normalized = _normalize(entity_name)
    if not normalized:
        return None
    
    # 1. Exact match
    for node in graph.nodes():
        if _normalize(node) == normalized:
            return node
            
    # 2. Substring match
    for node in graph.nodes():
        norm_node = _normalize(node)
        if normalized in norm_node or norm_node in normalized:
            return node
            
    # 3. Word overlap match
    words = set(normalized.split())
    best_node = None
    best_overlap = 0
    for node in graph.nodes():
        node_words = set(_normalize(node).split())
        overlap = len(words & node_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_node = node
            
    if best_overlap > 0:
        return best_node
    return None


def bfs_traverse(
    graph: nx.MultiDiGraph,
    start_node: str,
    max_hops: int,
) -> tuple[str, int, list[str]]:
    """BFS traversal from start_node up to max_hops.

    Returns:
        (context_string, visited_node_count, visited_node_names)
    """
    seen_nodes: set[str] = set()
    seen_edges: set[tuple[str, str, str]] = set()
    segments: list[str] = []
    visited: list[str] = []
    frontier = [start_node]

    for _ in range(max_hops + 1):
        next_frontier: list[str] = []
        for node in frontier:
            if node in seen_nodes:
                continue
            seen_nodes.add(node)
            visited.append(node)
            node_data = graph.nodes[node]
            segments.append(
                f"- Entity: {node} | Type: {node_data.get('type', 'Unknown')} | {node_data.get('description', '')}"
            )
            for source, target, key, data in graph.edges(node, keys=True, data=True):
                relation = data.get("relation", "related_to")
                reverse_match = find_node(graph, target)
                target_name = reverse_match if reverse_match else target
                edge_tuple = (node, target_name, relation)
                if edge_tuple not in seen_edges:
                    seen_edges.add(edge_tuple)
                    segments.append(
                        f"  - Relation: {node} -> [{relation}] -> {target_name} | {data.get('description', '')}"
                    )
                if reverse_match and reverse_match not in seen_nodes:
                    next_frontier.append(reverse_match)
        frontier = next_frontier

    return "\n".join(segments), len(visited), visited


def build_context(
    query: str,
    graph: nx.MultiDiGraph | None = None,
    max_hops: int | None = None,
) -> tuple[str, int, list[str]]:
    """Build graph context from query.

    If graph is not provided, it is loaded from disk automatically.

    Returns:
        (context_string, node_count, visited_node_names)
    """
    if graph is None:
        graph = load_graph()
    max_hops = max_hops if max_hops is not None else get_settings().graph_max_hops
    entity = extract_query_entity(query)
    if not entity:
        return "", 0, []
    node = find_node(graph, entity)
    if not node:
        return "", 0, []
    context, node_count, visited = bfs_traverse(graph, node, max_hops)
    return context, node_count, visited


def answer_question(context: str, question: str) -> str:
    """Answer a question using only the provided graph context."""
    prompt = GRAPH_RAG_ANSWER_PROMPT.format(
        context=context or "No relevant graph context was found.",
        question=question,
    )
    return call_llm_text(prompt)
