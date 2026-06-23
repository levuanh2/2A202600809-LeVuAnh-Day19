from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx


Graph = nx.MultiDiGraph


def render_graph(
    graph: Graph,
    output_path: Path | None = None,
    *,
    figsize: tuple[int, int] = (14, 10),
    node_size: int = 900,
    font_size: int = 9,
    title: str | None = None,
    max_nodes: int = 80,
) -> Path:
    destination = output_path or Path("screenshots") / "graph.png"
    destination.parent.mkdir(parents=True, exist_ok=True)

    nodes = list(graph.nodes())
    if len(nodes) > max_nodes:
        sampled = nodes[:max_nodes]
        graph = graph.subgraph(sampled).copy()

    layout = nx.spring_layout(graph, k=0.55, seed=42)
    plt.figure(figsize=figsize)
    nx.draw_networkx_edges(graph, layout, alpha=0.45, width=1.4, arrows=True, arrowsize=14)
    nx.draw_networkx_nodes(
        graph,
        layout,
        node_size=node_size,
        node_color="#6C8CBF",
        linewidths=1.2,
        edgecolors="#1F2937",
    )
    nx.draw_networkx_labels(graph, layout, font_size=font_size, font_color="#0F172A")

    edge_labels = _safe_edge_labels(graph)
    if edge_labels:
        nx.draw_networkx_edge_labels(graph, layout, edge_labels=edge_labels, font_size=8)

    summary = _summarize_graph(graph)
    summary_text = (
        f"Nodes: {summary['node_count']} | Edges: {summary['edge_count']} | Density: {summary['density']:.3f}"
    )
    plt.title(title or "Company Knowledge Graph", fontsize=14, weight="bold")
    plt.figtext(0.5, 0.01, summary_text, ha="center", fontsize=10, style="italic")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close()
    return destination


def _safe_edge_labels(graph: Graph) -> dict[tuple[str, str], str]:
    labels: dict[tuple[str, str], str] = {}
    for u, v, key, data in graph.edges(keys=True, data=True):
        label = data.get("relation")
        if label:
            pair = (u, v)
            existing = labels.get(pair)
            labels[pair] = label if existing is None else f"{existing}, {label}"
    return labels


def _summarize_graph(graph: Graph) -> dict:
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
