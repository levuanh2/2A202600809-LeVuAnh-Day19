from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.rag.chromadb_rag import ChromaFlatRAG
from src.rag.graph_rag import build_graph_context, graph_rag_answer


@dataclass(frozen=True)
class BenchmarkQuestion:
    id: str
    question: str
    expected_entities: list[str]


def load_benchmark_questions(path: Path | None = None) -> list[BenchmarkQuestion]:
    source = path or Path(__file__).resolve().parents[2] / "benchmarks" / "benchmark_questions.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    questions: list[BenchmarkQuestion] = []
    for item in payload:
        questions.append(
            BenchmarkQuestion(
                id=item["id"],
                question=item["question"],
                expected_entities=[entity.strip() for entity in item.get("expected_entities", [])],
            )
        )
    return questions


def _entity_overlap_score(answer: str, expected_entities: Sequence[str]) -> tuple[float, int, int]:
    normalized_answer = _normalize(answer)
    hits = 0
    for entity in expected_entities:
        if _normalize(entity) in normalized_answer:
            hits += 1
    precision = hits / len(expected_entities) if expected_entities else 0.0
    recall = hits / len(expected_entities) if expected_entities else 0.0
    return precision, hits, len(expected_entities)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower().strip()


def run_benchmark(
    questions: Sequence[BenchmarkQuestion],
    flat_rag: ChromaFlatRAG,
) -> pd.DataFrame:
    rows = []
    for question in questions:
        start = time.perf_counter()
        flat_answer = _query_flat(flat_rag, question.question)
        flat_latency = round(time.perf_counter() - start, 4)

        start = time.perf_counter()
        context, retrieval_nodes = build_graph_context(question.question)
        graph_context_length = len(context)
        graph_answer = graph_rag_answer(question.question)
        graph_latency = round(time.perf_counter() - start, 4)

        flat_precision, flat_hits, expected_count = _entity_overlap_score(flat_answer, question.expected_entities)
        graph_precision, graph_hits, _ = _entity_overlap_score(graph_answer, question.expected_entities)

        rows.append(
            {
                "id": question.id,
                "question": question.question,
                "expected_entities": "|".join(question.expected_entities),
                "flat_rag_answer": flat_answer,
                "graph_rag_answer": graph_answer,
                "flat_latency": flat_latency,
                "graph_latency": graph_latency,
                "flat_entity_hits": flat_hits,
                "graph_entity_hits": graph_hits,
                "expected_entity_count": expected_count,
                "flat_entity_recall": round(flat_precision, 4),
                "graph_entity_recall": round(graph_precision, 4),
                "graph_retrieval_nodes": retrieval_nodes,
                "graph_context_length": graph_context_length,
            }
        )
    return pd.DataFrame(rows)


def _query_flat(flat_rag: ChromaFlatRAG, query: str) -> str:
    passages = flat_rag.query(query)
    if not passages:
        return "No relevant context found."
    context = "\n".join(passages)
    prompt = f"""You are a Tech Company Assistant.

Answer ONLY using provided context.
If information is missing, say: "I cannot find this information."

Context:
{context}

Question:
{query}
"""
    from src.utils.llm import call_llm_text
    return call_llm_text(prompt)


def save_report(df: pd.DataFrame, path: Path | None = None) -> Path:
    destination = path or Path(__file__).resolve().parents[2] / "benchmarks" / "results.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "flat_entity_recall_mean": round(df["flat_entity_recall"].mean(), 4),
        "graph_entity_recall_mean": round(df["graph_entity_recall"].mean(), 4),
        "flat_latency_mean": round(df["flat_latency"].mean(), 4),
        "graph_latency_mean": round(df["graph_latency"].mean(), 4),
        "flat_entity_hits_total": int(df["flat_entity_hits"].sum()),
        "graph_entity_hits_total": int(df["graph_entity_hits"].sum()),
        "expected_entity_count_total": int(df["expected_entity_count"].sum()),
        "graph_retrieval_nodes_mean": round(df["graph_retrieval_nodes"].mean(), 4),
        "graph_context_length_mean": round(df["graph_context_length"].mean(), 4),
    }
    with destination.open("w", encoding="utf-8") as handle:
        handle.write("# Benchmark Summary\n")
        for key, value in summary.items():
            handle.write(f"# {key}: {value}\n")
        df.to_csv(handle, index=False)
    return destination
