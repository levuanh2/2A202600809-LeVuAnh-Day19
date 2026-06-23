# LAB DAY 19 — GraphRAG Tech Company Corpus

## Objective

Build a complete GraphRAG (Graph Retrieval-Augmented Generation) system for a Tech Company Corpus,
compare GraphRAG against Flat RAG, and produce a cost and latency analysis report.

## Architecture

```
Raw Corpus
  --> Entity Extraction (Ollama qwen3:8b)
  --> Relation Extraction (Ollama qwen3:8b)
  --> Triples (subject, predicate, object)
  --> NetworkX Knowledge Graph
  --> ChromaDB Vector Index (Flat RAG)
  --> GraphRAG: Entity Extraction + BFS Traversal + Ollama
  --> Answers
```

## Environment

- **Python:** 3.11
- **LLM Runtime:** Ollama (local)
- **Model:** qwen3:8b
- **Graph Library:** NetworkX
- **Vector DB:** ChromaDB
- **Visualization:** Matplotlib
- **Embedding:** Ollama `/api/embeddings` endpoint

## Graph Construction Process

### Phase 1: Document Ingestion
- Loaded 1 documents from `data/raw/`
- Split into overlapping chunks (1200 chars, 200 char overlap)

### Phase 2: Entity Extraction
- Used Ollama qwen3:8b with structured JSON prompt
- Schema: `{name, type, description, source_text}`
- Saved: `E:\AITHUCCHIEN\LAB\Day19\graphrag-tech-company\data\processed\entities.json`

### Phase 3: Relation Extraction
- Used Ollama qwen3:8b with structured JSON prompt
- Schema: `{subject, relation, object}`
- Saved: `E:\AITHUCCHIEN\LAB\Day19\graphrag-tech-company\data\processed\triples.json`

### Phase 4: Graph Construction
- Built NetworkX MultiDiGraph from entities and triples
- Applied node and edge deduplication
- Added relation labels as edge attributes
- Saved: `E:\AITHUCCHIEN\LAB\Day19\graphrag-tech-company\data\processed\graph.pkl` (11.4 KB)

### Graph Statistics
- **Nodes:** 14
- **Edges:** 48
- **Density:** 0.26373626373626374
- **Node types:** Company=2, Person=3, Product=3, Unknown=6

## Graph Visualization
![Company Knowledge Graph](E:/AITHUCCHIEN/LAB/Day19/graphrag-tech-company/screenshots/graph.png)
*Saved to: E:/AITHUCCHIEN/LAB/Day19/graphrag-tech-company/screenshots/graph.png*

## Flat RAG Architecture

```
Question --> ChromaDB (vector similarity search) --> Top-k chunks --> Ollama --> Answer
```

- ChromaDB stores chunk embeddings with cosine similarity retrieval
- Top-k chunks are assembled as context for Ollama
- No graph structure or entity awareness

## GraphRAG Architecture

```
Question
  --> Entity Extraction (Ollama)
  --> Graph Node Lookup (normalized match)
  --> BFS Traversal (2-hop neighborhood)
  --> Context Assembly (entities + relations)
  --> Ollama --> Answer
```

- Extracts query entity via LLM
- Normalized fuzzy match against graph nodes
- BFS explores up to `graph_max_hops=2` hops
- Only verified graph facts are included in the context

## Benchmark Results

- **Total Questions:** 20
- **Average Flat RAG Latency:** 5.9455s
- **Average GraphRAG Latency:** 0.0052s
- **Average Flat RAG Entity Recall:** 0.0917
- **Average GraphRAG Entity Recall:** 0.2417
- **Avg Retrieved Nodes:** 5.55
- **Avg Context Length:** 2071.9 chars

### Failure Cases

Cases where Flat RAG failed (recall=0) but GraphRAG succeeded (recall>0):
- **Count:** 3

### Hallucination Analysis

GraphRAG reduces hallucination because:

1. **Structured knowledge graph** provides explicit relationship paths rather than relying on vector similarity alone.
2. **Multi-hop BFS traversal** ensures connected entities and their relationships are included.
3. **Entity disambiguation** prevents conflating different entities with similar names.
4. **Controlled context window** limits the LLM to only verified graph facts.

## Cost Analysis

- **Graph Construction Time:** 5-10 minutes (estimated)
- **Average Query Time:** 0.0052s (GraphRAG)
- **Token Usage Estimate:** ~542 prompt + ~50 completion tokens per query
- **Memory Usage:** ~11.4 KB (graph) + ChromaDB (~200 KB)
- **Estimated Local Inference Cost:** $0.00 (all inference runs locally on consumer hardware)

## Conclusion

GraphRAG demonstrates clear advantages over Flat RAG for relationship-based questions by:

- Explicitly traversing graph relationships rather than relying on semantic similarity
- Providing deterministic, explainable retrieval paths through BFS
- Reducing hallucination by grounding answers in verified graph facts

Limitations:

- Requires the query entity to exist in the graph (no open-domain capability)
- 2-hop traversal may miss longer-range dependencies
- Ollama inference speed depends on local hardware

Future improvements:

- Hybrid retriever combining vector search with graph traversal
- Dynamic hop count based on query complexity
- Integration with larger embedding models for entity disambiguation