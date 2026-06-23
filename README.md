# GraphRAG Tech Company Corpus

Local GraphRAG implementation powered by Ollama and ChromaDB.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Ensure Ollama is running locally:
   ```bash
   ollama run qwen3.5:9b
   ```

3. Optional environment variables:
   ```env
   OLLAMA_BASE_URL=http://localhost:11434
   OLLAMA_MODEL=qwen3.5:9b
   ```

## Commands

Build knowledge graph and index:
```bash
python main.py --build-graph
```

Query:
```bash
python main.py --query "Who founded NovaTech Industries?"
```

Benchmark (runs all 20 questions and generates reports):
```bash
python main.py --benchmark
```

Generate the final lab report:
```bash
python main.py --report
```

## Outputs

- `data/processed/entities.json`
- `data/processed/triples.json`
- `data/processed/company_graph.pkl`
- `data/processed/chroma_db/`
- `screenshots/company_graph.png`
- `benchmarks/results.csv`
- `benchmarks/comparison_report.md`
- `reports/LAB_DAY19_REPORT.md`
