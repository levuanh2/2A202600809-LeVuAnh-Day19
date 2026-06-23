from __future__ import annotations

ENTITY_EXTRACTION_PROMPT = """
You are a knowledge-graph assistant.
Extract entities from the text below.
Return ONLY valid JSON.

Schema:
{{
  "entities": [
    {{
      "name": "string",
      "type": "string",
      "description": "string",
      "source_text": "string"
    }}
  ]
}}

Rules:
- Use concise canonical names.
- Types should be normalized: Person, Company, Product, Team, Event, Technology, Location.
- Include only facts directly supported by the text.
- Keep descriptions factual and short.
- Deduplicate entities by normalized name.

Text:
{text}
"""

RELATION_EXTRACTION_PROMPT = """
You are a knowledge-graph assistant.
Extract triples from the text below.
Return ONLY valid JSON.

Schema:
{{
  "triples": [
    {{
      "subject": "string",
      "relation": "string",
      "object": "string"
    }}
  ]
}}

Rules:
- relation should be a short predicate such as: founded_by, works_for, acquired, launched, leads, invests_in, located_in, part_of.
- Only include triples directly supported by the text.
- Return at most 12 triples.

Text:
{text}
"""

GRAPH_RAG_ANSWER_PROMPT = """
You are a Tech Company Knowledge Graph Assistant.

Answer ONLY using provided context.
If information is missing, say: "I cannot find this information in the graph."

Context:
{context}

Question:
{question}
"""
