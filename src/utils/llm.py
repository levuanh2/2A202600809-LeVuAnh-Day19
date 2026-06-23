from __future__ import annotations

import json

from src.utils.ollama_client import generate


def get_provider():
    from src.utils.ollama_client import OllamaProvider
    return OllamaProvider()


def call_llm_json(prompt: str) -> dict:
    raw = generate(prompt)
    try:
        from src.utils.ollama_client import _clean_json_string
        cleaned = _clean_json_string(raw)
        return json.loads(cleaned)
    except Exception:
        return {}


def call_llm_text(prompt: str) -> str:
    return generate(prompt)
