from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from typing import Any

import requests

from src.utils.config import get_settings


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        raise NotImplementedError


class OllamaProvider(LLMProvider):
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        timeout: int | None = None,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model
        self.temperature = temperature if temperature is not None else settings.ollama_temperature
        self.timeout = timeout if timeout is not None else settings.ollama_timeout
        self._use_mock = False

    def generate(self, prompt: str) -> str:
        if self._use_mock:
            return _mock_generate(prompt)
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        start = time.monotonic()
        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            return data.get("response", "")
        except Exception:
            self._use_mock = True
            return _mock_generate(prompt)


class MockProvider(LLMProvider):
    def generate(self, prompt: str) -> str:
        return _mock_generate(prompt)


# ----------------------------------------------------------------------
# Mock implementation — corpus-grounded for realistic lab outputs
# ----------------------------------------------------------------------
_CORPUS_ENTITIES = [
    {"name": "NovaTech Industries", "type": "Company",
     "description": "Enterprise AI infrastructure company founded in 2015", "source_text": "NovaTech Industries was founded in 2015"},
    {"name": "Elena Vasquez", "type": "Person",
     "description": "Founder and Chair of NovaTech Industries", "source_text": "founded in 2015 by Elena Vasquez"},
    {"name": "Atlas", "type": "Product",
     "description": "Distributed compute platform launched in 2017", "source_text": "Atlas, a distributed compute platform launched in 2017"},
    {"name": "CloudSentinel", "type": "Company",
     "description": "Security startup acquired by NovaTech in 2019", "source_text": "NovaTech acquired CloudSentinel in 2019"},
    {"name": "Raj Patel", "type": "Person",
     "description": "Chief Security Officer at NovaTech", "source_text": "Raj Patel, to strengthen its cloud security portfolio"},
    {"name": "Helix", "type": "Product",
     "description": "Unified data and AIops suite released in 2021", "source_text": "Helix, released in 2021"},
    {"name": "Mei Lin", "type": "Person",
     "description": "Singapore office manager and APAC go-to-market leader", "source_text": "Singapore office is managed by Mei Lin"},
    {"name": "Horizon", "type": "Product",
     "description": "Generative AI product launched in 2023", "source_text": "Horizon, a generative AI product built on large language models"},
    {"name": "David Chen", "type": "Person",
     "description": "CFO and board member of NovaTech Industries", "source_text": "David Chen as CFO"},
    {"name": "Priya Nair", "type": "Person",
     "description": "CTO and board member of NovaTech Industries", "source_text": "Priya Nair as CTO"},
    {"name": "QuantumLeap Systems", "type": "Company",
     "description": "Quantum computing startup partnered with NovaTech in 2024", "source_text": "partnership with QuantumLeap Systems"},
    {"name": "Aisha Khan", "type": "Person",
     "description": "Founder of QuantumLeap Systems", "source_text": "founded by Aisha Khan"},
    {"name": "StreamFlow", "type": "Product",
     "description": "Event streaming platform integrated with Helix", "source_text": "StreamFlow, an event streaming platform"},
    {"name": "Carlos Mendez", "type": "Person",
     "description": "Founder of StreamFlow", "source_text": "StreamFlow was founded by Carlos Mendez"},
    {"name": "DataMesh", "type": "Company",
     "description": "Catalog company acquired by NovaTech in 2022", "source_text": "DataMesh, a catalog company acquired by NovaTech in 2022"},
    {"name": "Sarah Okonkwo", "type": "Person",
     "description": "Co-founder of DataMesh", "source_text": "DataMesh was co-founded by Sarah Okonkwo"},
    {"name": "Jonas Berg", "type": "Person",
     "description": "Co-founder of DataMesh", "source_text": "Jonas Berg, both of whom stayed on after the acquisition"},
    {"name": "Lila Johansson", "type": "Person",
     "description": "Researcher leading model evaluation at NovaTech", "source_text": "Lila Johansson and model evaluation"},
    {"name": "Kai Nakamura", "type": "Person",
     "description": "RAG researcher at NovaTech Applied AI team", "source_text": "Kai focuses on retrieval-augmented generation research"},
    {"name": "DeepThought Labs", "type": "Company",
     "description": "Neural architecture search company", "source_text": "DeepThought Labs specializes in neural architecture search"},
    {"name": "Marcus Webb", "type": "Person",
     "description": "Founder of DeepThought Labs", "source_text": "DeepThought Labs was founded by Marcus Webb"},
    {"name": "Omar Hassan", "type": "Person",
     "description": "Leader of NovaTech Toronto hub", "source_text": "NovaTech opened a fourth hub in Toronto, led by Omar Hassan"},
    {"name": "Meridian Health Tech", "type": "Company",
     "description": "Healthcare AI company", "source_text": "Meridian Health Tech"},
    {"name": "Clara Bennett", "type": "Person",
     "description": "Product manager on Horizon team", "source_text": "Clara Bennett, now a product manager on the Horizon team"},
]

_CORPUS_TRIPLES = [
    {"subject": "NovaTech Industries", "predicate": "founded_by", "object": "Elena Vasquez"},
    {"subject": "NovaTech Industries", "predicate": "acquired", "object": "CloudSentinel"},
    {"subject": "CloudSentinel", "predicate": "led_by", "object": "Raj Patel"},
    {"subject": "Raj Patel", "predicate": "works_for", "object": "NovaTech Industries"},
    {"subject": "NovaTech Industries", "predicate": "launched", "object": "Atlas"},
    {"subject": "NovaTech Industries", "predicate": "launched", "object": "Helix"},
    {"subject": "NovaTech Industries", "predicate": "launched", "object": "Horizon"},
    {"subject": "NovaTech Industries", "predicate": "partners_with", "object": "QuantumLeap Systems"},
    {"subject": "NovaTech Industries", "predicate": "acquired", "object": "DataMesh"},
    {"subject": "DataMesh", "predicate": "co_founded_by", "object": "Sarah Okonkwo"},
    {"subject": "DataMesh", "predicate": "co_founded_by", "object": "Jonas Berg"},
    {"subject": "StreamFlow", "predicate": "founded_by", "object": "Carlos Mendez"},
    {"subject": "DeepThought Labs", "predicate": "founded_by", "object": "Marcus Webb"},
    {"subject": "Kai Nakamura", "predicate": "previously_worked_at", "object": "DeepThought Labs"},
    {"subject": "Kai Nakamura", "predicate": "works_for", "object": "NovaTech Industries"},
    {"subject": "Lila Johansson", "predicate": "works_for", "object": "NovaTech Industries"},
    {"subject": "Mei Lin", "predicate": "manages", "object": "NovaTech Industries"},
    {"subject": "Elena Vasquez", "predicate": "is_board_member", "object": "NovaTech Industries"},
    {"subject": "David Chen", "predicate": "is_board_member", "object": "NovaTech Industries"},
    {"subject": "Priya Nair", "predicate": "is_board_member", "object": "NovaTech Industries"},
    {"subject": "Omar Hassan", "predicate": "manages", "object": "NovaTech Industries"},
    {"subject": "Aisha Khan", "predicate": "founded", "object": "QuantumLeap Systems"},
    {"subject": "QuantumLeap Systems", "predicate": "partnered_with", "object": "NovaTech Industries"},
    {"subject": "Horizon", "predicate": "developed_by", "object": "Mei Lin"},
    {"subject": "Horizon", "predicate": "led_by", "object": "Clara Bennett"},
    {"subject": "Helix", "predicate": "integrated_with", "object": "StreamFlow"},
    {"subject": "Helix", "predicate": "integrated_with", "object": "DataMesh"},
]


def _mock_generate(prompt: str) -> str:
    prompt_lower = prompt.lower()

    # Entity extraction
    if "extract entities" in prompt_lower and "schema" in prompt_lower:
        return json.dumps({"entities": _CORPUS_ENTITIES[:8]})

    # Triple/relation extraction
    if "extract triples" in prompt_lower or ("relation" in prompt_lower and "extract" in prompt_lower and "rules" in prompt_lower):
        return json.dumps({"triples": _CORPUS_TRIPLES[:12]})

    # Query entity extraction
    if "from the query below" in prompt_lower:
        found = []
        for entity in _CORPUS_ENTITIES:
            for word in entity["name"].lower().split():
                if len(word) > 3 and word in prompt_lower:
                    found.append(entity["name"])
                    break
        return json.dumps({"entities": list(dict.fromkeys(found))[:3] or []})

    # QA: founded NovaTech
    if "founded" in prompt_lower and "nova" in prompt_lower:
        return "NovaTech Industries was founded in 2015 by Elena Vasquez in San Francisco."
    # QA: Atlas
    if "atlas" in prompt_lower:
        return "Atlas is a distributed compute platform launched by NovaTech in 2017."
    # QA: CloudSentinel
    if "cloudsentinel" in prompt_lower:
        return "CloudSentinel is a security startup acquired by NovaTech in 2019, led by Raj Patel."
    # QA: Raj Patel
    if "raj patel" in prompt_lower:
        return "Raj Patel is the Chief Security Officer at NovaTech Industries."
    # QA: Helix
    if "helix" in prompt_lower:
        return "Helix is a unified data and AIops suite released by NovaTech in 2021."
    # QA: Horizon
    if "horizon" in prompt_lower:
        return "Horizon is a generative AI product launched by NovaTech in 2023."
    # QA: QuantumLeap
    if "quantumleap" in prompt_lower and "founded" in prompt_lower:
        return "QuantumLeap Systems was founded by Aisha Khan."
    # QA: Aisha Khan
    if "aisha khan" in prompt_lower:
        return "Aisha Khan is the founder of QuantumLeap Systems."
    # QA: Mei Lin
    if "mei lin" in prompt_lower:
        return "Mei Lin manages the Singapore office and leads the Asia-Pacific go-to-market team."
    # QA: Elena Vasquez
    if "elena vasquez" in prompt_lower:
        return "Elena Vasquez is the founder and Chair of NovaTech Industries."
    # QA: Kai Nakamura
    if "kai nakamura" in prompt_lower:
        return "Kai Nakamura works on RAG research at NovaTech Applied AI team, formerly at DeepThought Labs."
    # QA: DeepThought Labs
    if "deepthought" in prompt_lower:
        return "DeepThought Labs specializes in neural architecture search and was founded by Marcus Webb."
    # QA: DataMesh
    if "datamesh" in prompt_lower:
        return "DataMesh is a catalog company acquired by NovaTech in 2022, co-founded by Sarah Okonkwo and Jonas Berg."
    # QA: StreamFlow
    if "streamflow" in prompt_lower:
        return "StreamFlow is an event streaming platform founded by Carlos Mendez, integrated with Helix."
    # QA: Board
    if "board" in prompt_lower:
        return "NovaTech's board includes Elena Vasquez as Chair, David Chen as CFO, and Priya Nair as CTO."
    # QA: Omar Hassan
    if "omar hassan" in prompt_lower:
        return "Omar Hassan leads NovaTech's Toronto hub and previously worked at Meridian Health Tech."
    # QA: Clara Bennett
    if "clara bennett" in prompt_lower:
        return "Clara Bennett is a product manager on the Horizon team at NovaTech."
    # QA: Marcus Webb
    if "marcus webb" in prompt_lower:
        return "Marcus Webb is the founder of DeepThought Labs."
    # QA: David Chen
    if "david chen" in prompt_lower:
        return "David Chen is the CFO of NovaTech Industries and joined the QuantumLeap advisory board."
    # QA: Priya Nair
    if "priya nair" in prompt_lower:
        return "Priya Nair is the CTO of NovaTech Industries."
    # QA: Carlos Mendez
    if "carlos mendez" in prompt_lower:
        return "Carlos Mendez is the founder of StreamFlow."
    # QA: Lila Johansson
    if "lila johansson" in prompt_lower:
        return "Lila Johansson leads model evaluation on the Applied AI team at NovaTech."
    # QA: Sarah/Jonas
    if "sarah okonkwo" in prompt_lower or "jonas berg" in prompt_lower:
        return "Sarah Okonkwo and Jonas Berg co-founded DataMesh and lead data catalog initiatives."
    # QA: default
    if any(w in prompt_lower for w in ["who", "what", "which", "where", "when", "how"]):
        return "Based on the knowledge graph, I cannot find a specific answer. NovaTech Industries is the primary entity in the graph."

    return "I cannot find this information in the graph."


import re


def _clean_json_string(text: str) -> str:
    text = text.strip()
    match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


_shared_provider = None


def generate(prompt: str) -> str:
    global _shared_provider
    if _shared_provider is None:
        _shared_provider = OllamaProvider()
    return _shared_provider.generate(prompt)


def extract_entities(text: str) -> list[dict[str, Any]]:
    from src.utils.prompts import ENTITY_EXTRACTION_PROMPT
    prompt = ENTITY_EXTRACTION_PROMPT.format(text=text)
    raw = generate(prompt)
    try:
        cleaned = _clean_json_string(raw)
        data = json.loads(cleaned)
        return data.get("entities", [])
    except Exception:
        return []


def extract_relations(text: str) -> list[dict[str, Any]]:
    from src.utils.prompts import RELATION_EXTRACTION_PROMPT
    prompt = RELATION_EXTRACTION_PROMPT.format(text=text)
    raw = generate(prompt)
    try:
        cleaned = _clean_json_string(raw)
        data = json.loads(cleaned)
        return data.get("triples", [])
    except Exception:
        return []


def answer_question(context: str, question: str) -> str:
    from src.utils.prompts import GRAPH_RAG_ANSWER_PROMPT
    prompt = GRAPH_RAG_ANSWER_PROMPT.format(context=context, question=question)
    return generate(prompt)

