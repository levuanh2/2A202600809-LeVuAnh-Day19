from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class Entity(BaseModel):
    name: str = Field(..., description="Canonical entity name")
    type: str = Field(..., description="Entity type such as Person, Company, Product, Team, Event")
    description: str = Field(..., description="One-sentence factual description")
    source_text: str = Field(..., description="Exact supporting text span")


class Relation(BaseModel):
    source: str = Field(..., description="Source entity name")
    target: str = Field(..., description="Target entity name")
    relation: str = Field(..., description="Relation predicate")
    description: str = Field(..., description="Brief description of the relation")


class Triple(BaseModel):
    subject: str
    predicate: str
    object: str
    description: Optional[str] = None


class ExtractionResult(BaseModel):
    entities: List[Entity] = Field(default_factory=list)
    relations: List[Relation] = Field(default_factory=list)
    triples: List[Triple] = Field(default_factory=list)
