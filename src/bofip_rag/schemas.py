"""Structured outputs. The LLM must return JSON matching these schemas; Pydantic validates."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Answer(BaseModel):
    answer: str = Field(description="Réponse en français, 1 à 4 phrases, avec les étiquettes [S1], [S2]...")
    citations: list[str] = Field(description="Étiquettes des sources utilisées, ex. ['S1','S3']")
    refused: bool = Field(description="true si les sources ne permettent pas de répondre ou si la demande est hors périmètre")
    refusal_reason: str | None = Field(default=None)


class JudgeVerdict(BaseModel):
    verdict: Literal["correct", "partial", "incorrect"]
    rationale: str


def json_schema(model: type[BaseModel]) -> dict:
    return model.model_json_schema()
