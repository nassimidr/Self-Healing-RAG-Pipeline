"""Critic agent and JSON validation."""

from __future__ import annotations

import ast
import json
import re
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field, ValidationError

from backend.generator import format_context
from backend.logger import get_logger
from backend.prompts import CRITIC_PROMPT
from backend.retriever import RetrievedChunk

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama

logger = get_logger(__name__)


class CriticResult(BaseModel):
    """Strict critic output schema."""

    grounded: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    missing_information: str = ""


def _extract_json(text: str) -> str:
    """Extract the first JSON object from an LLM response."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    return match.group(0) if match else cleaned


def parse_critic_json(text: str) -> CriticResult:
    """Validate critic JSON, using a safe fallback if invalid."""
    extracted = _extract_json(text)
    try:
        payload = json.loads(extracted)
        return CriticResult.model_validate(payload)
    except (json.JSONDecodeError, ValidationError, TypeError):
        pass

    try:
        repaired = extracted.replace("true", "True").replace("false", "False").replace("null", "None")
        payload = ast.literal_eval(repaired)
        return CriticResult.model_validate(payload)
    except (SyntaxError, ValueError, ValidationError, TypeError) as exc:
        logger.error("JSON critic invalide après tentative de réparation: %s", exc)
        return CriticResult(
            grounded=False,
            confidence=0.0,
            reason="Le critic a retourné un JSON invalide.",
            missing_information="Validation JSON impossible.",
        )


def critique_answer(
    llm: "ChatOllama",
    question: str,
    chunks: list[RetrievedChunk],
    answer: str,
) -> CriticResult:
    """Ask the critic agent to validate answer grounding."""
    if not chunks:
        return CriticResult(
            grounded=False,
            confidence=0.0,
            reason="Aucun chunk pertinent n'a été récupéré.",
            missing_information="Documents insuffisants.",
        )

    from langchain_core.prompts import PromptTemplate

    prompt = PromptTemplate.from_template(CRITIC_PROMPT)
    chain = prompt | llm
    try:
        response = chain.invoke(
            {
                "question": question,
                "context": format_context(chunks),
                "answer": answer,
            }
        )
    except Exception:
        logger.exception("Erreur pendant l'appel du critic.")
        return CriticResult(
            grounded=False,
            confidence=0.0,
            reason="Erreur pendant l'évaluation du critic.",
            missing_information="Critic indisponible.",
        )
    return parse_critic_json(str(response.content))
