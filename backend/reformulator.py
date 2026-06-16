"""Question reformulation agent."""

from __future__ import annotations

from typing import TYPE_CHECKING

from backend.prompts import REFORMULATOR_PROMPT

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama


def reformulate_question(llm: "ChatOllama", question: str, reason: str) -> str:
    """Reformulate a question without changing its meaning."""
    from langchain_core.prompts import PromptTemplate

    prompt = PromptTemplate.from_template(REFORMULATOR_PROMPT)
    chain = prompt | llm
    response = chain.invoke({"question": question, "reason": reason})
    reformulated = str(response.content).strip().strip('"')
    return reformulated or question
