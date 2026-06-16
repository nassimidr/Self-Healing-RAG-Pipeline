"""Answer generation agent."""

from __future__ import annotations

from typing import TYPE_CHECKING

from backend.prompts import GENERATOR_PROMPT
from backend.retriever import RetrievedChunk

if TYPE_CHECKING:
    from langchain_ollama import ChatOllama


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks for prompts."""
    if not chunks:
        return "Aucun contexte disponible."
    parts = []
    for index, chunk in enumerate(chunks, start=1):
        parts.append(
            f"[{index}] Source: {chunk.source}, page {chunk.page}, score {chunk.score:.3f}\n{chunk.text}"
        )
    return "\n\n".join(parts)


def build_llm(model: str, temperature: float, base_url: str | None = None) -> "ChatOllama":
    """Create the local Ollama chat model."""
    from langchain_ollama import ChatOllama

    kwargs = {"model": model, "temperature": temperature}
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOllama(**kwargs)


def generate_answer(
    llm: "ChatOllama",
    question: str,
    chunks: list[RetrievedChunk],
) -> str:
    """Generate a French answer grounded in retrieved chunks."""
    from langchain_core.prompts import PromptTemplate

    prompt = PromptTemplate.from_template(GENERATOR_PROMPT)
    chain = prompt | llm
    response = chain.invoke({"question": question, "context": format_context(chunks)})
    return str(response.content).strip()
