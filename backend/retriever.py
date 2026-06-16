"""Document retrieval from the vector store."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from backend.logger import get_logger

if TYPE_CHECKING:
    from langchain_community.vectorstores import Chroma

logger = get_logger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk with source metadata and similarity."""

    text: str
    source: str
    page: int
    score: float
    chunk_id: str


def retrieve(
    vectorstore: "Chroma",
    question: str,
    top_k: int,
    similarity_threshold: float,
) -> list[RetrievedChunk]:
    """Retrieve relevant chunks and convert distance to a similarity score."""
    try:
        results = vectorstore.similarity_search_with_score(question, k=top_k)
    except Exception:
        logger.exception("Erreur pendant le retrieval.")
        return []

    chunks: list[RetrievedChunk] = []
    for document, distance in results:
        similarity = 1 / (1 + max(float(distance), 0.0))
        if similarity < similarity_threshold:
            continue
        metadata = document.metadata or {}
        chunks.append(
            RetrievedChunk(
                text=document.page_content,
                source=str(metadata.get("source", "source inconnue")),
                page=int(metadata.get("page", 0) or 0),
                score=similarity,
                chunk_id=str(metadata.get("chunk_id", "")),
            )
        )
    return chunks
