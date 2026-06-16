"""ChromaDB vector store management."""

from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from backend.ingestion import IngestedChunk
from backend.logger import ensure_directory, get_logger
from backend.utils import reset_directory

logger = get_logger(__name__)


def get_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    """Create the local sentence-transformers embedding model."""
    return HuggingFaceEmbeddings(model_name=model_name)


def load_vectorstore(chroma_path: Path, embedding_model: str) -> Chroma:
    """Load or create the persistent Chroma vector store."""
    ensure_directory(chroma_path)
    return Chroma(
        persist_directory=str(chroma_path),
        embedding_function=get_embeddings(embedding_model),
        collection_name="self_healing_rag",
    )


def indexed_hashes(vectorstore: Chroma) -> set[str]:
    """Return hashes already stored in Chroma metadata."""
    try:
        data = vectorstore.get(include=["metadatas"])
    except Exception:
        logger.exception("Impossible de lire les métadonnées Chroma.")
        return set()
    hashes: set[str] = set()
    for metadata in data.get("metadatas", []) or []:
        if metadata and metadata.get("file_hash"):
            hashes.add(str(metadata["file_hash"]))
    return hashes


def add_chunks(vectorstore: Chroma, chunks: list[IngestedChunk]) -> int:
    """Add chunks to Chroma while avoiding duplicate chunk ids."""
    if not chunks:
        return 0

    texts = [chunk.text for chunk in chunks]
    metadatas = [chunk.metadata for chunk in chunks]
    ids = [str(chunk.metadata["chunk_id"]) for chunk in chunks]
    vectorstore.add_texts(texts=texts, metadatas=metadatas, ids=ids)
    vectorstore.persist()
    return len(chunks)


def reset_index(chroma_path: Path) -> None:
    """Reset the persisted Chroma index."""
    reset_directory(chroma_path)
