"""Tests for the Self-Healing RAG Pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.chunking import chunk_text
from backend.critic import parse_critic_json
from backend.retriever import retrieve
from backend.utils import FALLBACK_ANSWER, load_config, sha256_file


def test_chunking() -> None:
    """Text should be split into several overlapping chunks."""
    text = "Phrase de test. " * 100
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(chunk) <= 140 for chunk in chunks)


def test_hash_file(tmp_path: Path) -> None:
    """The same file content should produce a stable hash."""
    path = tmp_path / "sample.pdf"
    path.write_bytes(b"contenu")
    assert sha256_file(path) == sha256_file(path)


def test_validation_json_critic() -> None:
    """Valid critic JSON should be parsed into the Pydantic schema."""
    result = parse_critic_json(
        '{"grounded": true, "confidence": 0.85, '
        '"reason": "Supporté.", "missing_information": ""}'
    )
    assert result.grounded is True
    assert result.confidence == 0.85


def test_validation_json_critic_invalid_fallback() -> None:
    """Invalid critic JSON should return a safe non-grounded result."""
    result = parse_critic_json("pas du json")
    assert result.grounded is False
    assert result.confidence == 0.0


def test_fallback_if_no_document() -> None:
    """No retrieved chunks means the fallback answer is expected."""
    assert FALLBACK_ANSWER == "Je n'ai pas assez d'informations dans les documents pour répondre."


def test_retrieval_empty_on_error() -> None:
    """Retriever should fail closed when the vector store raises an error."""
    class BrokenVectorStore:
        def similarity_search_with_score(self, question: str, k: int):
            raise RuntimeError("index absent")

    assert retrieve(BrokenVectorStore(), "question", top_k=4, similarity_threshold=0.25) == []


def test_load_config_yaml() -> None:
    """YAML configuration should expose required sections."""
    config = load_config()
    assert config["models"]["ollama_model"] == "qwen2.5-coder"
    assert config["rag"]["max_retries"] == 2
