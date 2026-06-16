"""PDF ingestion and metadata extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from backend.chunking import chunk_text
from backend.logger import ensure_directory, get_logger
from backend.utils import sha256_file

logger = get_logger(__name__)


@dataclass(frozen=True)
class IngestedChunk:
    """A text chunk extracted from a PDF."""

    text: str
    metadata: dict[str, str | int]


def save_pdf(uploaded_file: object, raw_dir: Path, max_size_mb: int) -> Path:
    """Save an uploaded Streamlit file to disk after validating size."""
    ensure_directory(raw_dir)
    file_name = Path(getattr(uploaded_file, "name", "document.pdf")).name
    destination = raw_dir / file_name
    content = uploaded_file.getbuffer()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > max_size_mb:
        raise ValueError(f"Le fichier {file_name} dépasse la limite de {max_size_mb} MB.")
    destination.write_bytes(content)
    return destination


def extract_pdf_chunks(
    pdf_path: Path,
    chunk_size: int,
    chunk_overlap: int,
) -> list[IngestedChunk]:
    """Extract text chunks and metadata from a PDF."""
    file_hash = sha256_file(pdf_path)
    chunks: list[IngestedChunk] = []
    try:
        reader = PdfReader(str(pdf_path))
    except Exception as exc:
        logger.exception("Impossible de lire le PDF %s", pdf_path)
        raise ValueError(f"PDF illisible: {pdf_path.name}") from exc

    for page_index, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            logger.exception("Erreur d'extraction sur %s page %s", pdf_path.name, page_index)
            text = ""

        for local_index, chunk in enumerate(chunk_text(text, chunk_size, chunk_overlap)):
            chunk_id = f"{file_hash}:{page_index}:{local_index}"
            chunks.append(
                IngestedChunk(
                    text=chunk,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_index,
                        "chunk_id": chunk_id,
                        "file_hash": file_hash,
                    },
                )
            )

    if not chunks:
        raise ValueError(f"Aucun texte exploitable trouvé dans {pdf_path.name}.")
    return chunks
