"""Reset the local Chroma index."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.utils import load_config, resolve_project_path
from backend.logger import get_logger
from backend.vectorstore import reset_index

logger = get_logger(__name__)


def main() -> None:
    """Delete and recreate data/chroma."""
    config = load_config()
    chroma_path = resolve_project_path(config["paths"]["chroma_path"])
    reset_index(chroma_path)
    logger.info("Index réinitialisé: %s", chroma_path)


if __name__ == "__main__":
    main()
