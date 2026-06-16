"""Shared utility helpers."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FALLBACK_ANSWER = "Je n'ai pas assez d'informations dans les documents pour répondre."


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load the YAML configuration file."""
    path = config_path or PROJECT_ROOT / "config" / "settings.yaml"
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    return data


def resolve_project_path(relative_path: str) -> Path:
    """Resolve a project-relative path."""
    return PROJECT_ROOT / relative_path


def sha256_file(path: Path) -> str:
    """Compute the SHA256 hash of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reset_directory(path: Path) -> None:
    """Delete and recreate a directory."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
