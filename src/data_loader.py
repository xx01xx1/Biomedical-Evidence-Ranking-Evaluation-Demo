"""Data loading utilities for the demo project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def load_json(path: Path) -> list[dict[str, Any]]:
    """Load a JSON list from disk."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_queries() -> list[dict[str, Any]]:
    """Load demo biomedical research queries."""
    return load_json(DATA_DIR / "queries.json")


def load_evidence_samples() -> list[dict[str, Any]]:
    """Load demo biomedical evidence snippets."""
    return load_json(DATA_DIR / "evidence_samples.json")
