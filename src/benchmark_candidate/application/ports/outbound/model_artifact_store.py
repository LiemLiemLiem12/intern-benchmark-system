from __future__ import annotations

from pathlib import Path
from typing import Protocol


class ModelArtifactStore(Protocol):
    """Driven port: a place where a trained model keeps its files."""

    def directory_for(self, model_name: str) -> Path:
        """Return (and create if needed) the directory owned by `model_name`."""
        ...
