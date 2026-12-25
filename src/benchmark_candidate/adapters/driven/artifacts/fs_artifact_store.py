from __future__ import annotations

from pathlib import Path


class FsModelArtifactStore:
    """Each model owns `<runs>/artifacts/<model_name>/`."""

    def __init__(self, runs_dir: Path) -> None:
        self._root = Path(runs_dir) / "artifacts"

    def directory_for(self, model_name: str) -> Path:
        directory = self._root / model_name
        directory.mkdir(parents=True, exist_ok=True)
        return directory
