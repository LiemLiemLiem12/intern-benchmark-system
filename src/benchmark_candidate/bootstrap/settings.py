from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True)
class Settings:
    project_root: Path
    processed_dir: Path
    runs_dir: Path
    seed: int
    bootstrap_resamples: int
    models: Mapping[str, Mapping[str, Any]]


def load_settings(config_path: Path) -> Settings:
    """Paths in the YAML are relative to the project root (the parent of `configs/`)."""
    config_path = Path(config_path).resolve()
    root = config_path.parent.parent
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    paths = raw.get("paths", {})
    return Settings(
        project_root=root,
        processed_dir=root / paths.get("processed_dir", "datasets/processed"),
        runs_dir=root / paths.get("runs_dir", "runs"),
        seed=int(raw.get("seed", 42)),
        bootstrap_resamples=int(raw.get("bootstrap", {}).get("resamples", 1000)),
        models=raw.get("models", {}),
    )
