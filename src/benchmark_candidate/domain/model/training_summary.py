from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class FitReport:
    """What a model reports back after `fit` (the use case adds timing and counts)."""

    val_macro_f1: Optional[float] = None
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrainingSummary:
    model_name: str
    n_train: int
    n_val: int
    train_seconds: float
    val_macro_f1: Optional[float]
    details: Mapping[str, Any] = field(default_factory=dict)
