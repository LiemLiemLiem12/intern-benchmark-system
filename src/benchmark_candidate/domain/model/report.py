from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

from benchmark_candidate.domain.model.split import Split


@dataclass(frozen=True)
class Metrics:
    n: int
    accuracy: float
    macro_f1: float
    weighted_f1: float
    f1_per_class: tuple[float, ...]
    confusion: tuple[tuple[int, ...], ...]  # rows = true class, cols = predicted class


@dataclass(frozen=True)
class ModelEvaluation:
    model_name: str
    split: Split
    overall: Metrics
    macro_f1_ci: Optional[tuple[float, float]]
    slices: Mapping[str, Metrics] = field(default_factory=dict)
    predict_seconds: float = 0.0


@dataclass(frozen=True)
class EvaluationReport:
    split: Split
    evaluations: tuple[ModelEvaluation, ...]
