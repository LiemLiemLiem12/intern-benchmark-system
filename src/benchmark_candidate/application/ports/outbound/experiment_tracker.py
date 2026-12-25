from __future__ import annotations

from typing import Protocol

from benchmark_candidate.domain.model.report import ModelEvaluation
from benchmark_candidate.domain.model.training_summary import TrainingSummary


class ExperimentTracker(Protocol):
    """Driven port: append-only log of experiments, for reproducibility in the thesis."""

    def log_training(self, summary: TrainingSummary) -> None: ...

    def log_evaluation(self, evaluation: ModelEvaluation) -> None: ...
