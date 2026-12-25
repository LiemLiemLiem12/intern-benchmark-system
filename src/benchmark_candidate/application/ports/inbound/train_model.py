from __future__ import annotations

from typing import Protocol

from benchmark_candidate.domain.model.training_summary import TrainingSummary


class TrainModelUseCase(Protocol):
    """Driving port: fit one registered model and persist its artifacts."""

    def execute(self, model_name: str) -> TrainingSummary: ...
