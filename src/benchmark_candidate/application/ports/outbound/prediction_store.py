from __future__ import annotations

from typing import Protocol, Sequence

from benchmark_candidate.domain.model.prediction import Prediction
from benchmark_candidate.domain.model.split import Split


class PredictionStore(Protocol):
    """Driven port: keeps each model's predictions so they can be re-used or exported."""

    def save(self, model_name: str, split: Split, predictions: Sequence[Prediction]) -> str: ...
