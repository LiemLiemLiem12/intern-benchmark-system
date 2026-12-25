from __future__ import annotations

from typing import Protocol

from benchmark_candidate.domain.model.candidate import Candidate
from benchmark_candidate.domain.model.prediction import Prediction


class PredictCandidateUseCase(Protocol):
    """Driving port: score a single candidate with one registered model."""

    def execute(self, model_name: str, candidate: Candidate) -> Prediction: ...
