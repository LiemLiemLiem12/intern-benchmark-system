from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from benchmark_candidate.domain.errors import InvalidPredictionError
from benchmark_candidate.domain.model.decision import N_CLASSES, Decision

_SUM_TOLERANCE = 1e-4


@dataclass(frozen=True)
class Prediction:
    """Class probabilities in canonical `Decision` order. Every model returns this."""

    candidate_id: str
    probabilities: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.probabilities) != N_CLASSES:
            raise InvalidPredictionError(
                f"{self.candidate_id}: expected {N_CLASSES} probabilities, got {len(self.probabilities)}"
            )
        if any(math.isnan(p) or p < 0.0 for p in self.probabilities):
            raise InvalidPredictionError(f"{self.candidate_id}: probabilities must be finite and >= 0")
        total = sum(self.probabilities)
        if abs(total - 1.0) > _SUM_TOLERANCE:
            raise InvalidPredictionError(f"{self.candidate_id}: probabilities sum to {total}, expected 1")

    @property
    def decision(self) -> Decision:
        best = max(range(N_CLASSES), key=lambda i: (self.probabilities[i], -i))
        return Decision(best)

    @classmethod
    def from_scores(cls, candidate_id: str, scores: Sequence[float]) -> "Prediction":
        """Normalise non-negative scores so that they sum to 1."""
        scores = tuple(float(s) for s in scores)
        if any(math.isnan(s) or s < 0.0 for s in scores):
            raise InvalidPredictionError(f"{candidate_id}: scores must be finite and >= 0")
        total = sum(scores)
        if total <= 0.0:
            raise InvalidPredictionError(f"{candidate_id}: scores sum to zero")
        return cls(candidate_id, tuple(s / total for s in scores))
