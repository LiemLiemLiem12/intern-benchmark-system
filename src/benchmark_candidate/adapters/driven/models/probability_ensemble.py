"""Equal-weight probability ensemble adapter combining precomputed member predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from benchmark_candidate.adapters.driven.models.precomputed_predictions import PrecomputedPredictionsModel
from benchmark_candidate.domain.model.candidate import Candidate
from benchmark_candidate.domain.model.decision import N_CLASSES
from benchmark_candidate.domain.model.prediction import Prediction


class ProbabilityEnsembleModel:
    """Averages predicted class probabilities equally across precomputed member models."""

    def __init__(self, name: str, member_prediction_files: Sequence[Sequence[Path]]) -> None:
        if not member_prediction_files:
            raise ValueError(f"Ensemble '{name}' requires at least one member.")
        self.name = name
        self._members = [
            PrecomputedPredictionsModel(name=f"{name}_member_{idx}", prediction_files=files)
            for idx, files in enumerate(member_prediction_files)
        ]

    def predict(self, candidates: Sequence[Candidate]) -> list[Prediction]:
        """Return normalized mean probabilities across all configured members."""
        if not candidates:
            return []
        member_preds = [member.predict(candidates) for member in self._members]
        n_members = float(len(member_preds))
        combined: list[Prediction] = []
        for idx, candidate in enumerate(candidates):
            avg_scores = [
                sum(preds[idx].probabilities[c] for preds in member_preds) / n_members
                for c in range(N_CLASSES)
            ]
            combined.append(Prediction.from_scores(candidate.candidate_id, avg_scores))
        return combined
