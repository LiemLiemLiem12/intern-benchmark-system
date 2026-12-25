from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

from benchmark_candidate.adapters.driven.persistence.prediction_columns import ID_COLUMN, PROBABILITY_COLUMNS
from benchmark_candidate.application.errors import ModelArtifactMissingError
from benchmark_candidate.domain.model.candidate import Candidate
from benchmark_candidate.domain.model.prediction import Prediction


class PrecomputedPredictionsModel:
    """A ScoringModel that replays predictions exported elsewhere (e.g. from Colab).

    It is NOT Trainable, so the benchmark scores it without any fitting step.
    Expected columns: candidate_id, p_end_no_offer, p_extend_internship, p_convert_fulltime.
    """

    def __init__(self, name: str, prediction_files: Sequence[Path]) -> None:
        self.name = name
        self._files = [Path(p) for p in prediction_files]
        self._index: dict[str, Prediction] | None = None

    def _load(self) -> dict[str, Prediction]:
        if self._index is None:
            index: dict[str, Prediction] = {}
            for path in self._files:
                if not path.exists():
                    raise ModelArtifactMissingError(f"Predictions file not found for '{self.name}': {path}")
                with path.open("r", encoding="utf-8", newline="") as handle:
                    for row in csv.DictReader(handle):
                        scores = [float(row[column]) for column in PROBABILITY_COLUMNS]
                        index[row[ID_COLUMN]] = Prediction.from_scores(row[ID_COLUMN], scores)
            self._index = index
        return self._index

    def predict(self, candidates: Sequence[Candidate]) -> list[Prediction]:
        index = self._load()
        missing = [c.candidate_id for c in candidates if c.candidate_id not in index]
        if missing:
            raise ModelArtifactMissingError(
                f"'{self.name}' has no precomputed prediction for {len(missing)} candidates (e.g. {missing[0]})"
            )
        return [index[c.candidate_id] for c in candidates]
