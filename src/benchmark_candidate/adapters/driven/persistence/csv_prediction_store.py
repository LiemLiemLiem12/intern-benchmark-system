from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

from benchmark_candidate.adapters.driven.persistence.prediction_columns import (
    ID_COLUMN,
    LABEL_COLUMN,
    PROBABILITY_COLUMNS,
)
from benchmark_candidate.domain.model.prediction import Prediction
from benchmark_candidate.domain.model.split import Split


class CsvPredictionStore:
    """Writes `<runs>/predictions/<model>_<split>.csv` in the format Colab exports use."""

    def __init__(self, runs_dir: Path) -> None:
        self._dir = Path(runs_dir) / "predictions"

    def save(self, model_name: str, split: Split, predictions: Sequence[Prediction]) -> str:
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._dir / f"{model_name}_{split.value}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([ID_COLUMN, *PROBABILITY_COLUMNS, LABEL_COLUMN])
            for prediction in predictions:
                writer.writerow(
                    [prediction.candidate_id, *prediction.probabilities, prediction.decision.label]
                )
        return str(path)
