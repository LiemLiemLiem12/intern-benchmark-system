from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchmark_candidate.domain.model.report import ModelEvaluation
from benchmark_candidate.domain.model.training_summary import TrainingSummary


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "value") and not isinstance(value, (str, int, float, bool)):
        return value.value
    return value


class JsonExperimentTracker:
    """Appends one JSON object per line to `<runs>/experiments.jsonl`."""

    def __init__(self, runs_dir: Path) -> None:
        self._path = Path(runs_dir) / "experiments.jsonl"

    def log_training(self, summary: TrainingSummary) -> None:
        self._append("training", summary)

    def log_evaluation(self, evaluation: ModelEvaluation) -> None:
        self._append("evaluation", evaluation)

    def _append(self, event: str, payload: Any) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event": event,
            "data": _jsonable(payload),
        }
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
