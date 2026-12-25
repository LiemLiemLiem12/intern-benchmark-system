from __future__ import annotations

from benchmark_candidate.domain.model.decision import Decision

ID_COLUMN = "candidate_id"
PROBABILITY_COLUMNS: tuple[str, ...] = tuple(f"p_{decision.label.lower()}" for decision in Decision)
LABEL_COLUMN = "predicted_label"
