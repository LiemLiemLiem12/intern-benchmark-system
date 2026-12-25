from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping

from benchmark_candidate.domain.model.candidate import Candidate, LabeledCandidate, MentorReview, TabularFeatures
from benchmark_candidate.domain.model.decision import Decision
from benchmark_candidate.domain.model.evaluation_context import EvaluationContext, PairingProfile
from benchmark_candidate.domain.model.feature_schema import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TEXT_FEATURE,
)
from benchmark_candidate.domain.model.split import Split

LINEAGE_FILE = "lineage_and_audit.csv"


class CsvCandidateRepository:
    """Reads `datasets/processed/{train,val,test}.csv` and `lineage_and_audit.csv`."""

    def __init__(self, processed_dir: Path) -> None:
        self._dir = Path(processed_dir)

    def load_labeled(self, split: Split) -> list[LabeledCandidate]:
        path = self._dir / f"{split.value}.csv"
        with path.open("r", encoding="utf-8", newline="") as handle:
            return [self._to_labeled(row) for row in csv.DictReader(handle)]

    def load_contexts(self, split: Split) -> Mapping[str, EvaluationContext]:
        path = self._dir / LINEAGE_FILE
        contexts: dict[str, EvaluationContext] = {}
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["split"] != split.value:
                    continue
                contexts[row["candidate_id"]] = EvaluationContext(
                    candidate_id=row["candidate_id"],
                    pairing_profile=PairingProfile(row["pairing_profile"]),
                    nine_box_category=row["nine_box_category"],
                    reviewed_human=row["reviewed_human"].strip().lower() == "true",
                )
        return contexts

    @staticmethod
    def _to_labeled(row: Mapping[str, str]) -> LabeledCandidate:
        values: dict[str, object] = {name: row[name] for name in CATEGORICAL_FEATURES}
        values.update({name: float(row[name]) for name in NUMERIC_FEATURES})
        candidate = Candidate(
            candidate_id=row["candidate_id"],
            features=TabularFeatures(**values),  # type: ignore[arg-type]
            review=MentorReview(text=row[TEXT_FEATURE]),
        )
        return LabeledCandidate(candidate=candidate, decision=Decision.from_label(row["decision_label"]))
