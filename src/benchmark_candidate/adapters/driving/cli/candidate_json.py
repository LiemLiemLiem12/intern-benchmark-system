from __future__ import annotations

import json
from pathlib import Path

from benchmark_candidate.domain.model.candidate import Candidate, MentorReview, TabularFeatures
from benchmark_candidate.domain.model.feature_schema import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TEXT_FEATURE,
)


def candidate_from_json(path: Path) -> Candidate:
    """Parse a JSON file with `candidate_id`, the 14 tabular features and `mentor_review_text`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    required = ["candidate_id", *CATEGORICAL_FEATURES, *NUMERIC_FEATURES, TEXT_FEATURE]
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Candidate JSON is missing fields: {missing}")
    values: dict[str, object] = {name: str(data[name]) for name in CATEGORICAL_FEATURES}
    values.update({name: float(data[name]) for name in NUMERIC_FEATURES})
    return Candidate(
        candidate_id=str(data["candidate_id"]),
        features=TabularFeatures(**values),  # type: ignore[arg-type]
        review=MentorReview(text=str(data[TEXT_FEATURE])),
    )
