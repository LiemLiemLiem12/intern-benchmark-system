from __future__ import annotations

from dataclasses import dataclass, fields

from benchmark_candidate.domain.model.decision import Decision
from benchmark_candidate.domain.model.feature_schema import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TABULAR_FEATURES,
)


@dataclass(frozen=True)
class TabularFeatures:
    department: str
    education_level: str
    work_mode: str
    work_hours_per_week: float
    remote_work_pct: float
    tasks_per_month: float
    completion_time: float
    attendance_rate: float
    sick_day_rate_pct: float
    training_time_ratio_pct: float
    job_involvement: float
    teamwork_satisfaction: float
    mentor_rating: float
    kpi_execution_score: float

    def categorical_values(self) -> tuple[str, ...]:
        return tuple(getattr(self, name) for name in CATEGORICAL_FEATURES)

    def numeric_values(self) -> tuple[float, ...]:
        return tuple(float(getattr(self, name)) for name in NUMERIC_FEATURES)

    def as_mapping(self) -> dict[str, str | float]:
        return {name: getattr(self, name) for name in TABULAR_FEATURES}


assert tuple(f.name for f in fields(TabularFeatures)) == TABULAR_FEATURES, (
    "TabularFeatures fields must match feature_schema.TABULAR_FEATURES"
)


@dataclass(frozen=True)
class MentorReview:
    text: str


@dataclass(frozen=True)
class Candidate:
    """Everything a model is allowed to see. It deliberately carries no label
    and no evaluation metadata, so label leakage is impossible by construction."""

    candidate_id: str
    features: TabularFeatures
    review: MentorReview


@dataclass(frozen=True)
class LabeledCandidate:
    candidate: Candidate
    decision: Decision
