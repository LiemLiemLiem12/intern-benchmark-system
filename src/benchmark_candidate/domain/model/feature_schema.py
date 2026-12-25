"""Single source of truth for the model-visible columns (14 tabular + 1 text)."""

from __future__ import annotations

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "department",
    "education_level",
    "work_mode",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    "work_hours_per_week",
    "remote_work_pct",
    "tasks_completed_3m",
    "completion_time",
    "attendance_rate",
    "sick_days_3m",
    "training_hours_3m",
    "job_involvement",
    "teamwork_satisfaction",
    "mentor_rating",
    "kpi_execution_score",
)

TABULAR_FEATURES: tuple[str, ...] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

TEXT_FEATURE = "mentor_review_text"
