from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from benchmark_candidate.domain.model.report import EvaluationReport


@dataclass(frozen=True)
class BenchmarkResult:
    report: EvaluationReport
    report_location: str


class RunBenchmarkUseCase(Protocol):
    """Driving port: evaluate several models on the same split, side by side."""

    def execute(self, model_names: Sequence[str], split: str = "test") -> BenchmarkResult: ...
