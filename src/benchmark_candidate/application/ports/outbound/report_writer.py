from __future__ import annotations

from typing import Protocol

from benchmark_candidate.domain.model.report import EvaluationReport


class ReportWriter(Protocol):
    """Driven port: renders an EvaluationReport and returns where it was written."""

    def write(self, report: EvaluationReport) -> str: ...
