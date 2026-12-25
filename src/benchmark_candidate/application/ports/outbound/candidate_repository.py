from __future__ import annotations

from typing import Mapping, Protocol

from benchmark_candidate.domain.model.candidate import LabeledCandidate
from benchmark_candidate.domain.model.evaluation_context import EvaluationContext
from benchmark_candidate.domain.model.split import Split


class CandidateRepository(Protocol):
    """Driven port: where labeled candidates and their evaluation metadata live."""

    def load_labeled(self, split: Split) -> list[LabeledCandidate]: ...

    def load_contexts(self, split: Split) -> Mapping[str, EvaluationContext]: ...
