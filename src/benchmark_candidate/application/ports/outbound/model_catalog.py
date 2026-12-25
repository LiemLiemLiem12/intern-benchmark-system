from __future__ import annotations

from typing import Protocol, Sequence

from benchmark_candidate.application.ports.outbound.scoring_model import ScoringModel


class ModelCatalog(Protocol):
    """Driven port: resolves a model name (e.g. 'm1') to a ScoringModel."""

    def get(self, name: str) -> ScoringModel: ...

    def names(self) -> Sequence[str]: ...
