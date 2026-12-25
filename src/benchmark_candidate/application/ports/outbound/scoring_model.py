from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

from benchmark_candidate.application.ports.outbound.model_artifact_store import ModelArtifactStore
from benchmark_candidate.domain.model.candidate import Candidate, LabeledCandidate
from benchmark_candidate.domain.model.prediction import Prediction
from benchmark_candidate.domain.model.training_summary import FitReport


@runtime_checkable
class ScoringModel(Protocol):
    """Minimum every model must offer to take part in a benchmark.

    `predict` receives candidates WITHOUT labels or evaluation metadata and must
    return one Prediction per candidate, in the same order.
    """

    name: str

    def predict(self, candidates: Sequence[Candidate]) -> list[Prediction]: ...


@runtime_checkable
class Trainable(Protocol):
    """Optional capability: the model can be fitted and persisted by this project.

    Models trained elsewhere (e.g. exported from Colab) implement only ScoringModel.
    """

    def fit(self, train: Sequence[LabeledCandidate], val: Sequence[LabeledCandidate]) -> FitReport: ...

    def save(self, store: ModelArtifactStore) -> None: ...

    def load(self, store: ModelArtifactStore) -> None: ...
