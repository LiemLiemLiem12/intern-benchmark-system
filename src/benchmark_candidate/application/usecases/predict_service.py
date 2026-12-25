from __future__ import annotations

from benchmark_candidate.application.ports.outbound.model_artifact_store import ModelArtifactStore
from benchmark_candidate.application.ports.outbound.model_catalog import ModelCatalog
from benchmark_candidate.application.usecases._model_loading import load_ready_model
from benchmark_candidate.domain.model.candidate import Candidate
from benchmark_candidate.domain.model.prediction import Prediction


class PredictService:
    def __init__(self, catalog: ModelCatalog, store: ModelArtifactStore) -> None:
        self._catalog = catalog
        self._store = store

    def execute(self, model_name: str, candidate: Candidate) -> Prediction:
        model = load_ready_model(self._catalog, self._store, model_name)
        return model.predict([candidate])[0]
