from __future__ import annotations

from benchmark_candidate.application.ports.outbound.model_artifact_store import ModelArtifactStore
from benchmark_candidate.application.ports.outbound.model_catalog import ModelCatalog
from benchmark_candidate.application.ports.outbound.scoring_model import ScoringModel, Trainable


def load_ready_model(catalog: ModelCatalog, store: ModelArtifactStore, name: str) -> ScoringModel:
    """Fetch a model and, when it is trainable, restore its saved artifacts."""
    model = catalog.get(name)
    if isinstance(model, Trainable):
        model.load(store)
    return model
