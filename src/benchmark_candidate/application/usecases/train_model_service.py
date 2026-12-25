from __future__ import annotations

import time

from benchmark_candidate.application.errors import ModelNotTrainableError
from benchmark_candidate.application.ports.outbound.candidate_repository import CandidateRepository
from benchmark_candidate.application.ports.outbound.experiment_tracker import ExperimentTracker
from benchmark_candidate.application.ports.outbound.model_artifact_store import ModelArtifactStore
from benchmark_candidate.application.ports.outbound.model_catalog import ModelCatalog
from benchmark_candidate.application.ports.outbound.scoring_model import Trainable
from benchmark_candidate.domain.model.split import Split
from benchmark_candidate.domain.model.training_summary import TrainingSummary


class TrainModelService:
    def __init__(
        self,
        catalog: ModelCatalog,
        repository: CandidateRepository,
        store: ModelArtifactStore,
        tracker: ExperimentTracker,
    ) -> None:
        self._catalog = catalog
        self._repository = repository
        self._store = store
        self._tracker = tracker

    def execute(self, model_name: str) -> TrainingSummary:
        model = self._catalog.get(model_name)
        if not isinstance(model, Trainable):
            raise ModelNotTrainableError(
                f"Model '{model_name}' cannot be trained here (it only scores precomputed predictions)"
            )
        train = self._repository.load_labeled(Split.TRAIN)
        val = self._repository.load_labeled(Split.VAL)

        started = time.perf_counter()
        fit_report = model.fit(train, val)
        elapsed = time.perf_counter() - started
        model.save(self._store)

        summary = TrainingSummary(
            model_name=model_name,
            n_train=len(train),
            n_val=len(val),
            train_seconds=elapsed,
            val_macro_f1=fit_report.val_macro_f1,
            details=dict(fit_report.details),
        )
        self._tracker.log_training(summary)
        return summary
