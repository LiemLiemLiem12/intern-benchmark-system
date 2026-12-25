from __future__ import annotations

import time
from dataclasses import replace
from typing import Sequence

from benchmark_candidate.application.ports.inbound.run_benchmark import BenchmarkResult
from benchmark_candidate.application.ports.outbound.candidate_repository import CandidateRepository
from benchmark_candidate.application.ports.outbound.experiment_tracker import ExperimentTracker
from benchmark_candidate.application.ports.outbound.model_artifact_store import ModelArtifactStore
from benchmark_candidate.application.ports.outbound.model_catalog import ModelCatalog
from benchmark_candidate.application.ports.outbound.prediction_store import PredictionStore
from benchmark_candidate.application.ports.outbound.report_writer import ReportWriter
from benchmark_candidate.application.usecases._model_loading import load_ready_model
from benchmark_candidate.domain.model.report import EvaluationReport
from benchmark_candidate.domain.model.split import Split
from benchmark_candidate.domain.services.evaluator import evaluate_model


class RunBenchmarkService:
    def __init__(
        self,
        catalog: ModelCatalog,
        repository: CandidateRepository,
        store: ModelArtifactStore,
        prediction_store: PredictionStore,
        report_writer: ReportWriter,
        tracker: ExperimentTracker,
        bootstrap_resamples: int = 1000,
        seed: int = 42,
    ) -> None:
        self._catalog = catalog
        self._repository = repository
        self._store = store
        self._prediction_store = prediction_store
        self._report_writer = report_writer
        self._tracker = tracker
        self._bootstrap_resamples = bootstrap_resamples
        self._seed = seed

    def execute(self, model_names: Sequence[str], split: str = "test") -> BenchmarkResult:
        split_enum = Split(split)
        labeled = self._repository.load_labeled(split_enum)
        contexts = self._repository.load_contexts(split_enum)
        candidates = [item.candidate for item in labeled]

        evaluations = []
        for name in model_names:
            model = load_ready_model(self._catalog, self._store, name)
            started = time.perf_counter()
            predictions = model.predict(candidates)
            elapsed = time.perf_counter() - started

            evaluation = evaluate_model(
                model_name=name,
                split=split_enum,
                truths=labeled,
                predictions=predictions,
                contexts=contexts,
                bootstrap_resamples=self._bootstrap_resamples,
                seed=self._seed,
            )
            evaluation = replace(evaluation, predict_seconds=elapsed)

            self._prediction_store.save(name, split_enum, predictions)
            self._tracker.log_evaluation(evaluation)
            evaluations.append(evaluation)

        report = EvaluationReport(split=split_enum, evaluations=tuple(evaluations))
        location = self._report_writer.write(report)
        return BenchmarkResult(report=report, report_location=location)
