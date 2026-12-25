"""Composition root: the only place that knows both the ports and their adapters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from benchmark_candidate.adapters.driven.artifacts.fs_artifact_store import FsModelArtifactStore
from benchmark_candidate.adapters.driven.models.catalog import ConfiguredModelCatalog
from benchmark_candidate.adapters.driven.persistence.csv_candidate_repository import CsvCandidateRepository
from benchmark_candidate.adapters.driven.persistence.csv_prediction_store import CsvPredictionStore
from benchmark_candidate.adapters.driven.reporting.markdown_report_writer import MarkdownReportWriter
from benchmark_candidate.adapters.driven.tracking.json_tracker import JsonExperimentTracker
from benchmark_candidate.application.ports.inbound.predict_candidate import PredictCandidateUseCase
from benchmark_candidate.application.ports.inbound.run_benchmark import RunBenchmarkUseCase
from benchmark_candidate.application.ports.inbound.train_model import TrainModelUseCase
from benchmark_candidate.application.usecases.predict_service import PredictService
from benchmark_candidate.application.usecases.run_benchmark_service import RunBenchmarkService
from benchmark_candidate.application.usecases.train_model_service import TrainModelService
from benchmark_candidate.bootstrap.model_registry import MODEL_FACTORIES
from benchmark_candidate.bootstrap.settings import Settings, load_settings


@dataclass(frozen=True)
class Container:
    settings: Settings
    train_model: TrainModelUseCase
    predict_candidate: PredictCandidateUseCase
    run_benchmark: RunBenchmarkUseCase


def build_container(config_path: Path) -> Container:
    settings = load_settings(config_path)

    catalog = ConfiguredModelCatalog(MODEL_FACTORIES, settings.models, settings.project_root)
    repository = CsvCandidateRepository(settings.processed_dir)
    store = FsModelArtifactStore(settings.runs_dir)
    prediction_store = CsvPredictionStore(settings.runs_dir)
    report_writer = MarkdownReportWriter(settings.runs_dir)
    tracker = JsonExperimentTracker(settings.runs_dir)

    return Container(
        settings=settings,
        train_model=TrainModelService(catalog, repository, store, tracker),
        predict_candidate=PredictService(catalog, store),
        run_benchmark=RunBenchmarkService(
            catalog,
            repository,
            store,
            prediction_store,
            report_writer,
            tracker,
            bootstrap_resamples=settings.bootstrap_resamples,
            seed=settings.seed,
        ),
    )
