"""Maps `adapter:` names in the YAML config to model factories.

Heavy libraries are imported lazily inside each factory, so running M1 never
requires torch/transformers. Adding a model = write an adapter + add one entry here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from benchmark_candidate.adapters.driven.models.catalog import ModelFactory
from benchmark_candidate.application.ports.outbound.scoring_model import ScoringModel


def _m1_tfidf_svm(name: str, config: Mapping[str, Any], root: Path) -> ScoringModel:
    from benchmark_candidate.adapters.driven.models.m1_tfidf_svm import M1TfidfSvmModel

    return M1TfidfSvmModel(name=name, **config.get("params", {}))


def _m2_bert_catboost(name: str, config: Mapping[str, Any], root: Path) -> ScoringModel:
    from benchmark_candidate.adapters.driven.models.m2_bert_catboost import M2BertCatBoostModel

    return M2BertCatBoostModel(name=name, **config.get("params", {}))


def _m3_deberta_gmu(name: str, config: Mapping[str, Any], root: Path) -> ScoringModel:
    from benchmark_candidate.adapters.driven.models.m3_deberta_gmu import M3DebertaGmuModel

    return M3DebertaGmuModel(name=name, **config.get("params", {}))


def _m4_tabllm_lora(name: str, config: Mapping[str, Any], root: Path) -> ScoringModel:
    from benchmark_candidate.adapters.driven.models.m4_tabllm_lora import M4TabLlmLoraModel

    return M4TabLlmLoraModel(name=name, **config.get("params", {}))


def _class_prior_calibration(name: str, config: Mapping[str, Any], root: Path) -> ScoringModel:
    from benchmark_candidate.adapters.driven.models.class_prior_calibration import ClassPriorCalibrationModel

    files = config["predictions"]
    files = [files] if isinstance(files, str) else list(files)
    return ClassPriorCalibrationModel(
        name=name,
        prediction_files=[root / f for f in files],
        **config.get("params", {}),
    )


def _probability_ensemble(name: str, config: Mapping[str, Any], root: Path) -> ScoringModel:
    from benchmark_candidate.adapters.driven.models.probability_ensemble import ProbabilityEnsembleModel

    groups = config["prediction_groups"]
    member_files = [[root / f for f in ([g] if isinstance(g, str) else list(g))] for g in groups]
    return ProbabilityEnsembleModel(name=name, member_prediction_files=member_files)


def _precomputed(name: str, config: Mapping[str, Any], root: Path) -> ScoringModel:
    from benchmark_candidate.adapters.driven.models.precomputed_predictions import PrecomputedPredictionsModel

    files = config["predictions"]
    files = [files] if isinstance(files, str) else list(files)
    return PrecomputedPredictionsModel(name=name, prediction_files=[root / f for f in files])


MODEL_FACTORIES: Mapping[str, ModelFactory] = {
    "m1_tfidf_svm": _m1_tfidf_svm,
    "m2_bert_catboost": _m2_bert_catboost,
    "m3_deberta_gmu": _m3_deberta_gmu,
    "m4_tabllm_lora": _m4_tabllm_lora,
    "class_prior_calibration": _class_prior_calibration,
    "probability_ensemble": _probability_ensemble,
    "precomputed": _precomputed,
}
