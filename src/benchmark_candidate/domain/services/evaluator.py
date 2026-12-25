from __future__ import annotations

from typing import Mapping, Sequence

from benchmark_candidate.domain.errors import PredictionMismatchError
from benchmark_candidate.domain.model.candidate import LabeledCandidate
from benchmark_candidate.domain.model.evaluation_context import EvaluationContext
from benchmark_candidate.domain.model.prediction import Prediction
from benchmark_candidate.domain.model.report import ModelEvaluation
from benchmark_candidate.domain.model.split import Split
from benchmark_candidate.domain.services.metrics import bootstrap_macro_f1_ci, compute_metrics
from benchmark_candidate.domain.services.slicing import slice_indices


def evaluate_model(
    model_name: str,
    split: Split,
    truths: Sequence[LabeledCandidate],
    predictions: Sequence[Prediction],
    contexts: Mapping[str, EvaluationContext],
    bootstrap_resamples: int = 0,
    seed: int = 42,
) -> ModelEvaluation:
    predicted_by_id: dict[str, Prediction] = {}
    for prediction in predictions:
        if prediction.candidate_id in predicted_by_id:
            raise PredictionMismatchError(f"Duplicate prediction for {prediction.candidate_id}")
        predicted_by_id[prediction.candidate_id] = prediction

    truth_ids = [t.candidate.candidate_id for t in truths]
    missing = [i for i in truth_ids if i not in predicted_by_id]
    extra = set(predicted_by_id) - set(truth_ids)
    if missing or extra:
        raise PredictionMismatchError(
            f"{model_name}: {len(missing)} candidates without prediction, {len(extra)} unexpected predictions"
        )

    y_true = [int(t.decision) for t in truths]
    y_pred = [int(predicted_by_id[i].decision) for i in truth_ids]

    overall = compute_metrics(y_true, y_pred)
    ci = bootstrap_macro_f1_ci(y_true, y_pred, bootstrap_resamples, seed) if bootstrap_resamples > 0 else None

    slices = {
        name: compute_metrics([y_true[i] for i in idx], [y_pred[i] for i in idx])
        for name, idx in slice_indices(truth_ids, contexts).items()
    }
    return ModelEvaluation(
        model_name=model_name,
        split=split,
        overall=overall,
        macro_f1_ci=ci,
        slices=slices,
    )
