"""Class-prior calibration adapter adjusting precomputed probabilities by regularized NLL."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from benchmark_candidate.adapters.driven.models.precomputed_predictions import PrecomputedPredictionsModel
from benchmark_candidate.application.errors import ModelArtifactMissingError
from benchmark_candidate.application.ports.outbound.model_artifact_store import ModelArtifactStore
from benchmark_candidate.domain.model.candidate import Candidate, LabeledCandidate
from benchmark_candidate.domain.model.decision import N_CLASSES
from benchmark_candidate.domain.model.prediction import Prediction
from benchmark_candidate.domain.model.training_summary import FitReport
from benchmark_candidate.domain.services.metrics import macro_f1

_META_ARTIFACT = "metadata.json"
_EPS = 1e-15
_W0_GRID = tuple(round(0.5 + 0.1 * i, 2) for i in range(36))
_W1_GRID = tuple(round(0.5 + 0.1 * i, 2) for i in range(21))


def _reweight(probs: Sequence[float], weights: Sequence[float]) -> tuple[float, ...]:
    """Multiply class probabilities by positive weights and renormalize."""
    scaled = [max(float(p), 0.0) * float(w) for p, w in zip(probs, weights)]
    total = sum(scaled)
    if total <= 0.0:
        return tuple(1.0 / len(probs) for _ in probs)
    return tuple(s / total for s in scaled)


def _nll(labels: Sequence[int], probs_list: Sequence[Sequence[float]]) -> float:
    """Compute mean negative log-likelihood."""
    if not labels:
        return 0.0
    return -sum(math.log(max(float(p[y]), _EPS)) for y, p in zip(labels, probs_list)) / len(labels)


def _brier(labels: Sequence[int], probs_list: Sequence[Sequence[float]]) -> float:
    """Compute multi-class Brier score."""
    if not labels:
        return 0.0
    total = 0.0
    for y, p in zip(labels, probs_list):
        total += sum((float(p[c]) - (1.0 if c == y else 0.0)) ** 2 for c in range(N_CLASSES))
    return total / len(labels)


def _ece(labels: Sequence[int], probs_list: Sequence[Sequence[float]], bins: int = 10) -> float:
    """Compute top-label Expected Calibration Error."""
    n = len(labels)
    if n == 0:
        return 0.0
    preds = [max(range(N_CLASSES), key=lambda i: (p[i], -i)) for p in probs_list]
    confs = [float(p[pr]) for p, pr in zip(probs_list, preds)]
    total = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        idx = [
            i for i in range(n)
            if (lo <= confs[i] <= hi if b == bins - 1 else lo <= confs[i] < hi)
        ]
        if idx:
            mean_conf = sum(confs[i] for i in idx) / len(idx)
            mean_acc = sum(1.0 for i in idx if preds[i] == labels[i]) / len(idx)
            total += (len(idx) / n) * abs(mean_acc - mean_conf)
    return total


def _confusion(labels: Sequence[int], preds: Sequence[int]) -> list[list[int]]:
    """Build 3x3 confusion matrix indexed by [true][pred]."""
    cm = [[0 for _ in range(N_CLASSES)] for _ in range(N_CLASSES)]
    for y, pr in zip(labels, preds):
        cm[y][pr] += 1
    return cm


def _summarize(labels: Sequence[int], probs_list: Sequence[Sequence[float]]) -> dict[str, object]:
    """Compute classification and calibration metrics on a probability set."""
    preds = [max(range(N_CLASSES), key=lambda i: (p[i], -i)) for p in probs_list]
    acc = sum(1 for y, pr in zip(labels, preds) if y == pr) / max(len(labels), 1)
    means = [round(sum(float(p[c]) for p in probs_list) / max(len(probs_list), 1), 4) for c in range(N_CLASSES)]
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1(labels, preds), 4),
        "nll": round(_nll(labels, probs_list), 4),
        "brier": round(_brier(labels, probs_list), 4),
        "ece": round(_ece(labels, probs_list), 4),
        "mean_probs": means,
        "confusion": _confusion(labels, preds),
    }


def _fit_weights(
    labels: Sequence[int],
    probs_list: Sequence[Sequence[float]],
    l2_reg: float,
) -> tuple[float, float, float]:
    """Grid-search positive class multipliers minimizing L2-regularized NLL."""
    best_obj = float("inf")
    best_w = (1.0, 1.0, 1.0)
    for w0 in _W0_GRID:
        log_w0_sq = math.log(w0) ** 2
        for w1 in _W1_GRID:
            weights = (w0, w1, 1.0)
            reweighted = [_reweight(p, weights) for p in probs_list]
            obj = _nll(labels, reweighted) + l2_reg * (log_w0_sq + math.log(w1) ** 2)
            if obj < best_obj:
                best_obj = obj
                best_w = weights
    return best_w


def _stratified_folds(labels: Sequence[int], n_folds: int = 5) -> list[list[int]]:
    """Assign sample indices into deterministic stratified folds."""
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for cls_idx in range(N_CLASSES):
        cls_indices = [i for i, y in enumerate(labels) if y == cls_idx]
        for pos, idx in enumerate(cls_indices):
            folds[pos % n_folds].append(idx)
    return folds


class ClassPriorCalibrationModel:
    """Wraps precomputed probabilities with regularized class-prior multipliers."""

    def __init__(
        self,
        name: str,
        prediction_files: Sequence[Path],
        l2_reg: float = 0.002,
        cv_folds: int = 5,
        seed: int = 42,
    ) -> None:
        if l2_reg < 0.0:
            raise ValueError(f"l2_reg ({l2_reg}) must be >= 0.0")
        self.name = name
        self._prediction_files = [Path(p) for p in prediction_files]
        self._base = PrecomputedPredictionsModel(name=f"{name}_base", prediction_files=self._prediction_files)
        self._l2_reg = float(l2_reg)
        self._cv_folds = max(int(cv_folds), 2)
        self._seed = int(seed)
        self._weights: tuple[float, float, float] | None = None
        self._fit_details: dict[str, object] = {}

    def fit(self, train: Sequence[LabeledCandidate], val: Sequence[LabeledCandidate]) -> FitReport:
        """Fit class-prior weights on validation predictions using regularized NLL."""
        val_candidates = [item.candidate for item in val]
        y_val = [int(item.decision) for item in val]
        base_val_probs = [pred.probabilities for pred in self._base.predict(val_candidates)]

        val_before = _summarize(y_val, base_val_probs)
        weights = _fit_weights(y_val, base_val_probs, self._l2_reg)
        cal_val_probs = [_reweight(p, weights) for p in base_val_probs]
        val_after = _summarize(y_val, cal_val_probs)

        train_counts = [sum(1 for item in train if int(item.decision) == c) for c in range(N_CLASSES)]
        inv_ref = max(train_counts[2], 1)
        inv_train_w = (round(train_counts[0] / inv_ref, 4), round(train_counts[1] / inv_ref, 4), 1.0)
        inv_train_probs = [_reweight(p, inv_train_w) for p in base_val_probs]
        val_inv_train = _summarize(y_val, inv_train_probs)

        folds = _stratified_folds(y_val, n_folds=self._cv_folds)
        oof_probs: list[tuple[float, ...] | None] = [None] * len(y_val)
        fold_weights: list[list[float]] = []
        for k in range(self._cv_folds):
            tr_idx = [i for f in range(self._cv_folds) if f != k for i in folds[f]]
            te_idx = folds[k]
            fw = _fit_weights([y_val[i] for i in tr_idx], [base_val_probs[i] for i in tr_idx], self._l2_reg)
            fold_weights.append([round(w, 2) for w in fw])
            for i in te_idx:
                oof_probs[i] = _reweight(base_val_probs[i], fw)
        val_cv = _summarize(y_val, [p for p in oof_probs if p is not None])

        self._weights = weights
        self._fit_details = {
            "l2_reg": self._l2_reg,
            "cv_folds": self._cv_folds,
            "seed": self._seed,
            "weights": list(weights),
            "inv_train_weights_ref": list(inv_train_w),
            "val_before": val_before,
            "val_after": val_after,
            "val_inv_train_ref": val_inv_train,
            "val_cv": val_cv,
            "val_cv_fold_weights": fold_weights,
        }
        return FitReport(val_macro_f1=float(val_after["macro_f1"]), details=self._fit_details)

    def predict(self, candidates: Sequence[Candidate]) -> list[Prediction]:
        """Apply fitted class-prior weights to base precomputed probabilities."""
        if self._weights is None:
            raise ModelArtifactMissingError(f"Model '{self.name}' is not fitted or loaded")
        base_preds = self._base.predict(candidates)
        return [
            Prediction.from_scores(pred.candidate_id, _reweight(pred.probabilities, self._weights))
            for pred in base_preds
        ]

    def save(self, store: ModelArtifactStore) -> None:
        """Persist fitted calibration weights and validation diagnostics."""
        if self._weights is None:
            raise ModelArtifactMissingError(f"Model '{self.name}' has nothing to save; call fit first")
        directory = store.directory_for(self.name)
        payload = {
            "weights": list(self._weights),
            "l2_reg": self._l2_reg,
            "cv_folds": self._cv_folds,
            "seed": self._seed,
            "base_prediction_files": [str(p) for p in self._prediction_files],
            "fit_details": self._fit_details,
        }
        (directory / _META_ARTIFACT).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, store: ModelArtifactStore) -> None:
        """Restore calibration weights from saved metadata."""
        directory = store.directory_for(self.name)
        meta_path = directory / _META_ARTIFACT
        if not meta_path.exists():
            raise ModelArtifactMissingError(
                f"No saved artifacts for '{self.name}' at {directory}. Run `bc train {self.name}` first."
            )
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        self._weights = tuple(float(w) for w in payload["weights"])
        self._l2_reg = float(payload.get("l2_reg", self._l2_reg))
        self._cv_folds = int(payload.get("cv_folds", self._cv_folds))
        self._seed = int(payload.get("seed", self._seed))
        self._fit_details = dict(payload.get("fit_details", {}))
