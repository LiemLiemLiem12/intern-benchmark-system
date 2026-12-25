"""Classification metrics in pure Python (no numpy / sklearn)."""

from __future__ import annotations

import random
from typing import Sequence

from benchmark_candidate.domain.model.decision import N_CLASSES
from benchmark_candidate.domain.model.report import Metrics


def confusion_matrix(
    y_true: Sequence[int], y_pred: Sequence[int], n_classes: int = N_CLASSES
) -> tuple[tuple[int, ...], ...]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    matrix = [[0] * n_classes for _ in range(n_classes)]
    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1
    return tuple(tuple(row) for row in matrix)


def _f1_per_class(cm: Sequence[Sequence[int]]) -> list[float]:
    n = len(cm)
    scores: list[float] = []
    for c in range(n):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(n)) - tp
        fn = sum(cm[c]) - tp
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator else 0.0)
    return scores


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Metrics:
    if not y_true:
        raise ValueError("Cannot compute metrics on an empty set")
    cm = confusion_matrix(y_true, y_pred)
    f1 = _f1_per_class(cm)
    support = [sum(row) for row in cm]
    total = sum(support)
    correct = sum(cm[c][c] for c in range(len(cm)))
    return Metrics(
        n=total,
        accuracy=correct / total,
        macro_f1=sum(f1) / len(f1),
        weighted_f1=sum(f * s for f, s in zip(f1, support)) / total,
        f1_per_class=tuple(f1),
        confusion=cm,
    )


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    f1 = _f1_per_class(confusion_matrix(y_true, y_pred))
    return sum(f1) / len(f1)


def bootstrap_macro_f1_ci(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    resamples: int,
    seed: int = 42,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for Macro-F1."""
    n = len(y_true)
    if n == 0 or resamples <= 0:
        raise ValueError("Need at least one sample and one resample")
    rng = random.Random(seed)
    scores: list[float] = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        scores.append(macro_f1([y_true[i] for i in idx], [y_pred[i] for i in idx]))
    scores.sort()
    low = int((1.0 - confidence) / 2.0 * resamples)
    high = min(resamples - 1, int((1.0 + confidence) / 2.0 * resamples) - 1)
    return scores[low], scores[max(low, high)]
