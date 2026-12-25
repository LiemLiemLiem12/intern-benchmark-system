from __future__ import annotations


class DomainError(Exception):
    """Base class for every error raised by the domain core."""


class InvalidPredictionError(DomainError):
    """A model produced a prediction that violates the domain contract."""


class PredictionMismatchError(DomainError):
    """Predictions do not cover exactly the candidates that were evaluated."""


class MissingEvaluationContextError(DomainError):
    """An evaluated candidate has no EvaluationContext, so it cannot be sliced."""
