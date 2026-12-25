from __future__ import annotations


class ApplicationError(Exception):
    """Base class for errors raised by the application layer."""


class UnknownModelError(ApplicationError):
    pass


class ModelNotTrainableError(ApplicationError):
    pass


class ModelArtifactMissingError(ApplicationError):
    """A trained model was requested but its artifacts are not in the store."""
