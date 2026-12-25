from __future__ import annotations

from typing import Mapping, Sequence

from benchmark_candidate.domain.errors import MissingEvaluationContextError
from benchmark_candidate.domain.model.evaluation_context import EvaluationContext, PairingProfile

DISCREPANT = "Discrepant"
SLICE_ORDER = (
    PairingProfile.CONSISTENT.value,
    DISCREPANT,
    PairingProfile.LENIENCY_BIAS.value,
    PairingProfile.STRICT_BIAS.value,
    PairingProfile.LATE_BLOOMER.value,
)


def slice_indices(
    candidate_ids: Sequence[str], contexts: Mapping[str, EvaluationContext]
) -> dict[str, list[int]]:
    """Group positions by pairing profile, plus 'Discrepant' = every non-consistent profile."""
    slices: dict[str, list[int]] = {}
    for position, candidate_id in enumerate(candidate_ids):
        context = contexts.get(candidate_id)
        if context is None:
            raise MissingEvaluationContextError(f"No evaluation context for {candidate_id}")
        profile = context.pairing_profile
        slices.setdefault(profile.value, []).append(position)
        if profile is not PairingProfile.CONSISTENT:
            slices.setdefault(DISCREPANT, []).append(position)
    return {key: slices[key] for key in SLICE_ORDER if key in slices}
