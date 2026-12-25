from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class PairingProfile(str, Enum):
    CONSISTENT = "Consistent"
    LENIENCY_BIAS = "Leniency_Bias"
    STRICT_BIAS = "Strict_Bias"
    LATE_BLOOMER = "Late_Bloomer"


@dataclass(frozen=True)
class EvaluationContext:
    """Metadata used ONLY by the evaluator. Models must never receive it."""

    candidate_id: str
    pairing_profile: PairingProfile
    nine_box_category: str
    reviewed_human: bool
