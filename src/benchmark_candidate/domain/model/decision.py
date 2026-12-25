from __future__ import annotations

from enum import IntEnum

_LABELS = ("End_No_Offer", "Extend_Internship", "Convert_Fulltime")


class Decision(IntEnum):
    """End-of-internship decision. The integer value is the canonical class order."""

    END_NO_OFFER = 0
    EXTEND_INTERNSHIP = 1
    CONVERT_FULLTIME = 2

    @property
    def label(self) -> str:
        return _LABELS[self.value]

    @classmethod
    def from_label(cls, label: str) -> "Decision":
        for decision in cls:
            if decision.label == label:
                return decision
        raise ValueError(f"Unknown decision label: {label!r}. Expected one of {_LABELS}")


N_CLASSES = len(Decision)
