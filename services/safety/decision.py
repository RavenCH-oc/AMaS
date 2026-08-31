"""Closed, trusted safety-decision data contracts without policy classification."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from services.persona.safety_response import SafetyResponseReason


class SafetyDecisionAction(StrEnum):
    """The only actions a trusted safety evaluator may return."""

    ALLOW = "ALLOW"
    REFUSE = "REFUSE"


class SafetyDecisionSource(StrEnum):
    """Closed provenance values for a safety decision."""

    DEFAULT_ALLOW = "DEFAULT_ALLOW"
    SAFETY_SYSTEM = "SAFETY_SYSTEM"


@dataclass(frozen=True, slots=True)
class SafetyDecision:
    """Content-free trusted output from the narrow safety decision boundary."""

    action: SafetyDecisionAction
    reason: SafetyResponseReason | None
    source: SafetyDecisionSource

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Reject malformed decisions before ChatService can continue normally."""
        if not isinstance(self.action, SafetyDecisionAction):
            raise TypeError("action must be a SafetyDecisionAction.")
        if not isinstance(self.source, SafetyDecisionSource):
            raise TypeError("source must be a SafetyDecisionSource.")
        if self.reason is not None and not isinstance(self.reason, SafetyResponseReason):
            raise TypeError("reason must be a SafetyResponseReason or None.")
        if self.action is SafetyDecisionAction.ALLOW:
            if self.reason is not None:
                raise ValueError("ALLOW decisions must not include a reason.")
            return
        if self.reason is None:
            raise ValueError("REFUSE decisions require a SafetyResponseReason.")
        if self.source is not SafetyDecisionSource.SAFETY_SYSTEM:
            raise ValueError("REFUSE decisions require the SAFETY_SYSTEM source.")


@dataclass(frozen=True, slots=True)
class SafetyEvaluationInput:
    """The only current-message data a future evaluator may inspect."""

    user_text: str = field(repr=False)
    has_images: bool

    def __post_init__(self) -> None:
        if not isinstance(self.user_text, str):
            raise TypeError("user_text must be a string.")
        if type(self.has_images) is not bool:
            raise TypeError("has_images must be a boolean.")
