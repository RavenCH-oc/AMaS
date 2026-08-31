"""Narrow safety decision provider seam with the production default provider."""

from __future__ import annotations

from typing import Protocol

from .decision import (
    SafetyDecision,
    SafetyDecisionAction,
    SafetyDecisionSource,
    SafetyEvaluationInput,
)


class SafetyDecisionProvider(Protocol):
    """Return one already-trusted decision for the current request only."""

    async def decide(self, evaluation: SafetyEvaluationInput) -> SafetyDecision:
        """Return an action without retaining or logging the evaluation input."""


class AllowAllSafetyDecisionProvider:
    """Production default pending a separately authorized safety evaluator."""

    async def decide(self, evaluation: SafetyEvaluationInput) -> SafetyDecision:
        if not isinstance(evaluation, SafetyEvaluationInput):
            raise TypeError("evaluation must be a SafetyEvaluationInput.")
        return SafetyDecision(
            action=SafetyDecisionAction.ALLOW,
            reason=None,
            source=SafetyDecisionSource.DEFAULT_ALLOW,
        )
