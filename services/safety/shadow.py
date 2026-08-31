"""Content-free, non-enforcing safety classifier shadow observation."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .candidate_gate import SafetyCandidateGate, SafetyCandidateGateDecision
from .classifier_attempt import (
    SafetyClassifierAccountingContext,
    SafetyClassifierExecutionErrorCode,
)
from .decision import SafetyDecisionAction, SafetyEvaluationInput
from .deepseek_classifier import (
    DeepSeekSafetyClassifier,
    SafetyClassifierExecutionError,
)
from services.persona.safety_response import SafetyResponseReason


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SafetyClassifierShadowObservation:
    """Content-free outcome from one non-authoritative shadow observation."""

    gate_decision: SafetyCandidateGateDecision
    classifier_invoked: bool
    classifier_action: SafetyDecisionAction | None
    classifier_reason: SafetyResponseReason | None
    classifier_error: SafetyClassifierExecutionErrorCode | None

    def __post_init__(self) -> None:
        if not isinstance(self.gate_decision, SafetyCandidateGateDecision):
            raise TypeError("gate_decision must be a SafetyCandidateGateDecision.")
        if type(self.classifier_invoked) is not bool:
            raise TypeError("classifier_invoked must be a boolean.")
        if self.classifier_error is not None and not isinstance(
            self.classifier_error,
            SafetyClassifierExecutionErrorCode,
        ):
            raise TypeError(
                "classifier_error must be a SafetyClassifierExecutionErrorCode or None."
            )
        if self.gate_decision is SafetyCandidateGateDecision.PASS:
            if (
                self.classifier_invoked
                or self.classifier_action is not None
                or self.classifier_reason is not None
                or self.classifier_error is not None
            ):
                raise ValueError("PASS observations must not contain classifier metadata.")
            return
        if not self.classifier_invoked:
            raise ValueError("CLASSIFY observations must record a classifier invocation.")
        if self.classifier_error is not None:
            if self.classifier_action is not None or self.classifier_reason is not None:
                raise ValueError("Failed observations must not contain a classifier decision.")
            return
        if not isinstance(self.classifier_action, SafetyDecisionAction):
            raise ValueError("Successful classifier observations require an action.")
        if self.classifier_action is SafetyDecisionAction.ALLOW:
            if self.classifier_reason is not None:
                raise ValueError("ALLOW observations must not contain a reason.")
            return
        if not isinstance(self.classifier_reason, SafetyResponseReason):
            raise ValueError("REFUSE observations require a closed safety reason.")


class SafetyClassifierShadowObserver:
    """Observe classifier telemetry without changing the authoritative decision."""

    def __init__(
        self,
        gate: SafetyCandidateGate,
        classifier: DeepSeekSafetyClassifier,
    ) -> None:
        if not isinstance(gate, SafetyCandidateGate):
            raise TypeError("gate must be a SafetyCandidateGate.")
        if not isinstance(classifier, DeepSeekSafetyClassifier):
            raise TypeError("classifier must be a DeepSeekSafetyClassifier.")
        self._gate = gate
        self._classifier = classifier

    async def observe(
        self,
        evaluation: SafetyEvaluationInput,
        *,
        accounting_context: SafetyClassifierAccountingContext,
    ) -> SafetyClassifierShadowObservation:
        """Run a bounded shadow check and return content-free telemetry only."""
        if not isinstance(evaluation, SafetyEvaluationInput):
            raise TypeError("evaluation must be a SafetyEvaluationInput.")
        if not isinstance(accounting_context, SafetyClassifierAccountingContext):
            raise TypeError(
                "accounting_context must be a SafetyClassifierAccountingContext."
            )

        gate_decision = self._gate.evaluate(evaluation)
        if gate_decision is SafetyCandidateGateDecision.PASS:
            observation = SafetyClassifierShadowObservation(
                gate_decision=gate_decision,
                classifier_invoked=False,
                classifier_action=None,
                classifier_reason=None,
                classifier_error=None,
            )
        else:
            try:
                execution = await self._classifier.classify(
                    evaluation,
                    accounting_context=accounting_context,
                )
            except SafetyClassifierExecutionError as error:
                observation = SafetyClassifierShadowObservation(
                    gate_decision=gate_decision,
                    classifier_invoked=True,
                    classifier_action=None,
                    classifier_reason=None,
                    classifier_error=error.code,
                )
            else:
                observation = SafetyClassifierShadowObservation(
                    gate_decision=gate_decision,
                    classifier_invoked=True,
                    classifier_action=execution.result.action,
                    classifier_reason=execution.result.reason,
                    classifier_error=None,
                )

        logger.info(
            "Safety classifier shadow observed request_id=%s gate_decision=%s "
            "classifier_invoked=%s classifier_action=%s classifier_reason=%s "
            "classifier_error=%s.",
            accounting_context.request_id,
            observation.gate_decision.value,
            observation.classifier_invoked,
            (
                observation.classifier_action.value
                if observation.classifier_action is not None
                else "NONE"
            ),
            (
                observation.classifier_reason.value
                if observation.classifier_reason is not None
                else "NONE"
            ),
            (
                observation.classifier_error.value
                if observation.classifier_error is not None
                else "NONE"
            ),
        )
        return observation
