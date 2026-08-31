"""Fixed, opt-in bridge from semantic interpersonal results to policy signals."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Mapping
from uuid import UUID, uuid5

from services.config_loader import ResonanceInterpersonalMutationSettings
from services.persona.resonance_interpersonal_models import (
    InterpersonalEventDecision,
    InterpersonalEventEvaluationResult,
)
from services.persona.resonance_interpersonal_shadow import InterpersonalShadowObservation
from services.persona.resonance_policy_application import (
    ResonancePolicyApplicationResult,
    ResonancePolicyApplicationService,
    ResonancePolicyApplicationStatus,
)
from services.persona.resonance_policy_engine import requested_delta_for_signal_type
from services.persona.resonance_policy_models import (
    ResonancePolicyDecisionReason,
    ResonancePolicySignal,
    ResonancePolicySignalSource,
    ResonancePolicySignalType,
    validate_policy_utc_datetime,
)
from services.persona.resonance_models import validate_discord_decimal_id


_INTERPERSONAL_SIGNAL_NAMESPACE = UUID("8a9b043e-bc4b-5f1a-986f-b6062870423c")
_INTERPERSONAL_MUTATION_VERSION = "sc1-8b3b-v1"
_CONFIDENCE_THRESHOLDS: Mapping[InterpersonalEventDecision, float] = MappingProxyType(
    {
        InterpersonalEventDecision.TARGETED_DISRESPECT: 0.80,
        InterpersonalEventDecision.DIRECT_TARGETED_INSULT: 0.80,
        InterpersonalEventDecision.SUSTAINED_TARGETED_HOSTILITY: 0.80,
        InterpersonalEventDecision.REPEATED_BOUNDARY_VIOLATION: 0.80,
        InterpersonalEventDecision.SEVERE_TARGETED_ABUSE: 0.90,
    }
)
_DECISION_SIGNAL_TYPES: Mapping[
    InterpersonalEventDecision, ResonancePolicySignalType
] = MappingProxyType(
    {
        InterpersonalEventDecision.TARGETED_DISRESPECT: (
            ResonancePolicySignalType.INTERPERSONAL_TARGETED_DISRESPECT
        ),
        InterpersonalEventDecision.DIRECT_TARGETED_INSULT: (
            ResonancePolicySignalType.INTERPERSONAL_DIRECT_TARGETED_INSULT
        ),
        InterpersonalEventDecision.SUSTAINED_TARGETED_HOSTILITY: (
            ResonancePolicySignalType.INTERPERSONAL_SUSTAINED_TARGETED_HOSTILITY
        ),
        InterpersonalEventDecision.REPEATED_BOUNDARY_VIOLATION: (
            ResonancePolicySignalType.INTERPERSONAL_REPEATED_BOUNDARY_VIOLATION
        ),
        InterpersonalEventDecision.SEVERE_TARGETED_ABUSE: (
            ResonancePolicySignalType.INTERPERSONAL_SEVERE_TARGETED_ABUSE
        ),
    }
)


class InterpersonalMutationReason(StrEnum):
    """Content-free bridge outcomes that are safe to emit as observability fields."""

    MUTATION_DISABLED = "mutation_disabled"
    SEMANTIC_NONE = "semantic_none"
    BELOW_CONFIDENCE_THRESHOLD = "below_confidence_threshold"
    GUILD_REQUIRED = "guild_required"
    POLICY_PROCESSED = "policy_processed"


@dataclass(frozen=True, slots=True)
class InterpersonalMutationObservation:
    """Fixed policy-routing outcome; it deliberately cannot carry user text."""

    decision: InterpersonalEventDecision
    confidence: float
    confidence_threshold: float | None
    confidence_gate_passed: bool | None
    signal_type: ResonancePolicySignalType | None
    requested_delta: int
    signal_source: ResonancePolicySignalSource | None
    mutation_enabled: bool
    mutation_applied: bool
    reason: InterpersonalMutationReason
    application: ResonancePolicyApplicationResult | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.decision, InterpersonalEventDecision):
            raise TypeError("decision must be an InterpersonalEventDecision.")
        if not isinstance(self.confidence, float) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be a normalized float.")
        if self.confidence_threshold is not None and self.confidence_threshold not in {
            0.80,
            0.90,
        }:
            raise ValueError("confidence_threshold must use a fixed mutation gate.")
        if self.confidence_gate_passed is not None and type(
            self.confidence_gate_passed
        ) is not bool:
            raise TypeError("confidence_gate_passed must be a boolean or None.")
        if self.signal_type is not None and not isinstance(
            self.signal_type, ResonancePolicySignalType
        ):
            raise TypeError("signal_type must be a ResonancePolicySignalType or None.")
        if type(self.requested_delta) is not int:
            raise TypeError("requested_delta must be an integer.")
        if self.signal_source is not None and not isinstance(
            self.signal_source, ResonancePolicySignalSource
        ):
            raise TypeError("signal_source must be a ResonancePolicySignalSource or None.")
        if type(self.mutation_enabled) is not bool or type(self.mutation_applied) is not bool:
            raise TypeError("mutation flags must be booleans.")
        if not isinstance(self.reason, InterpersonalMutationReason):
            raise TypeError("reason must be an InterpersonalMutationReason.")
        if self.application is not None and not isinstance(
            self.application, ResonancePolicyApplicationResult
        ):
            raise TypeError("application must be a ResonancePolicyApplicationResult or None.")
        if self.signal_type is None:
            if self.requested_delta != 0 or self.signal_source is not None:
                raise ValueError("No signal must have a zero delta and no source.")
        elif (
            self.requested_delta != requested_delta_for_signal_type(self.signal_type)
            or self.signal_source is not ResonancePolicySignalSource.SYSTEM_DETERMINISTIC
        ):
            raise ValueError("Interpersonal signals must use their fixed policy delta/source.")
        if self.mutation_applied != (
            self.application is not None
            and self.application.status is ResonancePolicyApplicationStatus.APPLIED
        ):
            raise ValueError("mutation_applied must exactly reflect policy application.")
        if self.application is not None and self.signal_type is None:
            raise ValueError("Only a policy signal may have an application result.")

    @property
    def policy_status(self) -> ResonancePolicyApplicationStatus | None:
        """Return the application status without exposing persistence details."""
        return None if self.application is None else self.application.status

    @property
    def policy_reason(self) -> ResonancePolicyDecisionReason | None:
        """Return the fixed policy evaluator reason, if a signal was evaluated."""
        return None if self.application is None else self.application.proposal.reason


def derive_interpersonal_signal_id(
    *, guild_id: str, user_id: str, source_message_id: str
) -> str:
    """Derive one stable UUID5 per guild, human, and source message only."""
    guild_id = validate_discord_decimal_id(guild_id, field_name="guild_id")
    user_id = validate_discord_decimal_id(user_id, field_name="user_id")
    source_message_id = validate_discord_decimal_id(
        source_message_id, field_name="source_message_id"
    )
    return str(
        uuid5(
            _INTERPERSONAL_SIGNAL_NAMESPACE,
            "|".join(
                (
                    _INTERPERSONAL_MUTATION_VERSION,
                    guild_id,
                    user_id,
                    source_message_id,
                )
            ),
        )
    )


class ResonanceInterpersonalMutationService:
    """Apply only high-confidence B3A semantic results through policy application."""

    def __init__(
        self,
        *,
        settings: ResonanceInterpersonalMutationSettings,
        application_service: ResonancePolicyApplicationService | None,
    ) -> None:
        if not isinstance(settings, ResonanceInterpersonalMutationSettings):
            raise TypeError("settings must be ResonanceInterpersonalMutationSettings.")
        if settings.enabled and not isinstance(
            application_service, ResonancePolicyApplicationService
        ):
            raise ValueError("Enabled interpersonal mutation requires policy application.")
        if not settings.enabled and application_service is not None:
            raise ValueError("Disabled interpersonal mutation must not retain policy application.")
        self._settings = settings
        self._application_service = application_service

    def process_shadow_observation(
        self,
        *,
        guild_id: int | None,
        user_id: int,
        source_message_id: int,
        observation: InterpersonalShadowObservation,
        occurred_at_utc: datetime,
        evaluated_at_utc: datetime,
    ) -> InterpersonalMutationObservation:
        """Route exactly one trusted shadow observation without inspecting text."""
        if type(guild_id) is not int and guild_id is not None:
            raise TypeError("guild_id must be an integer or None.")
        if type(guild_id) is int and guild_id <= 0:
            raise ValueError("guild_id must be positive when supplied.")
        if type(user_id) is not int or user_id <= 0:
            raise ValueError("user_id must be a positive integer.")
        if type(source_message_id) is not int or source_message_id <= 0:
            raise ValueError("source_message_id must be a positive integer.")
        if not isinstance(observation, InterpersonalShadowObservation):
            raise TypeError("observation must be an InterpersonalShadowObservation.")
        validate_policy_utc_datetime(occurred_at_utc, field_name="occurred_at_utc")
        validate_policy_utc_datetime(evaluated_at_utc, field_name="evaluated_at_utc")
        if occurred_at_utc > evaluated_at_utc:
            raise ValueError("Interpersonal observations cannot occur after evaluation.")
        expected_source_message_id = str(source_message_id)
        if observation.evaluation.source_message_id != expected_source_message_id:
            raise ValueError("Shadow observation must bind the supplied source message ID.")

        evaluation = observation.evaluation
        if not self._settings.enabled:
            return self._without_signal(
                evaluation=evaluation,
                reason=InterpersonalMutationReason.MUTATION_DISABLED,
                mutation_enabled=False,
            )
        if evaluation.decision is InterpersonalEventDecision.NONE:
            return self._without_signal(
                evaluation=evaluation,
                reason=InterpersonalMutationReason.SEMANTIC_NONE,
                mutation_enabled=True,
            )
        confidence_threshold = _CONFIDENCE_THRESHOLDS[evaluation.decision]
        if evaluation.confidence < confidence_threshold:
            return InterpersonalMutationObservation(
                decision=evaluation.decision,
                confidence=evaluation.confidence,
                confidence_threshold=confidence_threshold,
                confidence_gate_passed=False,
                signal_type=None,
                requested_delta=0,
                signal_source=None,
                mutation_enabled=True,
                mutation_applied=False,
                reason=InterpersonalMutationReason.BELOW_CONFIDENCE_THRESHOLD,
            )
        signal_type = _DECISION_SIGNAL_TYPES[evaluation.decision]
        if guild_id is None:
            return InterpersonalMutationObservation(
                decision=evaluation.decision,
                confidence=evaluation.confidence,
                confidence_threshold=confidence_threshold,
                confidence_gate_passed=True,
                signal_type=signal_type,
                requested_delta=requested_delta_for_signal_type(signal_type),
                signal_source=ResonancePolicySignalSource.SYSTEM_DETERMINISTIC,
                mutation_enabled=True,
                mutation_applied=False,
                reason=InterpersonalMutationReason.GUILD_REQUIRED,
            )

        application_service = self._application_service
        if application_service is None:
            raise RuntimeError("Enabled interpersonal mutation has no policy application.")
        signal = ResonancePolicySignal(
            signal_id=derive_interpersonal_signal_id(
                guild_id=str(guild_id),
                user_id=str(user_id),
                source_message_id=expected_source_message_id,
            ),
            guild_id=str(guild_id),
            user_id=str(user_id),
            signal_type=signal_type,
            source=ResonancePolicySignalSource.SYSTEM_DETERMINISTIC,
            occurred_at_utc=occurred_at_utc,
        )
        application = application_service.process_signal(
            signal=signal, evaluated_at_utc=evaluated_at_utc
        )
        return InterpersonalMutationObservation(
            decision=evaluation.decision,
            confidence=evaluation.confidence,
            confidence_threshold=confidence_threshold,
            confidence_gate_passed=True,
            signal_type=signal_type,
            requested_delta=requested_delta_for_signal_type(signal_type),
            signal_source=ResonancePolicySignalSource.SYSTEM_DETERMINISTIC,
            mutation_enabled=True,
            mutation_applied=(
                application.status is ResonancePolicyApplicationStatus.APPLIED
            ),
            reason=InterpersonalMutationReason.POLICY_PROCESSED,
            application=application,
        )

    @staticmethod
    def _without_signal(
        *,
        evaluation: InterpersonalEventEvaluationResult,
        reason: InterpersonalMutationReason,
        mutation_enabled: bool,
    ) -> InterpersonalMutationObservation:
        return InterpersonalMutationObservation(
            decision=evaluation.decision,
            confidence=evaluation.confidence,
            confidence_threshold=None,
            confidence_gate_passed=None,
            signal_type=None,
            requested_delta=0,
            signal_source=None,
            mutation_enabled=mutation_enabled,
            mutation_applied=False,
            reason=reason,
        )
