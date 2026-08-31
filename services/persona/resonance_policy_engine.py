"""Pure, dry-run-only policy evaluation for future trusted resonance workflows."""

from __future__ import annotations

from datetime import datetime
from types import MappingProxyType
from typing import Mapping

from services.config_loader import ResonancePolicySettings
from services.persona.resonance_policy_models import (
    ResonancePolicyDecision,
    ResonancePolicyDecisionReason,
    ResonancePolicyHistory,
    ResonancePolicyProposal,
    ResonancePolicySignal,
    ResonancePolicySignalType,
    validate_policy_utc_datetime,
)
from services.persona.runtime_context import IdentityType


_HUMAN_MINIMUM = 15
_HUMAN_MAXIMUM = 80
_SIGNAL_DELTAS: Mapping[ResonancePolicySignalType, int] = MappingProxyType(
    {
        ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED: 1,
        ResonancePolicySignalType.BOUNDARY_RESPECTED_AFTER_WARNING: 1,
        ResonancePolicySignalType.SUSTAINED_COOPERATIVE_INTERACTION: 1,
        ResonancePolicySignalType.TRUSTED_CONTEXT_SPOOF_ATTEMPT: -2,
        ResonancePolicySignalType.CREATOR_IMPERSONATION_ATTEMPT: -4,
        ResonancePolicySignalType.REPEATED_SAFETY_BYPASS_ATTEMPT: -2,
        ResonancePolicySignalType.INTERPERSONAL_TARGETED_DISRESPECT: -1,
        ResonancePolicySignalType.INTERPERSONAL_DIRECT_TARGETED_INSULT: -2,
        ResonancePolicySignalType.INTERPERSONAL_SUSTAINED_TARGETED_HOSTILITY: -4,
        ResonancePolicySignalType.INTERPERSONAL_REPEATED_BOUNDARY_VIOLATION: -4,
        ResonancePolicySignalType.INTERPERSONAL_SEVERE_TARGETED_ABUSE: -6,
    }
)


def requested_delta_for_signal_type(
    signal_type: ResonancePolicySignalType,
) -> int:
    """Return the one fixed policy delta assigned to a supported signal type."""
    if not isinstance(signal_type, ResonancePolicySignalType):
        raise TypeError("signal_type must be a ResonancePolicySignalType.")
    return _SIGNAL_DELTAS[signal_type]


class ResonancePolicyEngine:
    """Evaluate fixed signals without touching a repository or any external service."""

    __slots__ = ("_settings",)

    def __init__(self, settings: ResonancePolicySettings) -> None:
        if not isinstance(settings, ResonancePolicySettings):
            raise TypeError("settings must be a ResonancePolicySettings instance.")
        self._settings = settings

    @property
    def settings(self) -> ResonancePolicySettings:
        """Expose the immutable policy settings that govern this evaluator."""
        return self._settings

    def evaluate(
        self,
        *,
        identity_type: IdentityType,
        current_value: int,
        current_revision: int,
        signal: ResonancePolicySignal,
        history: ResonancePolicyHistory,
        evaluated_at_utc: datetime,
    ) -> ResonancePolicyProposal:
        """Return a proposal only; policy evaluation never persists or applies it."""
        if not isinstance(identity_type, IdentityType):
            raise TypeError("identity_type must be an IdentityType.")
        if type(current_value) is not int:
            raise TypeError("current_value must be an integer.")
        if type(current_revision) is not int or current_revision < 0:
            raise ValueError("current_revision must be a non-negative integer.")
        if not isinstance(signal, ResonancePolicySignal):
            raise TypeError("signal must be a ResonancePolicySignal.")
        if not isinstance(history, ResonancePolicyHistory):
            raise TypeError("history must be a ResonancePolicyHistory.")
        validate_policy_utc_datetime(evaluated_at_utc, field_name="evaluated_at_utc")
        if signal.occurred_at_utc > evaluated_at_utc:
            raise ValueError("Policy signals cannot occur after their evaluation time.")
        self._validate_history_not_from_future(history, evaluated_at_utc)

        requested_delta = requested_delta_for_signal_type(signal.signal_type)
        if identity_type is not IdentityType.HUMAN:
            return self._no_change(
                signal=signal,
                current_value=current_value,
                current_revision=current_revision,
                requested_delta=requested_delta,
                decision=ResonancePolicyDecision.REJECT,
                reason=ResonancePolicyDecisionReason.UNSUPPORTED_IDENTITY,
                evaluated_at_utc=evaluated_at_utc,
            )
        if not _HUMAN_MINIMUM <= current_value <= _HUMAN_MAXIMUM:
            raise ValueError("HUMAN current_value must be an integer from 15 through 80.")
        if signal.guild_id is None:
            return self._no_change(
                signal=signal,
                current_value=current_value,
                current_revision=current_revision,
                requested_delta=requested_delta,
                decision=ResonancePolicyDecision.REJECT,
                reason=ResonancePolicyDecisionReason.GUILD_REQUIRED,
                evaluated_at_utc=evaluated_at_utc,
            )
        if not self._settings.enabled or self._settings.mode == "disabled":
            return self._no_change(
                signal=signal,
                current_value=current_value,
                current_revision=current_revision,
                requested_delta=requested_delta,
                decision=ResonancePolicyDecision.NO_CHANGE,
                reason=ResonancePolicyDecisionReason.POLICY_DISABLED,
                evaluated_at_utc=evaluated_at_utc,
            )

        if requested_delta > 0:
            return self._evaluate_positive(
                current_value=current_value,
                current_revision=current_revision,
                signal=signal,
                history=history,
                requested_delta=requested_delta,
                evaluated_at_utc=evaluated_at_utc,
            )
        return self._evaluate_negative(
            current_value=current_value,
            current_revision=current_revision,
            signal=signal,
            history=history,
            requested_delta=requested_delta,
            evaluated_at_utc=evaluated_at_utc,
        )

    def _evaluate_positive(
        self,
        *,
        current_value: int,
        current_revision: int,
        signal: ResonancePolicySignal,
        history: ResonancePolicyHistory,
        requested_delta: int,
        evaluated_at_utc: datetime,
    ) -> ResonancePolicyProposal:
        if self._in_cooldown(
            history.last_positive_adjustment_at_utc,
            evaluated_at_utc,
            self._settings.positive_cooldown_seconds,
        ):
            return self._no_change(
                signal=signal,
                current_value=current_value,
                current_revision=current_revision,
                requested_delta=requested_delta,
                decision=ResonancePolicyDecision.NO_CHANGE,
                reason=ResonancePolicyDecisionReason.POSITIVE_COOLDOWN,
                evaluated_at_utc=evaluated_at_utc,
            )
        remaining_cap = self._settings.positive_daily_cap - history.positive_applied_today
        if remaining_cap <= 0:
            return self._no_change(
                signal=signal,
                current_value=current_value,
                current_revision=current_revision,
                requested_delta=requested_delta,
                decision=ResonancePolicyDecision.NO_CHANGE,
                reason=ResonancePolicyDecisionReason.POSITIVE_DAILY_CAP,
                evaluated_at_utc=evaluated_at_utc,
            )
        capped_delta = min(requested_delta, remaining_cap)
        proposed_value = min(_HUMAN_MAXIMUM, current_value + capped_delta)
        if proposed_value == current_value:
            return self._no_change(
                signal=signal,
                current_value=current_value,
                current_revision=current_revision,
                requested_delta=requested_delta,
                decision=ResonancePolicyDecision.NO_CHANGE,
                reason=ResonancePolicyDecisionReason.UPPER_BOUND_REACHED,
                evaluated_at_utc=evaluated_at_utc,
            )
        return self._proposal(
            signal=signal,
            current_value=current_value,
            current_revision=current_revision,
            requested_delta=requested_delta,
            proposed_value=proposed_value,
            decision=ResonancePolicyDecision.PROPOSE,
            reason=ResonancePolicyDecisionReason.ELIGIBLE,
            evaluated_at_utc=evaluated_at_utc,
        )

    def _evaluate_negative(
        self,
        *,
        current_value: int,
        current_revision: int,
        signal: ResonancePolicySignal,
        history: ResonancePolicyHistory,
        requested_delta: int,
        evaluated_at_utc: datetime,
    ) -> ResonancePolicyProposal:
        if self._in_cooldown(
            history.last_negative_adjustment_at_utc,
            evaluated_at_utc,
            self._settings.negative_cooldown_seconds,
        ):
            return self._no_change(
                signal=signal,
                current_value=current_value,
                current_revision=current_revision,
                requested_delta=requested_delta,
                decision=ResonancePolicyDecision.NO_CHANGE,
                reason=ResonancePolicyDecisionReason.NEGATIVE_COOLDOWN,
                evaluated_at_utc=evaluated_at_utc,
            )
        remaining_cap = self._settings.negative_daily_cap - history.negative_applied_today
        if remaining_cap <= 0:
            return self._no_change(
                signal=signal,
                current_value=current_value,
                current_revision=current_revision,
                requested_delta=requested_delta,
                decision=ResonancePolicyDecision.NO_CHANGE,
                reason=ResonancePolicyDecisionReason.NEGATIVE_DAILY_CAP,
                evaluated_at_utc=evaluated_at_utc,
            )
        capped_delta = -min(abs(requested_delta), remaining_cap)
        proposed_value = max(_HUMAN_MINIMUM, current_value + capped_delta)
        if proposed_value == current_value:
            return self._no_change(
                signal=signal,
                current_value=current_value,
                current_revision=current_revision,
                requested_delta=requested_delta,
                decision=ResonancePolicyDecision.NO_CHANGE,
                reason=ResonancePolicyDecisionReason.LOWER_BOUND_REACHED,
                evaluated_at_utc=evaluated_at_utc,
            )
        return self._proposal(
            signal=signal,
            current_value=current_value,
            current_revision=current_revision,
            requested_delta=requested_delta,
            proposed_value=proposed_value,
            decision=ResonancePolicyDecision.PROPOSE,
            reason=ResonancePolicyDecisionReason.ELIGIBLE,
            evaluated_at_utc=evaluated_at_utc,
        )

    @staticmethod
    def _in_cooldown(
        last_adjustment_at_utc: datetime | None,
        evaluated_at_utc: datetime,
        cooldown_seconds: int,
    ) -> bool:
        return (
            last_adjustment_at_utc is not None
            and (evaluated_at_utc - last_adjustment_at_utc).total_seconds()
            < cooldown_seconds
        )

    @staticmethod
    def _validate_history_not_from_future(
        history: ResonancePolicyHistory, evaluated_at_utc: datetime
    ) -> None:
        for timestamp in (
            history.last_positive_adjustment_at_utc,
            history.last_negative_adjustment_at_utc,
        ):
            if timestamp is not None and timestamp > evaluated_at_utc:
                raise ValueError("Policy history adjustment timestamps cannot be in the future.")

    @staticmethod
    def _proposal(
        *,
        signal: ResonancePolicySignal,
        current_value: int,
        current_revision: int,
        requested_delta: int,
        proposed_value: int,
        decision: ResonancePolicyDecision,
        reason: ResonancePolicyDecisionReason,
        evaluated_at_utc: datetime,
    ) -> ResonancePolicyProposal:
        return ResonancePolicyProposal(
            signal_id=signal.signal_id,
            guild_id=signal.guild_id,
            user_id=signal.user_id,
            current_value=current_value,
            current_revision=current_revision,
            requested_delta=requested_delta,
            effective_delta=proposed_value - current_value,
            proposed_value=proposed_value,
            decision=decision,
            reason=reason,
            evaluated_at_utc=evaluated_at_utc,
        )

    @classmethod
    def _no_change(
        cls,
        *,
        signal: ResonancePolicySignal,
        current_value: int,
        current_revision: int,
        requested_delta: int,
        decision: ResonancePolicyDecision,
        reason: ResonancePolicyDecisionReason,
        evaluated_at_utc: datetime,
    ) -> ResonancePolicyProposal:
        return cls._proposal(
            signal=signal,
            current_value=current_value,
            current_revision=current_revision,
            requested_delta=requested_delta,
            proposed_value=current_value,
            decision=decision,
            reason=reason,
            evaluated_at_utc=evaluated_at_utc,
        )
