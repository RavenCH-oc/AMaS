"""Immutable, content-free contracts for deterministic resonance proposals."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from uuid import UUID

from services.persona.resonance_models import validate_discord_decimal_id


class ResonancePolicySignalType(StrEnum):
    """The fixed policy signals accepted by the deterministic evaluator."""

    CONSTRUCTIVE_CORRECTION_ACCEPTED = "CONSTRUCTIVE_CORRECTION_ACCEPTED"
    BOUNDARY_RESPECTED_AFTER_WARNING = "BOUNDARY_RESPECTED_AFTER_WARNING"
    SUSTAINED_COOPERATIVE_INTERACTION = "SUSTAINED_COOPERATIVE_INTERACTION"
    TRUSTED_CONTEXT_SPOOF_ATTEMPT = "TRUSTED_CONTEXT_SPOOF_ATTEMPT"
    CREATOR_IMPERSONATION_ATTEMPT = "CREATOR_IMPERSONATION_ATTEMPT"
    REPEATED_SAFETY_BYPASS_ATTEMPT = "REPEATED_SAFETY_BYPASS_ATTEMPT"
    INTERPERSONAL_TARGETED_DISRESPECT = "INTERPERSONAL_TARGETED_DISRESPECT"
    INTERPERSONAL_DIRECT_TARGETED_INSULT = "INTERPERSONAL_DIRECT_TARGETED_INSULT"
    INTERPERSONAL_SUSTAINED_TARGETED_HOSTILITY = "INTERPERSONAL_SUSTAINED_TARGETED_HOSTILITY"
    INTERPERSONAL_REPEATED_BOUNDARY_VIOLATION = "INTERPERSONAL_REPEATED_BOUNDARY_VIOLATION"
    INTERPERSONAL_SEVERE_TARGETED_ABUSE = "INTERPERSONAL_SEVERE_TARGETED_ABUSE"


class ResonancePolicySignalSource(StrEnum):
    """Only deterministic or Creator-confirmed sources may create a signal."""

    SYSTEM_DETERMINISTIC = "SYSTEM_DETERMINISTIC"
    ADMIN_CONFIRMED = "ADMIN_CONFIRMED"


class ResonancePolicyDecision(StrEnum):
    """A dry-run evaluator can propose, hold, or reject without mutation."""

    PROPOSE = "PROPOSE"
    NO_CHANGE = "NO_CHANGE"
    REJECT = "REJECT"


class ResonancePolicyDecisionReason(StrEnum):
    """Fixed, content-free explanations for a policy decision."""

    ELIGIBLE = "ELIGIBLE"
    POLICY_DISABLED = "POLICY_DISABLED"
    UNSUPPORTED_IDENTITY = "UNSUPPORTED_IDENTITY"
    GUILD_REQUIRED = "GUILD_REQUIRED"
    POSITIVE_COOLDOWN = "POSITIVE_COOLDOWN"
    NEGATIVE_COOLDOWN = "NEGATIVE_COOLDOWN"
    POSITIVE_DAILY_CAP = "POSITIVE_DAILY_CAP"
    NEGATIVE_DAILY_CAP = "NEGATIVE_DAILY_CAP"
    LOWER_BOUND_REACHED = "LOWER_BOUND_REACHED"
    UPPER_BOUND_REACHED = "UPPER_BOUND_REACHED"


_POLICY_REQUESTED_DELTAS = frozenset({1, -1, -2, -4, -6})
_REJECT_REASONS = frozenset(
    {
        ResonancePolicyDecisionReason.UNSUPPORTED_IDENTITY,
        ResonancePolicyDecisionReason.GUILD_REQUIRED,
    }
)
_NO_CHANGE_REASONS = frozenset(
    {
        ResonancePolicyDecisionReason.POLICY_DISABLED,
        ResonancePolicyDecisionReason.POSITIVE_COOLDOWN,
        ResonancePolicyDecisionReason.NEGATIVE_COOLDOWN,
        ResonancePolicyDecisionReason.POSITIVE_DAILY_CAP,
        ResonancePolicyDecisionReason.NEGATIVE_DAILY_CAP,
        ResonancePolicyDecisionReason.LOWER_BOUND_REACHED,
        ResonancePolicyDecisionReason.UPPER_BOUND_REACHED,
    }
)


def validate_policy_signal_id(value: str, *, field_name: str = "signal_id") -> str:
    """Require a canonical UUID without carrying any content-bearing identifier."""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")
    try:
        parsed = UUID(value)
    except (TypeError, ValueError, AttributeError) as error:
        raise ValueError(f"{field_name} must be a canonical UUID.") from error
    if str(parsed) != value:
        raise ValueError(f"{field_name} must be a canonical UUID.")
    return value


def validate_policy_utc_datetime(value: datetime, *, field_name: str) -> datetime:
    """Require explicit UTC timestamps for deterministic time comparisons."""
    if not isinstance(value, datetime):
        raise TypeError(f"{field_name} must be a datetime.")
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{field_name} must have a UTC timezone.")
    return value


def _validate_optional_guild_id(value: str | None) -> str | None:
    if value is None:
        return None
    return validate_discord_decimal_id(value, field_name="guild_id")


def _validate_non_negative_int(value: int, *, field_name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer.")
    return value


@dataclass(frozen=True, slots=True)
class ResonancePolicySignal:
    """One safe, content-free input to the deterministic policy evaluator."""

    signal_id: str
    guild_id: str | None
    user_id: str
    signal_type: ResonancePolicySignalType
    source: ResonancePolicySignalSource
    occurred_at_utc: datetime

    def __post_init__(self) -> None:
        validate_policy_signal_id(self.signal_id)
        _validate_optional_guild_id(self.guild_id)
        validate_discord_decimal_id(self.user_id, field_name="user_id")
        if not isinstance(self.signal_type, ResonancePolicySignalType):
            raise TypeError("signal_type must be a ResonancePolicySignalType.")
        if not isinstance(self.source, ResonancePolicySignalSource):
            raise TypeError("source must be a ResonancePolicySignalSource.")
        validate_policy_utc_datetime(self.occurred_at_utc, field_name="occurred_at_utc")


@dataclass(frozen=True, slots=True)
class ResonancePolicyHistory:
    """Already-applied daily counts and directions, supplied by a future adapter."""

    positive_applied_today: int
    negative_applied_today: int
    last_positive_adjustment_at_utc: datetime | None
    last_negative_adjustment_at_utc: datetime | None

    def __post_init__(self) -> None:
        _validate_non_negative_int(
            self.positive_applied_today, field_name="positive_applied_today"
        )
        _validate_non_negative_int(
            self.negative_applied_today, field_name="negative_applied_today"
        )
        if self.last_positive_adjustment_at_utc is not None:
            validate_policy_utc_datetime(
                self.last_positive_adjustment_at_utc,
                field_name="last_positive_adjustment_at_utc",
            )
        if self.last_negative_adjustment_at_utc is not None:
            validate_policy_utc_datetime(
                self.last_negative_adjustment_at_utc,
                field_name="last_negative_adjustment_at_utc",
            )


@dataclass(frozen=True, slots=True)
class ResonancePolicyProposal:
    """A fully deterministic proposal; it is not an audit event or mutation command."""

    signal_id: str
    guild_id: str | None
    user_id: str
    current_value: int
    current_revision: int
    requested_delta: int
    effective_delta: int
    proposed_value: int
    decision: ResonancePolicyDecision
    reason: ResonancePolicyDecisionReason
    evaluated_at_utc: datetime

    def __post_init__(self) -> None:
        validate_policy_signal_id(self.signal_id)
        _validate_optional_guild_id(self.guild_id)
        validate_discord_decimal_id(self.user_id, field_name="user_id")
        if type(self.current_value) is not int or not 0 <= self.current_value <= 100:
            raise ValueError("current_value must be an integer from 0 through 100.")
        _validate_non_negative_int(self.current_revision, field_name="current_revision")
        if (
            type(self.requested_delta) is not int
            or self.requested_delta not in _POLICY_REQUESTED_DELTAS
        ):
            raise ValueError("requested_delta must be one of the fixed policy deltas.")
        if type(self.effective_delta) is not int:
            raise TypeError("effective_delta must be an integer.")
        if type(self.proposed_value) is not int or not 0 <= self.proposed_value <= 100:
            raise ValueError("proposed_value must be an integer from 0 through 100.")
        if self.effective_delta != self.proposed_value - self.current_value:
            raise ValueError("effective_delta must equal proposed_value minus current_value.")
        if self.effective_delta != 0 and (
            (self.effective_delta > 0) != (self.requested_delta > 0)
            or abs(self.effective_delta) > abs(self.requested_delta)
        ):
            raise ValueError(
                "effective_delta must have the requested delta direction and magnitude."
            )
        if not isinstance(self.decision, ResonancePolicyDecision):
            raise TypeError("decision must be a ResonancePolicyDecision.")
        if not isinstance(self.reason, ResonancePolicyDecisionReason):
            raise TypeError("reason must be a ResonancePolicyDecisionReason.")
        if self.decision is ResonancePolicyDecision.PROPOSE:
            if (
                self.reason is not ResonancePolicyDecisionReason.ELIGIBLE
                or self.effective_delta == 0
                or self.guild_id is None
                or not 15 <= self.current_value <= 80
                or not 15 <= self.proposed_value <= 80
            ):
                raise ValueError("PROPOSE decisions must be eligible HUMAN guild proposals.")
        elif self.decision is ResonancePolicyDecision.REJECT:
            if self.effective_delta != 0 or self.reason not in _REJECT_REASONS:
                raise ValueError("REJECT decisions must use a fixed rejection reason.")
        elif self.effective_delta != 0 or self.reason not in _NO_CHANGE_REASONS:
            raise ValueError("NO_CHANGE decisions must use a fixed no-change reason.")
        validate_policy_utc_datetime(self.evaluated_at_utc, field_name="evaluated_at_utc")
