"""Immutable, content-free persistence models for trusted AMaS resonance."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from services.persona.runtime_context import IdentityType


class ResonanceOperation(StrEnum):
    """Auditable operations reserved for controlled future mutation phases."""

    INITIALIZED = "INITIALIZED"
    ADMIN_SET = "ADMIN_SET"
    POLICY_ADJUSTMENT = "POLICY_ADJUSTMENT"
    IDENTITY_RECLASSIFIED = "IDENTITY_RECLASSIFIED"


class ResonanceActorType(StrEnum):
    """The actor category for one content-free resonance event."""

    SYSTEM = "SYSTEM"
    ADMIN = "ADMIN"
    POLICY = "POLICY"


class ResonanceAdminReasonCode(StrEnum):
    """The only content-free reasons accepted for Creator review actions."""

    CREATOR_REVIEW = "CREATOR_REVIEW"
    RELATIONSHIP_REASSESSMENT = "RELATIONSHIP_REASSESSMENT"
    DATA_CORRECTION = "DATA_CORRECTION"


def validate_discord_decimal_id(value: str, *, field_name: str) -> str:
    """Require a positive, canonical ASCII decimal Discord identifier."""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")
    if not value or not value.isascii() or not value.isdecimal():
        raise ValueError(f"{field_name} must be a positive decimal string.")
    numeric_value = int(value)
    if numeric_value <= 0 or str(numeric_value) != value:
        raise ValueError(f"{field_name} must be a canonical positive decimal string.")
    return value


def _validate_utc_datetime(value: datetime, *, field_name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field_name} must be a datetime.")
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{field_name} must have a UTC timezone.")
    return value


def _validate_resonance_value(identity: IdentityType, value: int) -> int:
    if type(value) is not int:
        raise TypeError("resonance_value must be an integer.")
    if identity is IdentityType.HUMAN and 15 <= value <= 80:
        return value
    if identity is IdentityType.AI_BOT and 0 <= value <= 14:
        return value
    raise ValueError("resonance_value is outside the permitted identity range.")


@dataclass(frozen=True, slots=True)
class ResonanceProfile:
    """One immutable, guild-scoped profile with no display or message data."""

    guild_id: str
    user_id: str
    identity_type: IdentityType
    resonance_value: int
    revision: int
    created_at_utc: datetime
    updated_at_utc: datetime

    def __post_init__(self) -> None:
        validate_discord_decimal_id(self.guild_id, field_name="guild_id")
        validate_discord_decimal_id(self.user_id, field_name="user_id")
        if not isinstance(self.identity_type, IdentityType):
            raise TypeError("identity_type must be an IdentityType.")
        if self.identity_type is IdentityType.CREATOR:
            raise ValueError("CREATOR profiles must not be persisted.")
        _validate_resonance_value(self.identity_type, self.resonance_value)
        if type(self.revision) is not int or self.revision < 1:
            raise ValueError("revision must be an integer greater than or equal to 1.")
        _validate_utc_datetime(self.created_at_utc, field_name="created_at_utc")
        _validate_utc_datetime(self.updated_at_utc, field_name="updated_at_utc")


@dataclass(frozen=True, slots=True)
class ResonanceEvent:
    """Immutable content-free audit record for a resonance profile revision."""

    event_id: str
    guild_id: str
    user_id: str
    identity_type: IdentityType
    operation: ResonanceOperation
    previous_value: int | None
    new_value: int
    revision: int
    actor_type: ResonanceActorType
    actor_user_id: str | None
    reason_code: str | ResonanceAdminReasonCode
    created_at_utc: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise ValueError("event_id must be a non-blank string.")
        validate_discord_decimal_id(self.guild_id, field_name="guild_id")
        validate_discord_decimal_id(self.user_id, field_name="user_id")
        if not isinstance(self.identity_type, IdentityType):
            raise TypeError("identity_type must be an IdentityType.")
        if self.identity_type is IdentityType.CREATOR:
            raise ValueError("CREATOR events must not be persisted.")
        if not isinstance(self.operation, ResonanceOperation):
            raise TypeError("operation must be a ResonanceOperation.")
        if self.previous_value is not None:
            _validate_resonance_value(self.identity_type, self.previous_value)
        _validate_resonance_value(self.identity_type, self.new_value)
        if type(self.revision) is not int or self.revision < 1:
            raise ValueError("revision must be an integer greater than or equal to 1.")
        if not isinstance(self.actor_type, ResonanceActorType):
            raise TypeError("actor_type must be a ResonanceActorType.")
        if self.actor_user_id is not None:
            validate_discord_decimal_id(self.actor_user_id, field_name="actor_user_id")
        if self.operation is ResonanceOperation.ADMIN_SET:
            if self.identity_type is not IdentityType.HUMAN:
                raise ValueError("ADMIN_SET events are permitted only for HUMAN profiles.")
            if self.actor_type is not ResonanceActorType.ADMIN:
                raise ValueError("ADMIN_SET events must have an ADMIN actor.")
            if self.actor_user_id is None:
                raise ValueError("ADMIN_SET events must have an actor_user_id.")
            if not isinstance(self.reason_code, ResonanceAdminReasonCode):
                raise TypeError("ADMIN_SET events must use a ResonanceAdminReasonCode.")
            if self.revision == 1 and self.previous_value is not None:
                raise ValueError("Revision 1 ADMIN_SET events must not have a previous_value.")
            if self.revision > 1 and self.previous_value is None:
                raise ValueError("Later ADMIN_SET events must have a previous_value.")
            if self.previous_value == self.new_value:
                raise ValueError("ADMIN_SET events must change the resonance value.")
        elif self.operation is ResonanceOperation.POLICY_ADJUSTMENT:
            if self.identity_type is not IdentityType.HUMAN:
                raise ValueError("POLICY_ADJUSTMENT events are permitted only for HUMAN profiles.")
            if self.actor_type is not ResonanceActorType.POLICY:
                raise ValueError("POLICY_ADJUSTMENT events must have a POLICY actor.")
            if self.actor_user_id is not None:
                raise ValueError("POLICY_ADJUSTMENT events must not have an actor_user_id.")
            if self.previous_value is None or self.previous_value == self.new_value:
                raise ValueError("POLICY_ADJUSTMENT events must change a previous HUMAN value.")
            if not isinstance(self.reason_code, str):
                raise TypeError("POLICY_ADJUSTMENT events must use a canonical policy reason code.")
            # Local imports avoid a module-level model/codec import cycle.
            from services.persona.resonance_policy_models import validate_policy_signal_id
            from services.persona.resonance_policy_reason_codec import decode_policy_reason_code

            validate_policy_signal_id(self.event_id, field_name="event_id")
            decode_policy_reason_code(self.reason_code)
        elif not isinstance(self.reason_code, str) or not self.reason_code.strip():
            raise ValueError("reason_code must be a non-blank string.")
        _validate_utc_datetime(self.created_at_utc, field_name="created_at_utc")
        if self.operation is ResonanceOperation.INITIALIZED:
            if self.identity_type is not IdentityType.HUMAN:
                raise ValueError("INITIALIZED events are permitted only for HUMAN profiles.")
            if self.previous_value is not None:
                raise ValueError("INITIALIZED events must not have a previous_value.")
            if self.revision != 1:
                raise ValueError("INITIALIZED events must have revision 1.")
            if self.actor_type is not ResonanceActorType.SYSTEM:
                raise ValueError("INITIALIZED events must have a SYSTEM actor.")
            if self.actor_user_id is not None:
                raise ValueError("INITIALIZED events must not have an actor_user_id.")
            if self.reason_code != "DEFAULT_HUMAN_PROFILE":
                raise ValueError(
                    "INITIALIZED events must use DEFAULT_HUMAN_PROFILE as the reason_code."
                )


@dataclass(frozen=True, slots=True)
class ResonanceMutationResult:
    """One atomically committed HUMAN profile revision and its audit event."""

    profile: ResonanceProfile
    event: ResonanceEvent

    def __post_init__(self) -> None:
        if not isinstance(self.profile, ResonanceProfile):
            raise TypeError("profile must be a ResonanceProfile.")
        if not isinstance(self.event, ResonanceEvent):
            raise TypeError("event must be a ResonanceEvent.")
        if self.profile.identity_type is not IdentityType.HUMAN:
            raise ValueError("Admin resonance mutations may only return HUMAN profiles.")
        if (
            self.event.guild_id != self.profile.guild_id
            or self.event.user_id != self.profile.user_id
            or self.event.identity_type is not self.profile.identity_type
            or self.event.operation is not ResonanceOperation.ADMIN_SET
            or self.event.new_value != self.profile.resonance_value
            or self.event.revision != self.profile.revision
        ):
            raise ValueError("Mutation profile and event must describe the same ADMIN_SET revision.")
