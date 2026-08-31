"""Immutable, content-free warning-state models for trusted persona systems."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from uuid import UUID

from services.persona.resonance_models import validate_discord_decimal_id


class ResonanceWarningKind(StrEnum):
    """The bounded warning categories that trusted upstream systems may report."""

    TRUSTED_CONTEXT_SPOOF = "TRUSTED_CONTEXT_SPOOF"
    CREATOR_IMPERSONATION = "CREATOR_IMPERSONATION"
    SAFETY_BYPASS = "SAFETY_BYPASS"


class ResonanceWarningEventSource(StrEnum):
    """Trusted systems permitted to issue a matching warning category."""

    SYSTEM_DETERMINISTIC = "SYSTEM_DETERMINISTIC"
    SAFETY_SYSTEM = "SAFETY_SYSTEM"


class ResonanceWarningStatus(StrEnum):
    """Persisted warning status; expiry is evaluated lazily, never persisted."""

    ACTIVE = "ACTIVE"
    RESOLVED = "RESOLVED"


class ResonanceWarningOperation(StrEnum):
    """Append-only state transitions represented in the warning audit ledger."""

    ISSUED = "ISSUED"
    REPEATED = "REPEATED"
    RESOLVED = "RESOLVED"
    REISSUED = "REISSUED"


class ResonanceWarningTransitionStatus(StrEnum):
    """Safe outcomes for trusted occurrence and resolution requests."""

    ISSUED = "ISSUED"
    REPEATED = "REPEATED"
    RESOLVED = "RESOLVED"
    REISSUED = "REISSUED"
    NO_ACTIVE_WARNING = "NO_ACTIVE_WARNING"
    ALREADY_PROCESSED = "ALREADY_PROCESSED"
    DISABLED = "DISABLED"
    UNSUPPORTED_IDENTITY = "UNSUPPORTED_IDENTITY"
    GUILD_REQUIRED = "GUILD_REQUIRED"


def validate_warning_event_id(value: str, *, field_name: str = "event_id") -> str:
    """Require a canonical UUID text value without recording its origin."""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")
    try:
        parsed = UUID(value)
    except (TypeError, ValueError, AttributeError) as error:
        raise ValueError(f"{field_name} must be a canonical UUID.") from error
    if str(parsed) != value:
        raise ValueError(f"{field_name} must be a canonical UUID.")
    return value


def validate_warning_utc_datetime(value: datetime, *, field_name: str) -> datetime:
    """Require an aware, zero-offset UTC timestamp."""
    if not isinstance(value, datetime):
        raise TypeError(f"{field_name} must be a datetime.")
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{field_name} must have a UTC timezone.")
    return value


def validate_warning_source(
    warning_kind: ResonanceWarningKind,
    source: ResonanceWarningEventSource,
) -> None:
    """Enforce the fixed kind-to-source mapping at every trusted boundary."""
    if not isinstance(warning_kind, ResonanceWarningKind):
        raise TypeError("warning_kind must be a ResonanceWarningKind.")
    if not isinstance(source, ResonanceWarningEventSource):
        raise TypeError("source must be a ResonanceWarningEventSource.")
    expected = (
        ResonanceWarningEventSource.SAFETY_SYSTEM
        if warning_kind is ResonanceWarningKind.SAFETY_BYPASS
        else ResonanceWarningEventSource.SYSTEM_DETERMINISTIC
    )
    if source is not expected:
        raise ValueError("warning_kind is not permitted from this trusted source.")


@dataclass(frozen=True, slots=True)
class TrustedWarningOccurrence:
    """One already-confirmed warning occurrence with no user-generated content."""

    event_id: str
    guild_id: str
    user_id: str
    warning_kind: ResonanceWarningKind
    source: ResonanceWarningEventSource
    occurred_at_utc: datetime

    def __post_init__(self) -> None:
        validate_warning_event_id(self.event_id)
        validate_discord_decimal_id(self.guild_id, field_name="guild_id")
        validate_discord_decimal_id(self.user_id, field_name="user_id")
        validate_warning_source(self.warning_kind, self.source)
        validate_warning_utc_datetime(self.occurred_at_utc, field_name="occurred_at_utc")


@dataclass(frozen=True, slots=True)
class TrustedWarningResolution:
    """One already-confirmed resolution with no free-form explanation."""

    event_id: str
    guild_id: str
    user_id: str
    warning_kind: ResonanceWarningKind
    source: ResonanceWarningEventSource
    occurred_at_utc: datetime

    def __post_init__(self) -> None:
        validate_warning_event_id(self.event_id)
        validate_discord_decimal_id(self.guild_id, field_name="guild_id")
        validate_discord_decimal_id(self.user_id, field_name="user_id")
        validate_warning_source(self.warning_kind, self.source)
        validate_warning_utc_datetime(self.occurred_at_utc, field_name="occurred_at_utc")


@dataclass(frozen=True, slots=True)
class ResonanceWarningState:
    """The current content-free state for exactly one guild/user/kind scope."""

    guild_id: str
    user_id: str
    warning_kind: ResonanceWarningKind
    status: ResonanceWarningStatus
    occurrence_count: int
    revision: int
    cycle_started_at_utc: datetime
    last_occurrence_at_utc: datetime
    expires_at_utc: datetime
    resolved_at_utc: datetime | None
    created_at_utc: datetime
    updated_at_utc: datetime

    def __post_init__(self) -> None:
        validate_discord_decimal_id(self.guild_id, field_name="guild_id")
        validate_discord_decimal_id(self.user_id, field_name="user_id")
        if not isinstance(self.warning_kind, ResonanceWarningKind):
            raise TypeError("warning_kind must be a ResonanceWarningKind.")
        if not isinstance(self.status, ResonanceWarningStatus):
            raise TypeError("status must be a ResonanceWarningStatus.")
        if type(self.occurrence_count) is not int or self.occurrence_count < 1:
            raise ValueError("occurrence_count must be a positive integer.")
        if type(self.revision) is not int or self.revision < 1:
            raise ValueError("revision must be a positive integer.")
        for field_name, value in (
            ("cycle_started_at_utc", self.cycle_started_at_utc),
            ("last_occurrence_at_utc", self.last_occurrence_at_utc),
            ("expires_at_utc", self.expires_at_utc),
            ("created_at_utc", self.created_at_utc),
            ("updated_at_utc", self.updated_at_utc),
        ):
            validate_warning_utc_datetime(value, field_name=field_name)
        if self.resolved_at_utc is not None:
            validate_warning_utc_datetime(self.resolved_at_utc, field_name="resolved_at_utc")
        if self.created_at_utc > self.cycle_started_at_utc:
            raise ValueError("created_at_utc cannot be after cycle_started_at_utc.")
        if self.cycle_started_at_utc > self.last_occurrence_at_utc:
            raise ValueError("cycle_started_at_utc cannot be after last_occurrence_at_utc.")
        if self.last_occurrence_at_utc >= self.expires_at_utc:
            raise ValueError("expires_at_utc must be after last_occurrence_at_utc.")
        if self.status is ResonanceWarningStatus.ACTIVE:
            if self.resolved_at_utc is not None:
                raise ValueError("ACTIVE warning state cannot have resolved_at_utc.")
            if self.updated_at_utc != self.last_occurrence_at_utc:
                raise ValueError("ACTIVE warning state must use last_occurrence_at_utc as updated_at_utc.")
        else:
            if self.resolved_at_utc is None:
                raise ValueError("RESOLVED warning state requires resolved_at_utc.")
            if self.resolved_at_utc < self.last_occurrence_at_utc:
                raise ValueError("resolved_at_utc cannot precede last_occurrence_at_utc.")
            if self.resolved_at_utc >= self.expires_at_utc:
                raise ValueError("resolved_at_utc must precede expires_at_utc.")
            if self.resolved_at_utc != self.updated_at_utc:
                raise ValueError("RESOLVED warning state must use resolved_at_utc as updated_at_utc.")


@dataclass(frozen=True, slots=True)
class ResonanceWarningEvent:
    """One append-only, content-free warning state transition."""

    event_id: str
    guild_id: str
    user_id: str
    warning_kind: ResonanceWarningKind
    operation: ResonanceWarningOperation
    source: ResonanceWarningEventSource
    previous_status: ResonanceWarningStatus | None
    new_status: ResonanceWarningStatus
    previous_occurrence_count: int | None
    new_occurrence_count: int
    revision: int
    occurred_at_utc: datetime
    created_at_utc: datetime

    def __post_init__(self) -> None:
        validate_warning_event_id(self.event_id)
        validate_discord_decimal_id(self.guild_id, field_name="guild_id")
        validate_discord_decimal_id(self.user_id, field_name="user_id")
        validate_warning_source(self.warning_kind, self.source)
        if not isinstance(self.operation, ResonanceWarningOperation):
            raise TypeError("operation must be a ResonanceWarningOperation.")
        if self.previous_status is not None and not isinstance(
            self.previous_status, ResonanceWarningStatus
        ):
            raise TypeError("previous_status must be a ResonanceWarningStatus or None.")
        if not isinstance(self.new_status, ResonanceWarningStatus):
            raise TypeError("new_status must be a ResonanceWarningStatus.")
        if self.previous_occurrence_count is not None and (
            type(self.previous_occurrence_count) is not int
            or self.previous_occurrence_count < 1
        ):
            raise ValueError("previous_occurrence_count must be a positive integer or None.")
        if type(self.new_occurrence_count) is not int or self.new_occurrence_count < 1:
            raise ValueError("new_occurrence_count must be a positive integer.")
        if type(self.revision) is not int or self.revision < 1:
            raise ValueError("revision must be a positive integer.")
        validate_warning_utc_datetime(self.occurred_at_utc, field_name="occurred_at_utc")
        validate_warning_utc_datetime(self.created_at_utc, field_name="created_at_utc")
        if self.created_at_utc != self.occurred_at_utc:
            raise ValueError("created_at_utc must equal occurred_at_utc.")
        if self.operation is ResonanceWarningOperation.ISSUED:
            if (
                self.previous_status is not None
                or self.previous_occurrence_count is not None
                or self.new_status is not ResonanceWarningStatus.ACTIVE
                or self.new_occurrence_count != 1
                or self.revision != 1
            ):
                raise ValueError("ISSUED warning events must create revision 1 ACTIVE state.")
        elif self.operation is ResonanceWarningOperation.REPEATED:
            if (
                self.previous_status is not ResonanceWarningStatus.ACTIVE
                or self.new_status is not ResonanceWarningStatus.ACTIVE
                or self.previous_occurrence_count is None
                or self.new_occurrence_count != self.previous_occurrence_count + 1
                or self.revision < 2
            ):
                raise ValueError("REPEATED warning events must increment an ACTIVE state.")
        elif self.operation is ResonanceWarningOperation.RESOLVED:
            if (
                self.previous_status is not ResonanceWarningStatus.ACTIVE
                or self.new_status is not ResonanceWarningStatus.RESOLVED
                or self.previous_occurrence_count is None
                or self.new_occurrence_count != self.previous_occurrence_count
                or self.revision < 2
            ):
                raise ValueError("RESOLVED warning events must preserve an ACTIVE count.")
        elif (
            self.previous_status not in {
                ResonanceWarningStatus.ACTIVE,
                ResonanceWarningStatus.RESOLVED,
            }
            or self.new_status is not ResonanceWarningStatus.ACTIVE
            or self.previous_occurrence_count is None
            or self.new_occurrence_count != 1
            or self.revision < 2
        ):
            raise ValueError("REISSUED warning events must start a new ACTIVE cycle.")


@dataclass(frozen=True, slots=True)
class ResonanceWarningTransitionResult:
    """A validated outcome that never carries message content or free-form metadata."""

    status: ResonanceWarningTransitionStatus
    state: ResonanceWarningState | None
    event: ResonanceWarningEvent | None

    def __post_init__(self) -> None:
        if not isinstance(self.status, ResonanceWarningTransitionStatus):
            raise TypeError("status must be a ResonanceWarningTransitionStatus.")
        if self.state is not None and not isinstance(self.state, ResonanceWarningState):
            raise TypeError("state must be a ResonanceWarningState or None.")
        if self.event is not None and not isinstance(self.event, ResonanceWarningEvent):
            raise TypeError("event must be a ResonanceWarningEvent or None.")
        transition_operations = {
            ResonanceWarningTransitionStatus.ISSUED: ResonanceWarningOperation.ISSUED,
            ResonanceWarningTransitionStatus.REPEATED: ResonanceWarningOperation.REPEATED,
            ResonanceWarningTransitionStatus.RESOLVED: ResonanceWarningOperation.RESOLVED,
            ResonanceWarningTransitionStatus.REISSUED: ResonanceWarningOperation.REISSUED,
        }
        expected_operation = transition_operations.get(self.status)
        if expected_operation is not None:
            if self.state is None or self.event is None:
                raise ValueError("Transition results require a state and audit event.")
            if (
                self.event.operation is not expected_operation
                or self.state.revision != self.event.revision
                or self.state.guild_id != self.event.guild_id
                or self.state.user_id != self.event.user_id
                or self.state.warning_kind is not self.event.warning_kind
                or self.state.status is not self.event.new_status
                or self.state.occurrence_count != self.event.new_occurrence_count
                or self.state.updated_at_utc != self.event.occurred_at_utc
            ):
                raise ValueError("Transition result state and event must describe one revision.")
            if expected_operation in {
                ResonanceWarningOperation.ISSUED,
                ResonanceWarningOperation.REPEATED,
                ResonanceWarningOperation.REISSUED,
            } and self.state.last_occurrence_at_utc != self.event.occurred_at_utc:
                raise ValueError("Occurrence transition state must record the event occurrence time.")
            if expected_operation in {
                ResonanceWarningOperation.ISSUED,
                ResonanceWarningOperation.REISSUED,
            } and self.state.cycle_started_at_utc != self.event.occurred_at_utc:
                raise ValueError("New warning cycles must start at the event occurrence time.")
            if (
                expected_operation is ResonanceWarningOperation.RESOLVED
                and self.state.resolved_at_utc != self.event.occurred_at_utc
            ):
                raise ValueError("Resolved transition state must record the event occurrence time.")
        elif self.status is ResonanceWarningTransitionStatus.ALREADY_PROCESSED:
            if (self.state is None) != (self.event is None):
                raise ValueError("ALREADY_PROCESSED must contain both a state and event, or neither.")
            if self.state is not None and self.event is not None:
                if (
                    self.state.guild_id != self.event.guild_id
                    or self.state.user_id != self.event.user_id
                    or self.state.warning_kind is not self.event.warning_kind
                    or self.state.revision < self.event.revision
                    or self.state.updated_at_utc < self.event.occurred_at_utc
                ):
                    raise ValueError("Replay result state and event are inconsistent.")
                if self.state.revision == self.event.revision and (
                    self.state.status is not self.event.new_status
                    or self.state.occurrence_count != self.event.new_occurrence_count
                    or self.state.updated_at_utc != self.event.occurred_at_utc
                ):
                    raise ValueError("Replay state must match its most recent warning event.")
        elif self.status is ResonanceWarningTransitionStatus.NO_ACTIVE_WARNING:
            if self.state is not None or self.event is not None:
                raise ValueError("NO_ACTIVE_WARNING must not contain state or event data.")
        elif self.state is not None or self.event is not None:
            raise ValueError("Non-processing warning results must not contain state or event.")
