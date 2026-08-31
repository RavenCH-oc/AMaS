"""Validated value objects for the process-global chat runtime mode."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
import re


_DISCORD_ID = re.compile(r"^[1-9][0-9]*$")


class ChatRuntimeMode(StrEnum):
    """The only operator-selected modes for ordinary text chat."""

    ASSISTANT = "ASSISTANT"
    CHARACTER = "CHARACTER"


class ChatRuntimeModeDegradedReason(StrEnum):
    """Safe reasons why the persisted request is not the active route."""

    CHARACTER_PROVIDER_UNAVAILABLE = "CHARACTER_PROVIDER_UNAVAILABLE"
    PERSISTED_STATE_INVALID = "PERSISTED_STATE_INVALID"


def _validate_timestamp(value: datetime | None, *, required: bool) -> None:
    if value is None:
        if required:
            raise ValueError("Chat runtime mode changed_at_utc is required.")
        return
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Chat runtime mode changed_at_utc must be timezone-aware.")
    if value.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError("Chat runtime mode changed_at_utc must be UTC.")


def _validate_actor(value: str | None, *, required: bool) -> None:
    if value is None:
        if required:
            raise ValueError("Chat runtime mode changed_by_user_id is required.")
        return
    if not isinstance(value, str) or _DISCORD_ID.fullmatch(value) is None:
        raise ValueError("Chat runtime mode changed_by_user_id must be a canonical Discord ID.")


@dataclass(frozen=True, slots=True)
class ChatRuntimeModeState:
    """One persisted, process-global operational-mode snapshot."""

    mode: ChatRuntimeMode
    revision: int
    changed_at_utc: datetime | None
    changed_by_user_id: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.mode, ChatRuntimeMode):
            raise TypeError("Chat runtime mode is invalid.")
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError("Chat runtime mode revision must be a non-negative integer.")
        if self.revision == 0:
            if (
                self.mode is not ChatRuntimeMode.ASSISTANT
                or self.changed_at_utc is not None
                or self.changed_by_user_id is not None
            ):
                raise ValueError(
                    "Initial chat runtime mode must be ASSISTANT and unassigned."
                )
            return
        _validate_timestamp(self.changed_at_utc, required=True)
        _validate_actor(self.changed_by_user_id, required=True)


@dataclass(frozen=True, slots=True)
class ChatRuntimeModeResolution:
    """Safe requested-versus-effective routing view for operators and chat."""

    state: ChatRuntimeModeState | None
    requested_mode: ChatRuntimeMode | None
    effective_mode: ChatRuntimeMode
    character_provider_available: bool
    persisted_state_healthy: bool
    degraded_reason: ChatRuntimeModeDegradedReason | None

    def __post_init__(self) -> None:
        if self.state is not None and not isinstance(self.state, ChatRuntimeModeState):
            raise TypeError("Chat runtime mode resolution state is invalid.")
        if self.requested_mode is not None and not isinstance(
            self.requested_mode, ChatRuntimeMode
        ):
            raise TypeError("Chat runtime requested mode is invalid.")
        if not isinstance(self.effective_mode, ChatRuntimeMode):
            raise TypeError("Chat runtime effective mode is invalid.")
        if type(self.character_provider_available) is not bool:
            raise TypeError("Character provider availability must be a boolean.")
        if type(self.persisted_state_healthy) is not bool:
            raise TypeError("Persisted-state health must be a boolean.")
        if self.degraded_reason is not None and not isinstance(
            self.degraded_reason, ChatRuntimeModeDegradedReason
        ):
            raise TypeError("Chat runtime degraded reason is invalid.")
        if self.persisted_state_healthy:
            if self.state is None or self.requested_mode is not self.state.mode:
                raise ValueError("Healthy chat runtime mode must expose its persisted state.")
        elif self.state is not None or self.requested_mode is not None:
            raise ValueError("Unhealthy persisted mode must not claim a requested state.")
        if self.degraded_reason is None and self.effective_mode is not self.requested_mode:
            raise ValueError("A differing effective mode requires a degraded reason.")


@dataclass(frozen=True, slots=True)
class ChatRuntimeModeTransitionResult:
    """Result of one idempotent administrative global-mode transition."""

    state: ChatRuntimeModeState
    changed: bool

    def __post_init__(self) -> None:
        if not isinstance(self.state, ChatRuntimeModeState):
            raise TypeError("Chat runtime transition state is invalid.")
        if type(self.changed) is not bool:
            raise TypeError("Chat runtime transition changed flag must be a boolean.")
