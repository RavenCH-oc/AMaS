"""Validated immutable maintenance-mode value objects."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
import re


_DISCORD_ID = re.compile(r"^[1-9][0-9]*$")


def _validate_timestamp(value: datetime | None, *, required: bool) -> None:
    if value is None:
        if required:
            raise ValueError("Maintenance changed_at_utc is required.")
        return
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Maintenance changed_at_utc must be timezone-aware.")
    if value.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError("Maintenance changed_at_utc must be UTC.")


def _validate_actor(value: str | None, *, required: bool) -> None:
    if value is None:
        if required:
            raise ValueError("Maintenance changed_by_user_id is required.")
        return
    if not isinstance(value, str) or _DISCORD_ID.fullmatch(value) is None:
        raise ValueError("Maintenance changed_by_user_id must be a canonical Discord ID.")


@dataclass(frozen=True, slots=True)
class MaintenanceState:
    active: bool
    revision: int
    changed_at_utc: datetime | None
    changed_by_user_id: str | None

    def __post_init__(self) -> None:
        if type(self.active) is not bool:
            raise TypeError("Maintenance active must be a boolean.")
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError("Maintenance revision must be a non-negative integer.")
        if self.revision == 0:
            if self.active or self.changed_at_utc is not None or self.changed_by_user_id is not None:
                raise ValueError("Initial maintenance state must be inactive and unassigned.")
            return
        _validate_timestamp(self.changed_at_utc, required=True)
        _validate_actor(self.changed_by_user_id, required=True)


class MaintenanceTransitionStatus(StrEnum):
    ENABLED = "ENABLED"
    DISABLED = "DISABLED"
    ALREADY_ENABLED = "ALREADY_ENABLED"
    ALREADY_DISABLED = "ALREADY_DISABLED"


@dataclass(frozen=True, slots=True)
class MaintenanceTransitionResult:
    status: MaintenanceTransitionStatus
    state: MaintenanceState

    def __post_init__(self) -> None:
        if not isinstance(self.status, MaintenanceTransitionStatus):
            raise TypeError("Maintenance transition status is invalid.")
        if not isinstance(self.state, MaintenanceState):
            raise TypeError("Maintenance transition state is invalid.")
        if self.state.revision < 1:
            raise ValueError("A transition result requires a persisted state.")
        if self.state.changed_at_utc is None or self.state.changed_by_user_id is None:
            raise ValueError("A transition result requires transition metadata.")
        if self.status in {
            MaintenanceTransitionStatus.ENABLED,
            MaintenanceTransitionStatus.ALREADY_ENABLED,
        } and not self.state.active:
            raise ValueError("Enabled transition results require active state.")
        if self.status in {
            MaintenanceTransitionStatus.DISABLED,
            MaintenanceTransitionStatus.ALREADY_DISABLED,
        } and self.state.active:
            raise ValueError("Disabled transition results require inactive state.")
