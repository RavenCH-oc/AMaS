"""Validated value objects for the global automatic-resonance freeze."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
import re


_DISCORD_ID = re.compile(r"^[1-9][0-9]*$")


def _validate_timestamp(value: datetime | None, *, required: bool) -> None:
    if value is None:
        if required:
            raise ValueError("Resonance freeze changed_at_utc is required.")
        return
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Resonance freeze changed_at_utc must be timezone-aware.")
    if value.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError("Resonance freeze changed_at_utc must be UTC.")


def _validate_actor(value: str | None, *, required: bool) -> None:
    if value is None:
        if required:
            raise ValueError("Resonance freeze changed_by_user_id is required.")
        return
    if not isinstance(value, str) or _DISCORD_ID.fullmatch(value) is None:
        raise ValueError("Resonance freeze changed_by_user_id must be a canonical Discord ID.")


@dataclass(frozen=True, slots=True)
class ResonanceFreezeState:
    """One persisted process-global automatic-mutation control snapshot."""

    resonance_frozen: bool
    revision: int
    changed_at_utc: datetime | None
    changed_by_user_id: str | None

    def __post_init__(self) -> None:
        if type(self.resonance_frozen) is not bool:
            raise TypeError("Resonance freeze flag must be a boolean.")
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError("Resonance freeze revision must be a non-negative integer.")
        if self.revision == 0:
            if (
                self.resonance_frozen
                or self.changed_at_utc is not None
                or self.changed_by_user_id is not None
            ):
                raise ValueError("Initial resonance freeze state must be unfrozen and unassigned.")
            return
        _validate_timestamp(self.changed_at_utc, required=True)
        _validate_actor(self.changed_by_user_id, required=True)


class ResonanceFreezeTransitionStatus(StrEnum):
    FROZEN = "FROZEN"
    UNFROZEN = "UNFROZEN"
    ALREADY_FROZEN = "ALREADY_FROZEN"
    ALREADY_UNFROZEN = "ALREADY_UNFROZEN"


@dataclass(frozen=True, slots=True)
class ResonanceFreezeTransitionResult:
    status: ResonanceFreezeTransitionStatus
    state: ResonanceFreezeState

    def __post_init__(self) -> None:
        if not isinstance(self.status, ResonanceFreezeTransitionStatus):
            raise TypeError("Resonance freeze transition status is invalid.")
        if not isinstance(self.state, ResonanceFreezeState):
            raise TypeError("Resonance freeze transition state is invalid.")
        if self.state.revision < 1:
            raise ValueError("A resonance freeze transition requires a persisted state.")
        if self.state.changed_at_utc is None or self.state.changed_by_user_id is None:
            raise ValueError("A resonance freeze transition requires transition metadata.")
        if self.status in {
            ResonanceFreezeTransitionStatus.FROZEN,
            ResonanceFreezeTransitionStatus.ALREADY_FROZEN,
        } and not self.state.resonance_frozen:
            raise ValueError("Frozen transition results require frozen state.")
        if self.status in {
            ResonanceFreezeTransitionStatus.UNFROZEN,
            ResonanceFreezeTransitionStatus.ALREADY_UNFROZEN,
        } and self.state.resonance_frozen:
            raise ValueError("Unfrozen transition results require unfrozen state.")
