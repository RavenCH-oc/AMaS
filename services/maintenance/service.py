"""Thread-safe maintenance state transitions."""

from __future__ import annotations

from datetime import datetime, timezone
import threading

from services.maintenance.models import (
    MaintenanceState,
    MaintenanceTransitionResult,
    MaintenanceTransitionStatus,
)
from services.maintenance.repository import MaintenanceStateRepository


class MaintenanceServiceError(RuntimeError):
    """Raised when a maintenance transition cannot be persisted."""


class MaintenanceTemporalConflictError(MaintenanceServiceError):
    """Raised when a transition would move persisted state time backwards."""


def _validate_transition_inputs(actor_user_id: str, changed_at_utc: datetime) -> None:
    if not isinstance(actor_user_id, str) or not actor_user_id.isdecimal() or int(actor_user_id) <= 0:
        raise ValueError("Maintenance actor must be a canonical Discord ID.")
    if (
        changed_at_utc.tzinfo is None
        or changed_at_utc.utcoffset() is None
        or changed_at_utc.utcoffset().total_seconds() != 0
    ):
        raise ValueError("Maintenance transition time must be UTC.")


class MaintenanceModeService:
    def __init__(self, repository: MaintenanceStateRepository) -> None:
        self._repository = repository
        self._lock = threading.RLock()
        try:
            self._state = repository.load()
        except Exception as error:
            raise MaintenanceServiceError("Maintenance state could not be loaded.") from error

    def get_state(self) -> MaintenanceState:
        with self._lock:
            return self._state

    def is_active(self) -> bool:
        with self._lock:
            return self._state.active

    def enable(self, *, actor_user_id: str, changed_at_utc: datetime) -> MaintenanceTransitionResult:
        return self._transition(True, actor_user_id, changed_at_utc)

    def disable(self, *, actor_user_id: str, changed_at_utc: datetime) -> MaintenanceTransitionResult:
        return self._transition(False, actor_user_id, changed_at_utc)

    def _transition(self, active: bool, actor_user_id: str, changed_at_utc: datetime) -> MaintenanceTransitionResult:
        _validate_transition_inputs(actor_user_id, changed_at_utc)
        changed_at_utc = changed_at_utc.astimezone(timezone.utc)
        with self._lock:
            current = self._state
            if (
                current.changed_at_utc is not None
                and changed_at_utc < current.changed_at_utc
            ):
                raise MaintenanceTemporalConflictError(
                    "Maintenance transition time cannot move backwards."
                )
            if current.active == active:
                status = (
                    MaintenanceTransitionStatus.ALREADY_ENABLED
                    if active else MaintenanceTransitionStatus.ALREADY_DISABLED
                )
                return MaintenanceTransitionResult(status, current)
            next_state = MaintenanceState(
                active=active,
                revision=current.revision + 1,
                changed_at_utc=changed_at_utc,
                changed_by_user_id=actor_user_id,
            )
            try:
                self._repository.save(next_state)
            except Exception as error:
                raise MaintenanceServiceError("Maintenance state transition failed.") from error
            self._state = next_state
            return MaintenanceTransitionResult(
                MaintenanceTransitionStatus.ENABLED if active else MaintenanceTransitionStatus.DISABLED,
                next_state,
            )
