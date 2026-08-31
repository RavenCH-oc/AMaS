"""Thread-safe state and write interlock for automatic resonance mutation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import threading

from services.persona.resonance_freeze_models import (
    ResonanceFreezeState,
    ResonanceFreezeTransitionResult,
    ResonanceFreezeTransitionStatus,
)
from services.persona.resonance_freeze_repository import ResonanceFreezeStateRepository


class ResonanceFreezeServiceError(RuntimeError):
    """Raised when the global automatic-mutation control cannot be safely used."""


class ResonanceFreezeTemporalConflictError(ResonanceFreezeServiceError):
    """Raised when a state transition would move persisted state time backwards."""


def _validate_transition_inputs(actor_user_id: str, changed_at_utc: datetime) -> None:
    if not isinstance(actor_user_id, str) or not actor_user_id.isdecimal() or int(actor_user_id) <= 0:
        raise ValueError("Resonance freeze actor must be a canonical Discord ID.")
    if (
        changed_at_utc.tzinfo is None
        or changed_at_utc.utcoffset() is None
        or changed_at_utc.utcoffset().total_seconds() != 0
    ):
        raise ValueError("Resonance freeze transition time must be UTC.")


class ResonanceFreezeService:
    """Own the persisted freeze snapshot and the automatic-write critical section."""

    def __init__(self, repository: ResonanceFreezeStateRepository) -> None:
        self._repository = repository
        self._lock = threading.RLock()
        try:
            self._state = repository.load()
        except Exception as error:
            raise ResonanceFreezeServiceError(
                "Resonance freeze state could not be loaded."
            ) from error

    def get_state(self) -> ResonanceFreezeState:
        with self._lock:
            return self._state

    def is_frozen(self) -> bool:
        with self._lock:
            return self._state.resonance_frozen

    @contextmanager
    def automatic_mutation_scope(self) -> Iterator[bool]:
        """Serialize one automatic policy write against a successful freeze transition.

        A transition waits for an already-entered scope.  Therefore once ``freeze``
        returns successfully, every later policy write enters this lock, observes the
        frozen snapshot, and cannot commit a profile or event mutation.
        """
        with self._lock:
            yield self._state.resonance_frozen

    def freeze(
        self, *, actor_user_id: str, changed_at_utc: datetime
    ) -> ResonanceFreezeTransitionResult:
        return self._transition(True, actor_user_id, changed_at_utc)

    def unfreeze(
        self, *, actor_user_id: str, changed_at_utc: datetime
    ) -> ResonanceFreezeTransitionResult:
        return self._transition(False, actor_user_id, changed_at_utc)

    def _transition(
        self,
        resonance_frozen: bool,
        actor_user_id: str,
        changed_at_utc: datetime,
    ) -> ResonanceFreezeTransitionResult:
        _validate_transition_inputs(actor_user_id, changed_at_utc)
        changed_at_utc = changed_at_utc.astimezone(timezone.utc)
        with self._lock:
            current = self._state
            if current.changed_at_utc is not None and changed_at_utc < current.changed_at_utc:
                raise ResonanceFreezeTemporalConflictError(
                    "Resonance freeze transition time cannot move backwards."
                )
            if current.resonance_frozen == resonance_frozen:
                status = (
                    ResonanceFreezeTransitionStatus.ALREADY_FROZEN
                    if resonance_frozen
                    else ResonanceFreezeTransitionStatus.ALREADY_UNFROZEN
                )
                return ResonanceFreezeTransitionResult(status, current)
            next_state = ResonanceFreezeState(
                resonance_frozen=resonance_frozen,
                revision=current.revision + 1,
                changed_at_utc=changed_at_utc,
                changed_by_user_id=actor_user_id,
            )
            try:
                self._repository.save(next_state)
            except Exception as error:
                raise ResonanceFreezeServiceError(
                    "Resonance freeze state transition failed."
                ) from error
            self._state = next_state
            return ResonanceFreezeTransitionResult(
                ResonanceFreezeTransitionStatus.FROZEN
                if resonance_frozen
                else ResonanceFreezeTransitionStatus.UNFROZEN,
                next_state,
            )
