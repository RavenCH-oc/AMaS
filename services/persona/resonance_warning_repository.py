"""Narrow persistence boundary for content-free trusted warning state."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from services.persona.resonance_warning_models import (
    ResonanceWarningEvent,
    ResonanceWarningKind,
    ResonanceWarningState,
    ResonanceWarningTransitionResult,
    TrustedWarningOccurrence,
    TrustedWarningResolution,
)


@runtime_checkable
class ResonanceWarningRepository(Protocol):
    """Only the warning-state operations safe for long-lived composition."""

    def get_warning_state(
        self,
        *,
        guild_id: str,
        user_id: str,
        warning_kind: ResonanceWarningKind,
    ) -> ResonanceWarningState | None:
        """Return the current warning state without mutating it."""

    def record_occurrence(
        self,
        *,
        occurrence: TrustedWarningOccurrence,
        active_window_seconds: int,
    ) -> ResonanceWarningTransitionResult:
        """Atomically record one trusted occurrence or its replay."""

    def resolve_warning(
        self,
        *,
        resolution: TrustedWarningResolution,
    ) -> ResonanceWarningTransitionResult:
        """Atomically record one trusted resolution or its replay."""

    def list_warning_events(
        self,
        *,
        guild_id: str,
        user_id: str,
        warning_kind: ResonanceWarningKind,
        limit: int,
    ) -> tuple[ResonanceWarningEvent, ...]:
        """Return bounded, scope-specific warning audit history."""

    def close(self) -> None:
        """Close the shared local persistence resource idempotently."""
