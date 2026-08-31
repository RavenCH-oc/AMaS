"""Persistence protocol and safe errors for the resonance freeze control."""

from __future__ import annotations

from typing import Protocol

from services.persona.resonance_freeze_models import ResonanceFreezeState


class ResonanceFreezeRepositoryError(RuntimeError):
    """Raised when persisted resonance freeze state cannot be safely used."""


class ResonanceFreezeStateRepository(Protocol):
    def load(self) -> ResonanceFreezeState:
        ...

    def save(self, state: ResonanceFreezeState) -> None:
        ...
