"""Repository protocol and safe persistence errors for maintenance state."""

from __future__ import annotations

from typing import Protocol

from services.maintenance.models import MaintenanceState


class MaintenanceRepositoryError(RuntimeError):
    """Raised when maintenance state cannot be safely read or persisted."""


class MaintenanceStateRepository(Protocol):
    def load(self) -> MaintenanceState:
        ...

    def save(self, state: MaintenanceState) -> None:
        ...
