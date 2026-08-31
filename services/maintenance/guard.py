"""Fail-closed request guard for active maintenance mode."""

from __future__ import annotations

from services.maintenance.service import MaintenanceModeService


class MaintenanceModeActiveError(RuntimeError):
    """Raised before any AI work when maintenance mode is active."""


class MaintenanceModeRequiredError(RuntimeError):
    """Raised when an administrative operation requires active maintenance."""


class MaintenanceRequestGuard:
    def __init__(self, service: MaintenanceModeService, public_message: str) -> None:
        if service is None or not callable(getattr(service, "is_active", None)):
            raise TypeError("A maintenance service is required for administrative updates.")
        self._service = service
        self._public_message = public_message

    @property
    def public_message(self) -> str:
        return self._public_message

    def check_available(self) -> None:
        if self._service.is_active():
            raise MaintenanceModeActiveError()

    def require_active(self) -> None:
        if not self._service.is_active():
            raise MaintenanceModeRequiredError()
