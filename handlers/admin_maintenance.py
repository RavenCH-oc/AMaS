"""Owner-only maintenance mode Discord adapter."""

from __future__ import annotations

from datetime import datetime, timezone

from services.maintenance.models import MaintenanceTransitionStatus
from services.maintenance.service import MaintenanceModeService


class MaintenanceAdminAuthorizationError(PermissionError):
    """Raised when a maintenance command is not issued by the configured Creator."""


class AdminMaintenanceHandler:
    def __init__(
        self,
        service: MaintenanceModeService,
        *,
        creator_user_id: int | None,
    ) -> None:
        self._service = service
        self._creator_user_id = creator_user_id

    def is_configured_creator(self, actor_user_id: str) -> bool:
        return self._creator_user_id is not None and actor_user_id == str(self._creator_user_id)

    def _require_creator(self, actor_user_id: str) -> None:
        if not self.is_configured_creator(actor_user_id):
            raise MaintenanceAdminAuthorizationError(
                "Only the configured Creator may use maintenance controls."
            )

    def enable(self, actor_user_id: str):
        self._require_creator(actor_user_id)
        return self._service.enable(actor_user_id=actor_user_id, changed_at_utc=datetime.now(timezone.utc))

    def disable(self, actor_user_id: str):
        self._require_creator(actor_user_id)
        return self._service.disable(
            actor_user_id=actor_user_id,
            changed_at_utc=datetime.now(timezone.utc),
        )

    def status(self, actor_user_id: str):
        self._require_creator(actor_user_id)
        return self._service.get_state()

    @staticmethod
    def status_label(active: bool) -> str:
        return "ON" if active else "OFF"
