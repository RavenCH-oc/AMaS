"""Owner-only maintenance mode Discord adapter."""

from __future__ import annotations

from datetime import datetime, timezone

from services.maintenance.models import MaintenanceTransitionStatus
from services.maintenance.service import MaintenanceModeService
from services.updater.maintenance_interlock import UpdateMaintenanceInterlock


class MaintenanceAdminAuthorizationError(PermissionError):
    """Raised when a maintenance command is not issued by the configured Creator."""


class AdminMaintenanceHandler:
    def __init__(
        self,
        service: MaintenanceModeService,
        *,
        creator_user_id: int | None,
        update_interlock: UpdateMaintenanceInterlock,
    ) -> None:
        if not isinstance(update_interlock, UpdateMaintenanceInterlock):
            raise TypeError("An update maintenance interlock is required.")
        self._service = service
        self._creator_user_id = creator_user_id
        self._update_interlock = update_interlock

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
        raise RuntimeError(
            "Use disable_maintenance() so the updater interlock is held atomically."
        )

    async def disable_maintenance(self, actor_user_id: str):
        """Async maintenance-off route with an atomic updater interlock."""
        self._require_creator(actor_user_id)
        changed_at_utc = datetime.now(timezone.utc)
        return await self._update_interlock.disable_maintenance(
            service=self._service,
            actor_user_id=actor_user_id,
            changed_at_utc=changed_at_utc,
        )

    def status(self, actor_user_id: str):
        self._require_creator(actor_user_id)
        return self._service.get_state()

    @staticmethod
    def status_label(active: bool) -> str:
        return "ON" if active else "OFF"
