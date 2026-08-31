"""Discord-free Creator-only adapter for global resonance automatic-write freeze."""

from __future__ import annotations

from datetime import datetime, timezone

from services.persona.resonance_freeze_service import ResonanceFreezeService


class ResonanceFreezeAdminAuthorizationError(PermissionError):
    """Raised when the configured Creator did not issue the freeze command."""


class AdminResonanceFreezeHandler:
    def __init__(self, service: ResonanceFreezeService, *, creator_user_id: int | None) -> None:
        if not isinstance(service, ResonanceFreezeService):
            raise TypeError("A resonance freeze service is required.")
        self._service = service
        self._creator_user_id = creator_user_id

    def is_configured_creator(self, actor_user_id: str) -> bool:
        return self._creator_user_id is not None and actor_user_id == str(self._creator_user_id)

    def _require_creator(self, actor_user_id: str) -> None:
        if not self.is_configured_creator(actor_user_id):
            raise ResonanceFreezeAdminAuthorizationError(
                "Only the configured Creator may use resonance freeze controls."
            )

    def freeze(self, actor_user_id: str):
        self._require_creator(actor_user_id)
        return self._service.freeze(
            actor_user_id=actor_user_id, changed_at_utc=datetime.now(timezone.utc)
        )

    def unfreeze(self, actor_user_id: str):
        self._require_creator(actor_user_id)
        return self._service.unfreeze(
            actor_user_id=actor_user_id, changed_at_utc=datetime.now(timezone.utc)
        )

    def status(self, actor_user_id: str):
        self._require_creator(actor_user_id)
        return self._service.get_state()
