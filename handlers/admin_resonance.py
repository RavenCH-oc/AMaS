"""Discord-free adapter for Creator-only resonance administration commands."""

from __future__ import annotations

from services.persona.resonance_admin_service import (
    ResonanceAdminHistory,
    ResonanceAdminInspection,
    ResonanceAdminMutation,
    ResonanceAdminService,
)
from services.persona.resonance_models import ResonanceAdminReasonCode


class AdminResonanceHandler:
    """Expose only content-free Creator-admin resonance service operations."""

    def __init__(self, service: ResonanceAdminService) -> None:
        self._service = service

    def is_configured_creator(self, actor_user_id: str) -> bool:
        """Allow the Discord guard to reject non-Creators before service access."""
        return self._service.is_configured_creator(actor_user_id)

    async def show(
        self,
        *,
        actor_user_id: str,
        guild_id: str | None,
        target_user_id: str,
        target_is_bot: bool,
    ) -> ResonanceAdminInspection:
        return self._service.inspect_target(
            actor_user_id=actor_user_id,
            guild_id=guild_id,
            target_user_id=target_user_id,
            target_is_bot=target_is_bot,
        )

    async def set(
        self,
        *,
        actor_user_id: str,
        guild_id: str | None,
        target_user_id: str,
        target_is_bot: bool,
        new_value: int,
        expected_revision: int,
        reason_code: ResonanceAdminReasonCode | str,
    ) -> ResonanceAdminMutation:
        return self._service.set_target_resonance(
            actor_user_id=actor_user_id,
            guild_id=guild_id,
            target_user_id=target_user_id,
            target_is_bot=target_is_bot,
            new_value=new_value,
            expected_revision=expected_revision,
            reason_code=reason_code,
        )

    async def history(
        self,
        *,
        actor_user_id: str,
        guild_id: str | None,
        target_user_id: str,
        target_is_bot: bool,
        limit: int,
    ) -> ResonanceAdminHistory:
        return self._service.list_target_events(
            actor_user_id=actor_user_id,
            guild_id=guild_id,
            target_user_id=target_user_id,
            target_is_bot=target_is_bot,
            limit=limit,
        )
