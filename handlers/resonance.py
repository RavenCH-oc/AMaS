"""Discord-free adapter for public, self-scoped resonance inspection."""

from __future__ import annotations

from services.persona.resonance_public_service import (
    ResonancePublicInspection,
    ResonancePublicService,
)


class PublicResonanceHandler:
    """Expose only the read-only public self-query operation."""

    def __init__(self, service: ResonancePublicService) -> None:
        self._service = service

    async def show_self(
        self,
        *,
        guild_id: str | None,
        user_id: str,
        user_is_bot: bool,
    ) -> ResonancePublicInspection:
        return self._service.inspect_self(
            guild_id=guild_id,
            user_id=user_id,
            user_is_bot=user_is_bot,
        )
