"""Thin admin adapter for safe user-help preview and publishing."""

from __future__ import annotations

from services.user_help.announcement_service import (
    UserHelpAnnouncementService,
    UserHelpPublishOutcome,
)


class AdminUserHelpHandler:
    """Keep Discord callbacks away from user-help announcement state details."""

    def __init__(self, service: UserHelpAnnouncementService) -> None:
        self._service = service

    async def preview(self) -> str:
        return await self._service.preview()

    async def publish(
        self, *, guild_id: int, channel_id: int, channel: object
    ) -> UserHelpPublishOutcome:
        return await self._service.publish(
            guild_id=guild_id,
            channel_id=channel_id,
            channel=channel,
        )
