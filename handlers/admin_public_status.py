"""Thin admin adapter for safe public-status preview and publishing."""

from __future__ import annotations

from services.public_status.announcement_service import (
    StatusAnnouncementService,
    StatusPublishOutcome,
)


class AdminPublicStatusHandler:
    """Keep Discord command callbacks away from private state implementation."""

    def __init__(self, service: StatusAnnouncementService) -> None:
        self._service = service

    async def preview(self) -> str:
        return await self._service.preview()

    async def publish(
        self, *, guild_id: int, channel_id: int, channel: object
    ) -> StatusPublishOutcome:
        return await self._service.publish(
            guild_id=guild_id,
            channel_id=channel_id,
            channel=channel,
        )
