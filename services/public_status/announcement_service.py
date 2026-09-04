"""Safe create-or-edit orchestration for one public status announcement."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

import discord

from .announcement_state import (
    FileStatusAnnouncementStateRepository,
    StatusAnnouncementState,
    StatusAnnouncementStateRepositoryError,
)
from .projection import PublicStatusProjectionService
from .renderer import PublicStatusRenderer


class StatusPublishOutcome(StrEnum):
    CREATED = "CREATED"
    UPDATED = "UPDATED"
    REPLACED = "REPLACED"
    CROSS_SCOPE = "CROSS_SCOPE"
    FAILED = "FAILED"


class StatusAnnouncementService:
    """Publish one rendered snapshot without exposing private message identity."""

    def __init__(
        self,
        projection_service: PublicStatusProjectionService,
        renderer: PublicStatusRenderer,
        repository: FileStatusAnnouncementStateRepository,
        *,
        bot_user_id: int,
    ) -> None:
        if type(bot_user_id) is not int or bot_user_id <= 0:
            raise ValueError("bot_user_id must be a positive Discord snowflake.")
        self._projection_service = projection_service
        self._renderer = renderer
        self._repository = repository
        self._bot_user_id = bot_user_id

    async def preview(self) -> str:
        return self._renderer.render(await self._projection_service.project())

    async def publish(
        self, *, guild_id: int, channel_id: int, channel: object
    ) -> StatusPublishOutcome:
        """Create, edit, or safely fail without returning any private IDs."""
        if (
            type(guild_id) is not int
            or guild_id <= 0
            or type(channel_id) is not int
            or channel_id <= 0
        ):
            return StatusPublishOutcome.FAILED
        rendered = await self.preview()
        try:
            stored = self._repository.load()
        except StatusAnnouncementStateRepositoryError:
            return StatusPublishOutcome.FAILED
        if stored is None:
            return await self._create(
                guild_id=guild_id,
                channel_id=channel_id,
                channel=channel,
                content=rendered,
                revision=1,
                replacement=False,
            )
        if stored.guild_id != guild_id or stored.channel_id != channel_id:
            return StatusPublishOutcome.CROSS_SCOPE

        fetch_message = getattr(channel, "fetch_message", None)
        if not callable(fetch_message):
            return StatusPublishOutcome.FAILED
        try:
            message = await fetch_message(stored.message_id)
        except discord.NotFound:
            return await self._create(
                guild_id=guild_id,
                channel_id=channel_id,
                channel=channel,
                content=rendered,
                revision=stored.revision + 1,
                replacement=True,
            )
        except (discord.Forbidden, discord.HTTPException):
            return StatusPublishOutcome.FAILED
        except Exception:
            return StatusPublishOutcome.FAILED

        if not self._is_editable_by_this_bot(message):
            return StatusPublishOutcome.FAILED
        try:
            await message.edit(content=rendered)
        except (discord.Forbidden, discord.HTTPException):
            return StatusPublishOutcome.FAILED
        except Exception:
            return StatusPublishOutcome.FAILED
        return self._save_after_success(
            guild_id=guild_id,
            channel_id=channel_id,
            message_id=stored.message_id,
            revision=stored.revision + 1,
            outcome=StatusPublishOutcome.UPDATED,
        )

    async def _create(
        self,
        *,
        guild_id: int,
        channel_id: int,
        channel: object,
        content: str,
        revision: int,
        replacement: bool,
    ) -> StatusPublishOutcome:
        send = getattr(channel, "send", None)
        if not callable(send):
            return StatusPublishOutcome.FAILED
        try:
            message = await send(content)
        except (discord.Forbidden, discord.HTTPException):
            return StatusPublishOutcome.FAILED
        except Exception:
            return StatusPublishOutcome.FAILED
        message_id = getattr(message, "id", None)
        if type(message_id) is not int or message_id <= 0:
            return StatusPublishOutcome.FAILED
        return self._save_after_success(
            guild_id=guild_id,
            channel_id=channel_id,
            message_id=message_id,
            revision=revision,
            outcome=(
                StatusPublishOutcome.REPLACED
                if replacement else StatusPublishOutcome.CREATED
            ),
        )

    def _save_after_success(
        self,
        *,
        guild_id: int,
        channel_id: int,
        message_id: int,
        revision: int,
        outcome: StatusPublishOutcome,
    ) -> StatusPublishOutcome:
        try:
            self._repository.save(
                StatusAnnouncementState(
                    guild_id=guild_id,
                    channel_id=channel_id,
                    message_id=message_id,
                    revision=revision,
                    last_successful_update_at=datetime.now(UTC),
                )
            )
        except (StatusAnnouncementStateRepositoryError, ValueError):
            return StatusPublishOutcome.FAILED
        return outcome

    def _is_editable_by_this_bot(self, message: object) -> bool:
        author = getattr(message, "author", None)
        if getattr(author, "id", None) != self._bot_user_id:
            return False
        if getattr(message, "editable", True) is False:
            return False
        return callable(getattr(message, "edit", None))
