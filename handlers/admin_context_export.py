"""Discord-boundary orchestration for read-only retained-context exports."""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone

import discord

from handlers.admin_context import AdminContextHandler
from services.context_export import (
    MAX_CONTEXT_EXPORT_BYTES,
    ContextExportService,
    ContextExportSnapshot,
)
from services.context_manager import ConversationKey


@dataclass(frozen=True, slots=True)
class ContextExportOperationError(RuntimeError):
    """A key-bound export failure whose representation cannot expose context."""

    key: ConversationKey = field(repr=False)
    guild_id: int
    channel_id: int
    phase: str
    error_type: str


@dataclass(frozen=True, slots=True)
class ContextExportResult:
    """One in-memory attachment result; content must never be logged or repr'd."""

    key: ConversationKey = field(repr=False)
    guild_id: int
    channel_id: int
    snapshot: ContextExportSnapshot | None = field(repr=False)
    export_bytes: bytes | None = field(repr=False)
    export_byte_count: int | None
    filename: str | None = field(repr=False)

    @property
    def has_context(self) -> bool:
        return self.snapshot is not None

    @property
    def is_oversize(self) -> bool:
        return self.export_byte_count is not None and self.export_bytes is None


class AdminContextExportHandler:
    """Resolve a guarded target once and build a non-persistent TXT attachment."""

    def __init__(
        self,
        admin_context_handler: AdminContextHandler,
        export_service: ContextExportService,
        *,
        utc_now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._admin_context_handler = admin_context_handler
        self._export_service = export_service
        self._utc_now = utc_now

    async def export(
        self, interaction: discord.Interaction, target_channel: discord.TextChannel
    ) -> ContextExportResult:
        """Resolve one canonical key and create one full in-memory read-only export."""
        key, guild_id, channel_id = self._admin_context_handler.resolve_target_key(
            interaction, target_channel
        )
        try:
            snapshot = await self._export_service.snapshot(
                key, guild_id=guild_id, channel_id=channel_id
            )
        except Exception as error:
            raise ContextExportOperationError(
                key=key,
                guild_id=guild_id,
                channel_id=channel_id,
                phase="source_snapshot",
                error_type=type(error).__name__,
            ) from None
        if snapshot is None:
            return ContextExportResult(
                key=key,
                guild_id=guild_id,
                channel_id=channel_id,
                snapshot=None,
                export_bytes=None,
                export_byte_count=None,
                filename=None,
            )

        try:
            payload = self._export_service.render(snapshot)
        except Exception as error:
            raise ContextExportOperationError(
                key=key,
                guild_id=guild_id,
                channel_id=channel_id,
                phase="attachment_render",
                error_type=type(error).__name__,
            ) from None
        if payload.byte_count > MAX_CONTEXT_EXPORT_BYTES:
            return ContextExportResult(
                key=key,
                guild_id=guild_id,
                channel_id=channel_id,
                snapshot=snapshot,
                export_bytes=None,
                export_byte_count=payload.byte_count,
                filename=None,
            )

        timestamp = self._utc_now().astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return ContextExportResult(
            key=key,
            guild_id=guild_id,
            channel_id=channel_id,
            snapshot=snapshot,
            export_bytes=payload.data,
            export_byte_count=payload.byte_count,
            filename=f"amas_context_{guild_id}_{channel_id}_{timestamp}.txt",
        )
