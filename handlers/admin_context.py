"""Safe administrative operations for inspecting and clearing RAM context."""

from dataclasses import dataclass
from datetime import datetime

import discord

from services.context_key_factory import ContextKeyFactory
from services.context_inspection import (
    AdminContextInspectionService,
    ContextInspection,
    ContextMessageInspection,
    ContextMessagePreview,
    ContextPreview,
    DEFAULT_CONTEXT_INSPECTION_LIMIT,
    DEFAULT_CONTEXT_PREVIEW_LIMIT,
)
from services.context_manager import ContextManager, ConversationKey
from services.context_scope import ContextScope
from services.discord_identity import DiscordUserIdentity
from services.memory.persistence_service import (
    ContextMemoryClearError,
    ContextPersistenceService,
)
from services.token_estimator import TokenEstimator


class InvalidTargetChannelError(ValueError):
    """Raised when an admin target channel is invalid or outside this guild."""


class UnsupportedAdminContextScopeError(RuntimeError):
    """Raised when a safe target cannot be expressed for the configured scope."""


@dataclass(frozen=True, slots=True)
class ClearContextResult:
    """Safe metadata describing one completed administrative clear operation."""

    scope: ContextScope
    guild_id: int
    channel_id: int
    key: ConversationKey


@dataclass(frozen=True, slots=True)
class ContextStatus:
    """Safe, content-free context statistics intended for an admin response."""

    scope: ContextScope
    guild_id: int
    channel_id: int
    key: ConversationKey
    recent_message_count: int
    has_summary: bool
    summary_revision: int | None
    estimated_summary_tokens: int | None
    has_active_request_lock: bool
    persistence_enabled: bool = False
    persistence_loaded: bool = False
    persistence_exists: bool | None = None
    persistence_state_revision: int | None = None
    persistence_message_count: int | None = None
    persistence_summary_revision: int | None = None
    persistence_last_persisted_at_utc: datetime | None = None


class AdminContextHandler:
    """Operate on only a validated target-channel context key."""

    def __init__(
        self,
        context_manager: ContextManager,
        context_key_factory: ContextKeyFactory,
        token_estimator: TokenEstimator,
        context_persistence: ContextPersistenceService | None = None,
    ) -> None:
        self._context_manager = context_manager
        self._context_key_factory = context_key_factory
        self._token_estimator = token_estimator
        self._context_persistence = context_persistence
        self._inspection_service = AdminContextInspectionService(
            context_manager,
            token_estimator,
            context_persistence,
        )

    async def clear(
        self, interaction: discord.Interaction, target_channel: discord.TextChannel
    ) -> ClearContextResult:
        """Clear a validated target key without calling an LLM."""
        key, guild_id, channel_id = self.resolve_target_key(interaction, target_channel)
        async with self._context_manager.request_scope(key):
            if self._context_persistence is None:
                await self._context_manager.clear(key)
            else:
                await self._context_persistence.clear(key)
        return ClearContextResult(
            scope=self._context_key_factory.scope,
            guild_id=guild_id,
            channel_id=channel_id,
            key=key,
        )

    async def get_status(
        self, interaction: discord.Interaction, target_channel: discord.TextChannel
    ) -> ContextStatus:
        """Read safe statistics without creating context entries or locks."""
        key, guild_id, channel_id = self.resolve_target_key(interaction, target_channel)
        messages = await self._context_manager.get_messages(key)
        summary = await self._context_manager.get_summary(key)
        has_active_request_lock = await self._context_manager.has_active_request_lock(key)
        metadata = (
            await self._context_persistence.get_metadata(key)
            if self._context_persistence is not None
            else None
        )
        return ContextStatus(
            scope=self._context_key_factory.scope,
            guild_id=guild_id,
            channel_id=channel_id,
            key=key,
            recent_message_count=len(messages),
            has_summary=summary is not None,
            summary_revision=summary.revision if summary is not None else None,
            estimated_summary_tokens=(
                self._token_estimator.estimate_text(summary.text)
                if summary is not None
                else None
            ),
            has_active_request_lock=has_active_request_lock,
            persistence_enabled=(
                self._context_persistence is not None
                and self._context_persistence.enabled
            ),
            persistence_loaded=(
                self._context_persistence.is_loaded(key)
                if self._context_persistence is not None
                else False
            ),
            persistence_exists=metadata.exists if metadata is not None else None,
            persistence_state_revision=(
                metadata.state_revision if metadata is not None else None
            ),
            persistence_message_count=(
                metadata.recent_message_count if metadata is not None else None
            ),
            persistence_summary_revision=(
                metadata.summary_revision if metadata is not None else None
            ),
            persistence_last_persisted_at_utc=(
                metadata.last_persisted_at_utc if metadata is not None else None
            ),
        )

    async def inspect(
        self,
        interaction: discord.Interaction,
        target_channel: discord.TextChannel,
        *,
        limit: int = DEFAULT_CONTEXT_INSPECTION_LIMIT,
    ) -> ContextInspection:
        """Return a bounded metadata projection without loading or mutating context."""
        key, guild_id, channel_id = self.resolve_target_key(interaction, target_channel)
        return await self._inspection_service.inspect(
            key,
            guild_id=guild_id,
            channel_id=channel_id,
            limit=limit,
        )

    async def preview(
        self,
        interaction: discord.Interaction,
        target_channel: discord.TextChannel,
        *,
        limit: int = DEFAULT_CONTEXT_PREVIEW_LIMIT,
    ) -> ContextPreview:
        """Return bounded formal-message text without loading or mutating context."""
        key, guild_id, channel_id = self.resolve_target_key(interaction, target_channel)
        return await self._inspection_service.preview(
            key,
            guild_id=guild_id,
            channel_id=channel_id,
            limit=limit,
        )

    def resolve_target_key(
        self, interaction: discord.Interaction, target_channel: discord.TextChannel
    ) -> tuple[ConversationKey, int, int]:
        """Resolve one existing admin-context target without duplicating scope checks."""
        guild_id, channel_id = self._validate_target_channel(interaction, target_channel)
        if self._context_key_factory.scope is ContextScope.USER_CHANNEL:
            raise UnsupportedAdminContextScopeError(
                "Administrative context operations do not support user_channel scope."
            )

        identity = DiscordUserIdentity.from_discord_user(interaction.user)
        return (
            self._context_key_factory.create(
                guild_id=guild_id,
                channel_id=channel_id,
                identity=identity,
            ),
            guild_id,
            channel_id,
        )

    @staticmethod
    def _validate_target_channel(
        interaction: discord.Interaction, target_channel: discord.TextChannel
    ) -> tuple[int, int]:
        interaction_guild_id = interaction.guild_id
        target_guild = getattr(target_channel, "guild", None)
        target_guild_id = getattr(target_guild, "id", None)
        target_channel_id = getattr(target_channel, "id", None)
        if (
            type(interaction_guild_id) is not int
            or type(target_guild_id) is not int
            or type(target_channel_id) is not int
            or interaction_guild_id != target_guild_id
            or target_channel_id <= 0
        ):
            raise InvalidTargetChannelError(
                "Target channel is invalid or outside the current guild."
            )
        return target_guild_id, target_channel_id


def format_context_inspection(inspection: ContextInspection) -> str:
    """Render metadata only, with a hard Discord-safe output bound."""
    summary_tokens = (
        str(inspection.estimated_summary_tokens)
        if inspection.estimated_summary_tokens is not None
        else "none"
    )
    lines = [
        "Context inspection",
        f"Scope: {inspection.scope.value}",
        f"Guild ID: {inspection.guild_id}",
        f"Channel ID: {inspection.channel_id}",
        "",
        "RAM",
        f"Loaded: {_yes_no(inspection.ram_loaded)}",
        f"Recent messages: {inspection.ram_recent_message_count}",
        "",
        "Persistent",
        f"Enabled: {_yes_no(inspection.persistence_enabled)}",
        f"Record exists: {_optional_yes_no(inspection.persistent_record_exists)}",
        f"Revision: {_none(inspection.persistent_state_revision)}",
        f"Messages: {_none(inspection.persistent_message_count)}",
        "",
        "Summary",
        f"Exists: {_yes_no(inspection.summary_exists)}",
        f"Revision: {_none(inspection.summary_revision)}",
        f"Estimated tokens: {summary_tokens}",
        "",
        f"Active request: {_yes_no(inspection.active_request_lock)}",
        f"Selected inspection source: {inspection.selected_source}",
    ]
    if inspection.active_request_lock:
        lines.append("Snapshot may be in-flight.")

    header = "\n".join(lines)
    if not inspection.messages:
        return header

    message_header = (
        f"Recent formal messages (last {len(inspection.messages)})"
    )
    message_lines = [_format_message_metadata(message) for message in inspection.messages]
    omitted = False
    while True:
        body_lines = [message_header]
        if omitted:
            body_lines.append("... older metadata omitted")
        body_lines.extend(message_lines)
        formatted = f"{header}\n\n" + "\n".join(body_lines)
        if len(formatted) <= 2_000 or not message_lines:
            return formatted[:2_000]
        message_lines.pop(0)
        omitted = True


def _format_message_metadata(message: ContextMessageInspection) -> str:
    """Render only a deliberately content-free message projection."""
    return (
        f"#{message.ordinal}  {message.role:<9} "
        f"author={_none(message.author_id)} "
        f"source={_none(message.source_message_id)} "
        f"time={_format_datetime(message.source_message_occurred_at_utc)} "
        f"chars={message.content_character_count} "
        f"tokens={message.estimated_content_tokens}"
    )


def _format_datetime(value: datetime | None) -> str:
    return value.isoformat() if value is not None else "none"


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _optional_yes_no(value: bool | None) -> str:
    return _yes_no(value) if value is not None else "not applicable"


def _none(value: object | None) -> str:
    return str(value) if value is not None else "none"


def format_context_preview(preview: ContextPreview) -> str:
    """Render one bounded, mention-safe preview without exposing raw DTO reprs."""
    header = "\n".join(
        [
            "Context preview",
            f"Scope: {preview.scope.value}",
            f"Guild ID: {preview.guild_id}",
            f"Channel ID: {preview.channel_id}",
            f"Selected source: {preview.selected_source}",
            f"Active request: {_yes_no(preview.active_request_lock)}",
            f"Summary exists: {_yes_no(preview.summary_exists)}",
            f"Summary revision: {_none(preview.summary_revision)}",
        ]
        + (["Snapshot may be in-flight."] if preview.active_request_lock else [])
    )
    if len(header) > 2_000:
        # This has no retained content and therefore remains a safe final
        # fallback even for malformed non-Discord identifier inputs in tests.
        return "Context preview\nPreview metadata is unavailable."
    if not preview.messages:
        return header

    message_header = (
        f"Recent formal messages (last {len(preview.messages)}, max 240 chars each)"
    )
    messages = list(preview.messages)
    omitted = False
    while len(messages) > 1:
        formatted = _assemble_context_preview(
            header, message_header, messages, older_entries_omitted=omitted
        )
        if len(formatted) <= 2_000:
            return formatted
        messages.pop(0)
        omitted = True

    single_message = messages[0]
    for display_limit in range(len(single_message.preview_text), -1, -1):
        formatted = _assemble_context_preview(
            header,
            message_header,
            messages,
            older_entries_omitted=omitted,
            final_message_display_limit=display_limit,
        )
        if len(formatted) <= 2_000:
            return formatted

    # The header has already been bounded and the entry renderer never emits
    # raw text, so this content-free fallback cannot cut a content frame.
    return "Context preview\nPreview output is unavailable."


def _assemble_context_preview(
    header: str,
    message_header: str,
    messages: list[ContextMessagePreview],
    *,
    older_entries_omitted: bool,
    final_message_display_limit: int | None = None,
) -> str:
    lines = [header, "", message_header]
    if older_entries_omitted:
        lines.append("... older preview entries omitted")
    for message in messages:
        display_limit = (
            final_message_display_limit if len(messages) == 1 else None
        )
        lines.extend(("", _format_preview_message(message, display_limit=display_limit)))
    return "\n".join(lines)


def _format_preview_message(
    message: ContextMessagePreview, *, display_limit: int | None = None
) -> str:
    preview_text = message.preview_text
    display_truncated = False
    if display_limit is not None and len(preview_text) > display_limit:
        preview_text = _truncate_display_copy(preview_text, display_limit)
        display_truncated = True
    content_lines = _safe_preview_content_lines(preview_text)
    return "\n".join(
        [
            f"#{message.ordinal} {message.role} "
            f"author={_none(message.author_id)} "
            f"source={_none(message.source_message_id)} "
            f"chars={message.original_character_count} "
            f"truncated={_yes_no(message.truncated or display_truncated)}",
            *(f"│ {line}" for line in content_lines),
        ]
    )


def _truncate_display_copy(value: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(value) <= limit:
        return value
    if limit == 1:
        return "…"
    return value[: limit - 1] + "…"


def _safe_preview_content_lines(value: str) -> tuple[str, ...]:
    if not value:
        return ("<empty>",)
    if value.isspace():
        return ("<whitespace-only>",)
    escaped = discord.utils.escape_markdown(
        discord.utils.escape_mentions(value), as_needed=False
    )
    return tuple(escaped.split("\n"))
