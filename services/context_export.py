"""Read-only full retained-context export projections for authorized admins."""

from dataclasses import dataclass, field

from services.context_inspection import (
    AdminContextInspectionService,
    ContextInspectionSource,
)
from services.context_manager import ConversationKey
from services.context_scope import ContextScope
from services.conversation_summary import ConversationSummary
from services.llm.base import ConversationMessage


MAX_CONTEXT_EXPORT_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ContextExportSnapshot:
    """One internal full-text snapshot, never safe for ``repr`` or logging."""

    scope: ContextScope
    guild_id: int
    channel_id: int
    selected_source: ContextInspectionSource
    ram_was_loaded: bool
    persistence_enabled: bool
    persistent_record_exists: bool | None
    persistent_revision: int | None
    active_request: bool
    summarized_through_sequence: int | None
    summary: ConversationSummary | None = field(repr=False)
    messages: tuple[ConversationMessage, ...] = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.scope, ContextScope):
            raise TypeError("scope must be a ContextScope.")
        if type(self.guild_id) is not int or self.guild_id <= 0:
            raise ValueError("guild_id must be a positive integer.")
        if type(self.channel_id) is not int or self.channel_id <= 0:
            raise ValueError("channel_id must be a positive integer.")
        if self.selected_source not in {"ram", "persistent", "none"}:
            raise ValueError("selected_source is invalid.")
        if not isinstance(self.messages, tuple) or not all(
            isinstance(message, ConversationMessage) for message in self.messages
        ):
            raise TypeError("messages must be ConversationMessage values.")
        if self.summary is not None and not isinstance(self.summary, ConversationSummary):
            raise TypeError("summary must be a ConversationSummary or None.")
        if self.summarized_through_sequence is not None and (
            type(self.summarized_through_sequence) is not int
            or self.summarized_through_sequence < 0
        ):
            raise ValueError("summarized_through_sequence must be non-negative or None.")


@dataclass(frozen=True, slots=True)
class ContextExportPayload:
    """UTF-8 attachment data kept out of dataclass representations and logs."""

    byte_count: int
    text: str = field(repr=False)
    data: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.byte_count) is not int or self.byte_count < 0:
            raise ValueError("byte_count must be a non-negative integer.")
        if not isinstance(self.text, str) or not isinstance(self.data, bytes):
            raise TypeError("export payload must contain text and UTF-8 bytes.")
        if self.byte_count != len(self.data):
            raise ValueError("byte_count must match data length.")


class ContextExportService:
    """Build full retained-context attachments without mutating conversation state."""

    def __init__(self, source_reader: AdminContextInspectionService) -> None:
        self._source_reader = source_reader

    async def snapshot(
        self, key: ConversationKey, *, guild_id: int, channel_id: int
    ) -> ContextExportSnapshot | None:
        """Take the shared authoritative read-only source snapshot once."""
        source = await self._source_reader.read_context_source(key)
        messages, summary = self._source_reader.source_parts(source.state)
        if not messages and summary is None:
            return None

        return ContextExportSnapshot(
            scope=key.scope,
            guild_id=_require_positive_id(guild_id, "guild_id"),
            channel_id=_require_positive_id(channel_id, "channel_id"),
            selected_source=source.selected_source,
            ram_was_loaded=source.ram_loaded,
            persistence_enabled=source.persistence_enabled,
            persistent_record_exists=source.persistent_record_exists,
            persistent_revision=source.persistent_state_revision,
            active_request=source.active_request_lock,
            summarized_through_sequence=source.persistent_summarized_through_sequence,
            summary=summary,
            messages=messages,
        )

    @staticmethod
    def render(snapshot: ContextExportSnapshot) -> ContextExportPayload:
        """Render raw retained strings into a deterministic UTF-8 text attachment."""
        summary = snapshot.summary
        lines = [
            "AMaS Retained Context Export",
            "============================",
            "",
            f"Scope: {snapshot.scope.value}",
            f"Guild ID: {snapshot.guild_id}",
            f"Target Channel ID: {snapshot.channel_id}",
            f"Selected Source: {snapshot.selected_source}",
            f"RAM Loaded: {_yes_no(snapshot.ram_was_loaded)}",
            f"Persistence Enabled: {_yes_no(snapshot.persistence_enabled)}",
            "Persistent Record Exists: "
            f"{_optional_yes_no(snapshot.persistent_record_exists)}",
            "Persistent Revision: "
            f"{_optional_number(snapshot.persistent_revision)}",
            f"Active Request: {_yes_no(snapshot.active_request)}",
            "",
            f"Retained Formal Messages: {len(snapshot.messages)}",
            f"Summary Exists: {_yes_no(summary is not None)}",
            "Summary Revision: "
            f"{_optional_number(summary.revision if summary is not None else None)}",
            "Summary Source Message Count: "
            f"{_optional_number(summary.source_message_count if summary is not None else None)}",
            "Summarized Through Sequence: "
            f"{_optional_number(snapshot.summarized_through_sequence)}",
            "",
            "NOTICE:",
            "This export contains the currently retained formal context,",
            "not complete Discord history.",
            "",
            "================================",
            "SUMMARY",
            "================================",
            "",
            summary.text if summary is not None else "(none)",
            "",
            "================================",
            "RETAINED FORMAL MESSAGES",
            "================================",
        ]
        total = len(snapshot.messages)
        for index, message in enumerate(snapshot.messages, start=1):
            lines.extend(
                (
                    "",
                    f"MESSAGE {index} / {total}",
                    f"Export Index: {index}",
                    f"Role: {message.role}",
                    f"Author ID: {_optional_number(message.author_id)}",
                    "Author Display Name: "
                    f"{message.author_display_name if message.author_display_name is not None else 'none'}",
                    "Source Message ID: "
                    f"{_optional_number(message.source_message_id)}",
                    "Created At UTC: "
                    f"{message.created_at_utc.isoformat() if message.created_at_utc is not None else 'none'}",
                    f"Characters: {len(message.content)}",
                    "",
                    "----- BEGIN CONTENT -----",
                    message.content,
                    "----- END CONTENT -----",
                )
            )
        text = "\n".join(lines) + "\n"
        data = text.encode("utf-8")
        return ContextExportPayload(byte_count=len(data), text=text, data=data)


def _require_positive_id(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _optional_yes_no(value: bool | None) -> str:
    return _yes_no(value) if value is not None else "unavailable"


def _optional_number(value: int | None) -> str:
    return str(value) if value is not None else "none"
