"""Read-only, content-free projections for administrative context inspection."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from services.context_manager import ContextManager, ContextStateSnapshot, ConversationKey
from services.context_scope import ContextScope
from services.conversation_summary import ConversationSummary
from services.llm.base import ConversationMessage
from services.memory.models import PersistentContextInspectionSnapshot, PersistentContextMetadata
from services.memory.persistence_service import ContextPersistenceService
from services.token_estimator import TokenEstimator


DEFAULT_CONTEXT_INSPECTION_LIMIT = 10
MAX_CONTEXT_INSPECTION_LIMIT = 20
DEFAULT_CONTEXT_PREVIEW_LIMIT = 3
MAX_CONTEXT_PREVIEW_LIMIT = 5
MAX_CONTEXT_PREVIEW_CHARS_PER_MESSAGE = 240
ContextInspectionSource = Literal["ram", "persistent", "none"]


class InvalidContextInspectionLimit(ValueError):
    """Raised when an inspection limit lies outside its narrow safe range."""


class InvalidContextPreviewLimit(ValueError):
    """Raised when a content-preview limit lies outside its narrow safe range."""


@dataclass(frozen=True, slots=True)
class ContextMessageInspection:
    """Metadata-only projection of one formal user or assistant message."""

    ordinal: int
    role: str
    author_id: int | None
    source_message_id: int | None
    source_message_occurred_at_utc: datetime | None
    content_character_count: int
    estimated_content_tokens: int

    def __post_init__(self) -> None:
        if type(self.ordinal) is not int or self.ordinal < 1:
            raise ValueError("ordinal must be a positive integer.")
        if self.role not in {"user", "assistant"}:
            raise ValueError("role must be user or assistant.")
        for name, value in (
            ("author_id", self.author_id),
            ("source_message_id", self.source_message_id),
        ):
            if value is not None and type(value) is not int:
                raise TypeError(f"{name} must be an integer or None.")
        if self.source_message_occurred_at_utc is not None and not isinstance(
            self.source_message_occurred_at_utc, datetime
        ):
            raise TypeError("source_message_occurred_at_utc must be a datetime or None.")
        if type(self.content_character_count) is not int or self.content_character_count < 0:
            raise ValueError("content_character_count must be a non-negative integer.")
        if type(self.estimated_content_tokens) is not int or self.estimated_content_tokens < 0:
            raise ValueError("estimated_content_tokens must be a non-negative integer.")


@dataclass(frozen=True, slots=True)
class ContextInspection:
    """Immutable metadata-only result for one authorized context inspection."""

    scope: ContextScope
    guild_id: int
    channel_id: int
    ram_loaded: bool
    ram_recent_message_count: int
    persistence_enabled: bool
    persistent_record_exists: bool | None
    persistent_state_revision: int | None
    persistent_message_count: int | None
    summary_exists: bool
    summary_revision: int | None
    estimated_summary_tokens: int | None
    active_request_lock: bool
    selected_source: ContextInspectionSource
    messages: tuple[ContextMessageInspection, ...]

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
            isinstance(message, ContextMessageInspection) for message in self.messages
        ):
            raise TypeError("messages must be ContextMessageInspection values.")


@dataclass(frozen=True, slots=True)
class ContextMessagePreview:
    """One bounded, content-bearing preview safe only for authorized display."""

    ordinal: int
    role: str
    author_id: int | None
    source_message_id: int | None
    original_character_count: int
    preview_character_count: int
    truncated: bool
    preview_text: str = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.ordinal) is not int or self.ordinal < 1:
            raise ValueError("ordinal must be a positive integer.")
        if self.role not in {"user", "assistant"}:
            raise ValueError("role must be user or assistant.")
        for name, value in (
            ("author_id", self.author_id),
            ("source_message_id", self.source_message_id),
        ):
            if value is not None and type(value) is not int:
                raise TypeError(f"{name} must be an integer or None.")
        if (
            type(self.original_character_count) is not int
            or self.original_character_count < 0
        ):
            raise ValueError("original_character_count must be a non-negative integer.")
        if (
            type(self.preview_character_count) is not int
            or self.preview_character_count < 0
        ):
            raise ValueError("preview_character_count must be a non-negative integer.")
        if type(self.truncated) is not bool or not isinstance(self.preview_text, str):
            raise TypeError("preview fields have invalid types.")
        if self.preview_character_count != len(self.preview_text):
            raise ValueError("preview_character_count must match preview_text.")
        if self.preview_character_count > MAX_CONTEXT_PREVIEW_CHARS_PER_MESSAGE:
            raise ValueError("preview_text exceeds the fixed safe character bound.")


@dataclass(frozen=True, slots=True)
class ContextPreview:
    """Bounded formal-message text available only to an authorized formatter."""

    scope: ContextScope
    guild_id: int
    channel_id: int
    ram_loaded: bool
    persistence_enabled: bool
    persistent_record_exists: bool | None
    active_request_lock: bool
    selected_source: ContextInspectionSource
    summary_exists: bool
    summary_revision: int | None
    messages: tuple[ContextMessagePreview, ...]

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
            isinstance(message, ContextMessagePreview) for message in self.messages
        ):
            raise TypeError("messages must be ContextMessagePreview values.")


@dataclass(frozen=True, slots=True)
class _ContextSourceRead:
    """Internal raw source selection result; never log or return it directly."""

    ram_loaded: bool
    ram_recent_message_count: int
    persistence_enabled: bool
    persistent_record_exists: bool | None
    persistent_state_revision: int | None
    persistent_message_count: int | None
    persistent_summarized_through_sequence: int | None
    active_request_lock: bool
    selected_source: ContextInspectionSource
    state: ContextStateSnapshot | PersistentContextInspectionSnapshot | None = field(
        repr=False
    )


class AdminContextInspectionService:
    """Build bounded inspection projections without mutating conversation state."""

    def __init__(
        self,
        context_manager: ContextManager,
        token_estimator: TokenEstimator,
        context_persistence: ContextPersistenceService | None = None,
    ) -> None:
        self._context_manager = context_manager
        self._token_estimator = token_estimator
        self._context_persistence = context_persistence

    async def inspect(
        self, key: ConversationKey, *, guild_id: int, channel_id: int, limit: int
    ) -> ContextInspection:
        """Create a bounded snapshot without locks, lazy loads, or writes."""
        self._validate_limit(limit)
        source = await self.read_context_source(key)
        messages, summary = self.source_parts(source.state)
        selected_messages = messages[-limit:]
        first_ordinal = len(messages) - len(selected_messages) + 1
        return ContextInspection(
            scope=key.scope,
            guild_id=_require_positive_id(guild_id, "guild_id"),
            channel_id=_require_positive_id(channel_id, "channel_id"),
            ram_loaded=source.ram_loaded,
            ram_recent_message_count=source.ram_recent_message_count,
            persistence_enabled=source.persistence_enabled,
            persistent_record_exists=source.persistent_record_exists,
            persistent_state_revision=source.persistent_state_revision,
            persistent_message_count=source.persistent_message_count,
            summary_exists=summary is not None,
            summary_revision=summary.revision if summary is not None else None,
            estimated_summary_tokens=(
                self._token_estimator.estimate_text(summary.text)
                if summary is not None
                else None
            ),
            active_request_lock=source.active_request_lock,
            selected_source=source.selected_source,
            messages=tuple(
                self._project_message(message, ordinal=first_ordinal + index)
                for index, message in enumerate(selected_messages)
            ),
        )

    async def preview(
        self, key: ConversationKey, *, guild_id: int, channel_id: int, limit: int
    ) -> ContextPreview:
        """Create a bounded formal-text preview without mutating context state."""
        self._validate_preview_limit(limit)
        source = await self.read_context_source(key)
        messages, summary = self.source_parts(source.state)
        selected_messages = messages[-limit:]
        first_ordinal = len(messages) - len(selected_messages) + 1
        return ContextPreview(
            scope=key.scope,
            guild_id=_require_positive_id(guild_id, "guild_id"),
            channel_id=_require_positive_id(channel_id, "channel_id"),
            ram_loaded=source.ram_loaded,
            persistence_enabled=source.persistence_enabled,
            persistent_record_exists=source.persistent_record_exists,
            active_request_lock=source.active_request_lock,
            selected_source=source.selected_source,
            summary_exists=summary is not None,
            summary_revision=summary.revision if summary is not None else None,
            messages=tuple(
                self._preview_message(message, ordinal=first_ordinal + index)
                for index, message in enumerate(selected_messages)
            ),
        )

    async def read_context_source(self, key: ConversationKey) -> _ContextSourceRead:
        """Select one RAM or durable source for internal read-only projections.

        This is deliberately shared by inspection, preview, and export so their
        source-arbitration rules cannot drift.  Its content-bearing return value
        is internal-only and must never be logged or sent to Discord directly.
        """
        ram_state = await self._context_manager.get_state(key)
        active_request_lock = await self._context_manager.has_active_request_lock(key)
        persistence_enabled = bool(
            self._context_persistence is not None and self._context_persistence.enabled
        )
        ram_loaded = (
            self._context_persistence.is_loaded(key)
            if persistence_enabled and self._context_persistence is not None
            else bool(ram_state.messages or ram_state.summary is not None)
        )
        if ram_loaded:
            metadata = await self._persistent_metadata(key, persistence_enabled)
            return _ContextSourceRead(
                ram_loaded=True,
                ram_recent_message_count=len(ram_state.messages),
                persistence_enabled=persistence_enabled,
                persistent_record_exists=(
                    metadata.exists if metadata is not None else None
                ),
                persistent_state_revision=(
                    metadata.state_revision if metadata is not None else None
                ),
                persistent_message_count=(
                    metadata.recent_message_count if metadata is not None else None
                ),
                persistent_summarized_through_sequence=(
                    self._loaded_summarized_through(key, persistence_enabled)
                ),
                active_request_lock=active_request_lock,
                selected_source="ram",
                state=ram_state,
            )
        if persistence_enabled:
            snapshot = await self._persistent_snapshot(key)
            return _ContextSourceRead(
                ram_loaded=False,
                ram_recent_message_count=len(ram_state.messages),
                persistence_enabled=True,
                persistent_record_exists=snapshot.exists,
                persistent_state_revision=snapshot.state_revision,
                persistent_message_count=len(snapshot.messages),
                persistent_summarized_through_sequence=(
                    snapshot.summarized_through_sequence
                ),
                active_request_lock=active_request_lock,
                selected_source="persistent" if snapshot.exists else "none",
                state=snapshot if snapshot.exists else None,
            )
        return _ContextSourceRead(
            ram_loaded=False,
            ram_recent_message_count=len(ram_state.messages),
            persistence_enabled=False,
            persistent_record_exists=None,
            persistent_state_revision=None,
            persistent_message_count=None,
            persistent_summarized_through_sequence=None,
            active_request_lock=active_request_lock,
            selected_source="none",
            state=None,
        )

    async def _persistent_metadata(
        self, key: ConversationKey, persistence_enabled: bool
    ) -> PersistentContextMetadata | None:
        if not persistence_enabled or self._context_persistence is None:
            return None
        return await self._context_persistence.inspect_metadata(key)

    def _loaded_summarized_through(
        self, key: ConversationKey, persistence_enabled: bool
    ) -> int | None:
        """Read only already-loaded local summary progress; never touch SQLite."""
        if not persistence_enabled or self._context_persistence is None:
            return None
        getter = getattr(self._context_persistence, "loaded_summarized_through", None)
        return getter(key) if callable(getter) else None

    async def _persistent_snapshot(
        self, key: ConversationKey
    ) -> PersistentContextInspectionSnapshot:
        if self._context_persistence is None:
            raise RuntimeError("Persistent context inspection is not configured.")
        snapshot = await self._context_persistence.inspect_context(key)
        if snapshot is None or not snapshot.exists:
            # A concurrent clear is represented by this single authoritative
            # durable read; do not retain metadata from another read.
            return PersistentContextInspectionSnapshot(False, None, (), None)
        return snapshot

    @staticmethod
    def source_parts(
        state: ContextStateSnapshot | PersistentContextInspectionSnapshot | None,
    ) -> tuple[tuple[ConversationMessage, ...], ConversationSummary | None]:
        if state is None:
            return (), None
        return state.messages, state.summary

    def _project_message(
        self, message: ConversationMessage, *, ordinal: int
    ) -> ContextMessageInspection:
        return ContextMessageInspection(
            ordinal=ordinal,
            role=message.role,
            author_id=message.author_id,
            source_message_id=message.source_message_id,
            source_message_occurred_at_utc=(
                message.created_at_utc if message.role == "user" else None
            ),
            content_character_count=len(message.content),
            estimated_content_tokens=self._token_estimator.estimate_text(message.content),
        )

    @staticmethod
    def _preview_message(
        message: ConversationMessage, *, ordinal: int
    ) -> ContextMessagePreview:
        preview_text, truncated = _bounded_preview_text(message.content)
        return ContextMessagePreview(
            ordinal=ordinal,
            role=message.role,
            author_id=message.author_id,
            source_message_id=message.source_message_id,
            original_character_count=len(message.content),
            preview_character_count=len(preview_text),
            truncated=truncated,
            preview_text=preview_text,
        )

    @staticmethod
    def _validate_limit(limit: int) -> None:
        if type(limit) is not int or not 1 <= limit <= MAX_CONTEXT_INSPECTION_LIMIT:
            raise InvalidContextInspectionLimit(
                f"limit must be between 1 and {MAX_CONTEXT_INSPECTION_LIMIT}."
            )

    @staticmethod
    def _validate_preview_limit(limit: int) -> None:
        if type(limit) is not int or not 1 <= limit <= MAX_CONTEXT_PREVIEW_LIMIT:
            raise InvalidContextPreviewLimit(
                f"limit must be between 1 and {MAX_CONTEXT_PREVIEW_LIMIT}."
            )


def _require_positive_id(value: int | None, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer for context inspection.")
    return value


def _bounded_preview_text(content: str) -> tuple[str, bool]:
    """Normalize a display copy and deterministically retain at most 240 chars."""
    normalized = _normalize_preview_text(content)
    if len(content) <= MAX_CONTEXT_PREVIEW_CHARS_PER_MESSAGE:
        return normalized, False
    return normalized[: MAX_CONTEXT_PREVIEW_CHARS_PER_MESSAGE - 1] + "…", True


def _normalize_preview_text(content: str) -> str:
    """Remove only unsafe control presentation from a display copy."""
    line_normalized = (
        content.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\u0085", "\n")
        .replace("\u2028", "\n")
        .replace("\u2029", "\n")
    )
    return "".join(
        character
        if character in {"\n", "\t"} or (ord(character) >= 32 and ord(character) != 127)
        else "�"
        for character in line_normalized
    )
