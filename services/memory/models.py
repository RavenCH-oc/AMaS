"""Immutable, content-bearing snapshots exchanged only between memory layers."""

from dataclasses import dataclass, field
from datetime import datetime

from services.conversation_summary import ConversationSummary
from services.llm.base import ConversationMessage

from .context_key import PersistentContextKey


@dataclass(frozen=True, slots=True)
class PersistedConversationState:
    """A validated SQLite snapshot; never a live cursor or mutable list."""

    context_key: PersistentContextKey
    messages: tuple[ConversationMessage, ...]
    summary: ConversationSummary | None
    state_revision: int
    summarized_through_sequence: int
    loaded_at_utc: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.context_key, PersistentContextKey):
            raise TypeError("context_key must be a PersistentContextKey.")
        if not isinstance(self.messages, tuple):
            raise TypeError("messages must be an immutable tuple.")
        for message in self.messages:
            if not isinstance(message, ConversationMessage):
                raise TypeError("messages must contain ConversationMessage values.")
            if message.role not in {"user", "assistant"}:
                raise ValueError("Only user and assistant messages may persist.")
            if not isinstance(message.content, str) or not message.content.strip():
                raise ValueError("Persisted message content must be non-blank.")
        if self.summary is not None and (
            not isinstance(self.summary, ConversationSummary)
            or not self.summary.text.strip()
        ):
            raise ValueError("Persisted conversation summary must be non-blank.")
        if type(self.state_revision) is not int or self.state_revision < 0:
            raise ValueError("state_revision must be a non-negative integer.")
        if (
            type(self.summarized_through_sequence) is not int
            or self.summarized_through_sequence < 0
        ):
            raise ValueError(
                "summarized_through_sequence must be a non-negative integer."
            )
        if not isinstance(self.loaded_at_utc, datetime):
            raise TypeError("loaded_at_utc must be a datetime.")


@dataclass(frozen=True, slots=True)
class MemoryWriteResult:
    """Content-free result of one optimistic full-snapshot persistence attempt."""

    written: bool
    state_revision: int
    message_count: int
    summary_revision: int | None
    revision_conflict: bool = False

    def __post_init__(self) -> None:
        if type(self.written) is not bool or type(self.revision_conflict) is not bool:
            raise TypeError("Memory write outcome flags must be booleans.")
        if type(self.state_revision) is not int or self.state_revision < 0:
            raise ValueError("state_revision must be a non-negative integer.")
        if type(self.message_count) is not int or self.message_count < 0:
            raise ValueError("message_count must be a non-negative integer.")


@dataclass(frozen=True, slots=True)
class PersistentContextMetadata:
    """Safe metadata suitable for admin status and health, never message content."""

    exists: bool
    state_revision: int | None
    recent_message_count: int
    summary_revision: int | None
    last_persisted_at_utc: datetime | None
    last_accessed_at_utc: datetime | None


@dataclass(frozen=True, slots=True)
class PersistentContextInspectionSnapshot:
    """One repository-owned, read-only durable context snapshot.

    This content-bearing object is intentionally limited to the memory and
    inspection-service layers.  Discord handlers must project it into
    content-free inspection DTOs before formatting or logging it.
    """

    exists: bool
    state_revision: int | None
    messages: tuple[ConversationMessage, ...]
    summary: ConversationSummary | None
    summarized_through_sequence: int | None = None

    def __post_init__(self) -> None:
        if type(self.exists) is not bool:
            raise TypeError("exists must be a boolean.")
        if self.state_revision is not None and (
            type(self.state_revision) is not int or self.state_revision < 0
        ):
            raise ValueError("state_revision must be a non-negative integer or None.")
        if not isinstance(self.messages, tuple) or not all(
            isinstance(message, ConversationMessage) for message in self.messages
        ):
            raise TypeError("messages must be a tuple of ConversationMessage values.")
        if self.summary is not None and not isinstance(self.summary, ConversationSummary):
            raise TypeError("summary must be a ConversationSummary or None.")
        if self.summarized_through_sequence is not None and (
            type(self.summarized_through_sequence) is not int
            or self.summarized_through_sequence < 0
        ):
            raise ValueError(
                "summarized_through_sequence must be a non-negative integer or None."
            )
        if not self.exists and (
            self.state_revision is not None
            or self.messages
            or self.summary is not None
            or self.summarized_through_sequence is not None
        ):
            raise ValueError("A missing persistent context cannot carry state.")


@dataclass(frozen=True, slots=True)
class PersistentContextMutationSnapshot:
    """Internal durable state for an exact-CAS context mutation.

    This object intentionally hides all content-bearing fields from ``repr``.  It
    is not a Discord DTO and must remain within the persistence/mutation layers.
    """

    exists: bool
    state_revision: int | None
    summarized_through_sequence: int
    messages: tuple[ConversationMessage, ...] = field(repr=False)
    summary: ConversationSummary | None = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.exists) is not bool:
            raise TypeError("exists must be a boolean.")
        if self.state_revision is not None and (
            type(self.state_revision) is not int or self.state_revision < 0
        ):
            raise ValueError("state_revision must be a non-negative integer or None.")
        if (
            type(self.summarized_through_sequence) is not int
            or self.summarized_through_sequence < 0
        ):
            raise ValueError(
                "summarized_through_sequence must be a non-negative integer."
            )
        if not isinstance(self.messages, tuple) or not all(
            isinstance(message, ConversationMessage) for message in self.messages
        ):
            raise TypeError("messages must be a tuple of ConversationMessage values.")
        if self.summary is not None and not isinstance(self.summary, ConversationSummary):
            raise TypeError("summary must be a ConversationSummary or None.")
        if not self.exists and (
            self.state_revision is not None
            or self.summarized_through_sequence != 0
            or self.messages
            or self.summary is not None
        ):
            raise ValueError("A missing persistent context cannot carry mutation state.")


@dataclass(frozen=True, slots=True)
class MemoryDatabaseStatus:
    """Globally aggregated content-free statistics for guarded maintenance output."""

    schema_version: int
    context_count: int
    message_count: int
    contexts_with_summary: int
    database_size_bytes: int
    oldest_updated_at_utc: datetime | None
    newest_updated_at_utc: datetime | None
