"""Typed, request-local provenance for conversation context assembly."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import IntEnum, StrEnum


class ConversationContextSource(StrEnum):
    """Closed sources that may contribute to one final provider request."""

    CURRENT_REQUEST = "current_request"
    DIRECT_REPLY = "direct_reply"
    AMBIENT_CHANNEL = "ambient_channel"
    FORMAL_HISTORY = "formal_history"
    SUMMARY = "summary"
    SEARCH_EVIDENCE = "search_evidence"
    IMAGE_EVIDENCE = "image_evidence"

    @property
    def trimming_priority(self) -> "ContextTrimmingPriority":
        """Return the existing budget policy as a source-aware contract."""
        return {
            ConversationContextSource.AMBIENT_CHANNEL:
                ContextTrimmingPriority.AMBIENT_FIRST,
            ConversationContextSource.DIRECT_REPLY:
                ContextTrimmingPriority.DIRECT_REPLY_SECOND,
            ConversationContextSource.FORMAL_HISTORY:
                ContextTrimmingPriority.FORMAL_HISTORY_OLDEST,
        }.get(self, ContextTrimmingPriority.PROTECTED)

    @property
    def can_be_trimmed(self) -> bool:
        return self.trimming_priority is not ContextTrimmingPriority.PROTECTED


class ContextAuthorType(StrEnum):
    """Closed author categories usable across Discord and provider-neutral context."""

    HUMAN = "human"
    BOT_SELF = "bot_self"
    OTHER_BOT = "other_bot"
    WEBHOOK = "webhook"
    SYSTEM = "system"


class ContextTrimmingPriority(IntEnum):
    """Default removal order; group-context preservation is a documented exception."""

    AMBIENT_FIRST = 10
    DIRECT_REPLY_SECOND = 20
    FORMAL_HISTORY_OLDEST = 30
    PROTECTED = 100


@dataclass(frozen=True, slots=True)
class ContextSourceReference:
    """Content-free source metadata retained only for the current request."""

    source: ConversationContextSource
    role: str
    source_message_id: int | None = None
    author_id: int | None = None
    author_display_name: str | None = None
    author_type: ContextAuthorType | None = None
    occurred_at_utc: datetime | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source, ConversationContextSource):
            raise TypeError("source must be a ConversationContextSource.")
        if self.role not in {"system", "user", "assistant"}:
            raise ValueError("role must be system, user, or assistant.")
        if self.source_message_id is not None and (
            type(self.source_message_id) is not int or self.source_message_id <= 0
        ):
            raise ValueError("source_message_id must be a positive integer or None.")
        if self.author_id is not None and (
            type(self.author_id) is not int or self.author_id <= 0
        ):
            raise ValueError("author_id must be a positive integer or None.")
        if self.author_display_name is not None and not isinstance(
            self.author_display_name, str
        ):
            raise TypeError("author_display_name must be a string or None.")
        if self.author_type is not None and not isinstance(
            self.author_type, ContextAuthorType
        ):
            raise TypeError("author_type must be a ContextAuthorType or None.")
        if self.occurred_at_utc is not None and (
            self.occurred_at_utc.tzinfo is None
            or self.occurred_at_utc.utcoffset() is None
        ):
            raise ValueError("occurred_at_utc must be timezone-aware or None.")

    @property
    def can_be_trimmed(self) -> bool:
        return self.source.can_be_trimmed

    @property
    def trimming_priority(self) -> ContextTrimmingPriority:
        return self.source.trimming_priority

    @property
    def is_current_request(self) -> bool:
        return self.source is ConversationContextSource.CURRENT_REQUEST

    @property
    def is_direct_reply(self) -> bool:
        return self.source is ConversationContextSource.DIRECT_REPLY

    @property
    def is_ambient_channel(self) -> bool:
        return self.source is ConversationContextSource.AMBIENT_CHANNEL

    @property
    def is_formal_history(self) -> bool:
        return self.source is ConversationContextSource.FORMAL_HISTORY


@dataclass(frozen=True, slots=True)
class ContextSectionManifest:
    """Safe source counts for one request before/after deterministic budgeting."""

    included: tuple[tuple[ConversationContextSource, int], ...] = ()
    removed_by_budget: tuple[tuple[ConversationContextSource, int], ...] = ()

    def __post_init__(self) -> None:
        self._validate_counts(self.included, "included")
        self._validate_counts(self.removed_by_budget, "removed_by_budget")

    def included_count(self, source: ConversationContextSource) -> int:
        return dict(self.included).get(source, 0)

    def removed_count(self, source: ConversationContextSource) -> int:
        return dict(self.removed_by_budget).get(source, 0)

    def format_included(self) -> str:
        return self._format(self.included)

    def format_removed(self) -> str:
        return self._format(self.removed_by_budget)

    @staticmethod
    def _validate_counts(
        values: tuple[tuple[ConversationContextSource, int], ...], label: str
    ) -> None:
        if not isinstance(values, tuple):
            raise TypeError(f"{label} must be a tuple.")
        sources: set[ConversationContextSource] = set()
        for source, count in values:
            if not isinstance(source, ConversationContextSource):
                raise TypeError(f"{label} contains an invalid source.")
            if source in sources:
                raise ValueError(f"{label} contains a duplicate source.")
            if type(count) is not int or count < 0:
                raise ValueError(f"{label} counts must be non-negative integers.")
            sources.add(source)

    @staticmethod
    def _format(values: tuple[tuple[ConversationContextSource, int], ...]) -> str:
        return ",".join(f"{source.value}:{count}" for source, count in values)
