"""Immutable, request-only context supplied by Discord transport adapters."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, StrEnum

from services.context_provenance import (
    ContextAuthorType,
    ContextSourceReference,
    ConversationContextSource,
)
from services.image_input import ImageInput


@dataclass(frozen=True, slots=True)
class AmbientMessage:
    """One recent human text message from the triggering Discord channel."""

    message_id: int
    author_id: int
    author_display_name: str
    content: str
    created_at: datetime
    context_source: ConversationContextSource = field(
        init=False, default=ConversationContextSource.AMBIENT_CHANNEL
    )

    @property
    def source_reference(self) -> ContextSourceReference:
        return ContextSourceReference(
            source=self.context_source,
            role="user",
            source_message_id=self.message_id,
            author_id=self.author_id,
            author_display_name=self.author_display_name,
            author_type=ContextAuthorType.HUMAN,
            occurred_at_utc=self.created_at,
        )


class ReplyAuthorType(str, Enum):
    """The trustworthy source category of a Discord replied-to message."""

    BOT_SELF = "bot_self"
    HUMAN = "human"
    OTHER_BOT = "other_bot"
    WEBHOOK = "webhook"


class ReplyResolutionStatus(StrEnum):
    """Safe, request-local outcome of resolving one Discord reply target."""

    RESOLVED_FROM_REFERENCE = "resolved_from_reference"
    RESOLVED_FROM_CACHE = "resolved_from_cache"
    FETCHED_FROM_CHANNEL = "fetched_from_channel"
    NO_REFERENCE = "no_reference"
    REFERENCE_UNAVAILABLE = "reference_unavailable"
    REFERENCE_FORBIDDEN = "reference_forbidden"
    REFERENCE_HTTP_FAILED = "reference_http_failed"
    REFERENCE_MALFORMED = "reference_malformed"
    REFERENCE_UNSUPPORTED_AUTHOR = "reference_unsupported_author"


@dataclass(frozen=True, slots=True)
class ReplyResolutionOutcome:
    """Content-free resolution metadata safe to carry through one chat request."""

    status: ReplyResolutionStatus

    def __post_init__(self) -> None:
        if not isinstance(self.status, ReplyResolutionStatus):
            raise TypeError("status must be a ReplyResolutionStatus.")

    @property
    def reply_target_present(self) -> bool:
        return self.status is not ReplyResolutionStatus.NO_REFERENCE

    @property
    def target_retrieved(self) -> bool:
        return self.status in {
            ReplyResolutionStatus.RESOLVED_FROM_REFERENCE,
            ReplyResolutionStatus.RESOLVED_FROM_CACHE,
            ReplyResolutionStatus.FETCHED_FROM_CHANNEL,
            ReplyResolutionStatus.REFERENCE_UNSUPPORTED_AUTHOR,
        }

    @property
    def safe_reason(self) -> str | None:
        """Return a bounded model-facing reason with no Discord or exception data."""
        return {
            ReplyResolutionStatus.REFERENCE_UNAVAILABLE: "unavailable_or_deleted",
            ReplyResolutionStatus.REFERENCE_FORBIDDEN: "forbidden",
            ReplyResolutionStatus.REFERENCE_HTTP_FAILED: "retrieval_failed",
            ReplyResolutionStatus.REFERENCE_MALFORMED: "malformed_reference",
            ReplyResolutionStatus.REFERENCE_UNSUPPORTED_AUTHOR: "unsupported_author",
        }.get(self.status)


@dataclass(frozen=True, slots=True)
class ReplyContext:
    """Text-only metadata for the Discord message targeted by a reply."""

    message_id: int
    author_id: int
    content: str
    author_display_name: str = ""
    author_type: ReplyAuthorType = ReplyAuthorType.BOT_SELF
    created_at: datetime | None = None
    context_source: ConversationContextSource = field(
        init=False, default=ConversationContextSource.DIRECT_REPLY
    )

    @property
    def source_reference(self) -> ContextSourceReference:
        return ContextSourceReference(
            source=self.context_source,
            role="user",
            source_message_id=self.message_id,
            author_id=self.author_id,
            author_display_name=self.author_display_name,
            author_type=ContextAuthorType(self.author_type.value),
            occurred_at_utc=self.created_at,
        )


@dataclass(frozen=True, slots=True)
class ReplyAttachmentContext:
    """Validated reply-image bytes kept only for the current request in RAM."""

    source_message_id: int
    source_author_id: int
    images: tuple[ImageInput, ...]

    def __post_init__(self) -> None:
        if type(self.source_message_id) is not int or self.source_message_id <= 0:
            raise ValueError("source_message_id must be a positive integer.")
        if type(self.source_author_id) is not int or self.source_author_id <= 0:
            raise ValueError("source_author_id must be a positive integer.")
        if not isinstance(self.images, tuple) or not all(
            isinstance(image, ImageInput) for image in self.images
        ):
            raise TypeError("images must be a tuple of ImageInput values.")
        if any(
            image.source_message_id != self.source_message_id
            or image.source_author_id != self.source_author_id
            for image in self.images
        ):
            raise ValueError("Reply images must retain their original message and author IDs.")
