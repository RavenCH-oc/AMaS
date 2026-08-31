"""Immutable, provider-neutral content parts for multimodal LLM requests."""

from dataclasses import dataclass
from enum import Enum

from services.context_provenance import (
    ContextSourceReference,
    ConversationContextSource,
)
from services.image_input import ImageInput


class ImageDetail(str, Enum):
    """Optional future hint for a vision-capable provider adapter."""

    AUTO = "auto"
    LOW = "low"
    HIGH = "high"


class ImageSource(str, Enum):
    """The Discord-message origin of a request-only image."""

    DIRECT_REPLY_ATTACHMENT = "replied_message"
    CURRENT_REQUEST_ATTACHMENT = "current_message"

    # Compatibility aliases preserve every existing provider adapter and payload.
    REPLIED_MESSAGE = DIRECT_REPLY_ATTACHMENT
    CURRENT_MESSAGE = CURRENT_REQUEST_ATTACHMENT


@dataclass(frozen=True, slots=True)
class TextContent:
    """One non-empty text content part."""

    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("TextContent.text must be a non-blank string.")


@dataclass(frozen=True, slots=True)
class ImageContent:
    """One validated image part without a URL, base64 representation, or SDK type."""

    image: ImageInput
    detail: ImageDetail | None = None
    source: ImageSource = ImageSource.CURRENT_MESSAGE

    def __post_init__(self) -> None:
        if not isinstance(self.image, ImageInput):
            raise TypeError("ImageContent.image must be an ImageInput.")
        if self.detail is not None and not isinstance(self.detail, ImageDetail):
            raise TypeError("ImageContent.detail must be an ImageDetail or None.")
        if not isinstance(self.source, ImageSource):
            raise TypeError("ImageContent.source must be an ImageSource.")


MessageContentPart = TextContent | ImageContent


@dataclass(frozen=True, slots=True)
class MultimodalMessage:
    """A complete provider-neutral message with ordered text and image parts."""

    role: str
    parts: tuple[MessageContentPart, ...]
    author_id: int | None = None
    author_display_name: str | None = None
    context_source: ConversationContextSource = ConversationContextSource.CURRENT_REQUEST
    source_reference: ContextSourceReference | None = None

    def __post_init__(self) -> None:
        if self.role not in {"system", "user", "assistant"}:
            raise ValueError("MultimodalMessage.role must be system, user, or assistant.")
        if not isinstance(self.parts, tuple) or not self.parts:
            raise ValueError("MultimodalMessage.parts must be a non-empty tuple.")
        if not all(isinstance(part, (TextContent, ImageContent)) for part in self.parts):
            raise TypeError("MultimodalMessage.parts contains an unsupported content part.")
        if self.role in {"system", "assistant"} and any(
            isinstance(part, ImageContent) for part in self.parts
        ):
            raise ValueError("System and assistant messages currently support text only.")
        if self.author_id is not None and (
            type(self.author_id) is not int or self.author_id <= 0
        ):
            raise ValueError("author_id must be a positive integer or None.")
        if self.author_display_name is not None and not isinstance(
            self.author_display_name, str
        ):
            raise TypeError("author_display_name must be a string or None.")
        if not isinstance(self.context_source, ConversationContextSource):
            raise TypeError("context_source must be a ConversationContextSource.")
        if self.source_reference is not None and (
            not isinstance(self.source_reference, ContextSourceReference)
            or self.source_reference.source is not self.context_source
        ):
            raise ValueError("source_reference must match context_source.")

        image_sources: set[tuple[int, int]] = set()
        for part in self.parts:
            if not isinstance(part, ImageContent):
                continue
            source = (
                part.image.source_message_id,
                part.image.source_attachment_id,
            )
            if source in image_sources:
                raise ValueError("The same ImageInput cannot occur twice in one message.")
            image_sources.add(source)
