"""Provider-independent interfaces for language-model integrations."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType

from services.context_provenance import (
    ContextSourceReference,
    ConversationContextSource,
)
from services.image_input import ImageInput
from services.usage.models import LLMResult
from services.usage.models import ProviderUsage
from services.tools.models import ToolCall, ToolChoicePolicy, ToolDefinition, ToolResult

from .content import ImageContent, MultimodalMessage, TextContent


@dataclass(frozen=True, slots=True)
class ConversationMessage:
    """A single prior message supplied as conversation context."""

    role: str
    content: str
    author_id: int | None = None
    author_display_name: str | None = None
    author_mention: str | None = None
    created_at_utc: datetime | None = None
    source_message_id: int | None = None
    context_source: ConversationContextSource = ConversationContextSource.FORMAL_HISTORY
    source_references: tuple[ContextSourceReference, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.context_source, ConversationContextSource):
            raise TypeError("context_source must be a ConversationContextSource.")
        if not isinstance(self.source_references, tuple) or not all(
            isinstance(reference, ContextSourceReference)
            for reference in self.source_references
        ):
            raise TypeError("source_references must contain ContextSourceReference values.")
        if any(
            reference.source is not self.context_source
            for reference in self.source_references
        ):
            raise ValueError("source references must match the message context source.")

    @property
    def can_be_trimmed(self) -> bool:
        return self.context_source.can_be_trimmed


class LLMProviderError(RuntimeError):
    """Base exception for a provider-neutral LLM request failure."""


class UnsupportedModalityError(LLMProviderError):
    """Raised when a provider cannot accept a requested modality."""


class UnsupportedImageMediaTypeError(LLMProviderError):
    """Raised when a provider does not accept an image media type."""


class TooManyImagesForProviderError(LLMProviderError):
    """Raised when a request exceeds the provider's image-count limit."""


class InvalidMultimodalRequestError(LLMProviderError):
    """Raised when a provider-neutral multimodal request is invalid."""


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    """Static provider capabilities known without a remote capability request."""

    supports_text: bool
    supports_images: bool
    max_images_per_request: int | None
    supported_image_media_types: frozenset[str]
    supports_streaming: bool = False
    supports_tools: bool = False
    supports_parallel_tool_calls: bool = False
    max_tool_calls_per_response: int | None = None

    def __post_init__(self) -> None:
        boolean_values = (
            self.supports_text,
            self.supports_images,
            self.supports_streaming,
            self.supports_tools,
            self.supports_parallel_tool_calls,
        )
        if not all(type(value) is bool for value in boolean_values):
            raise TypeError("Provider capability flags must be booleans.")
        if self.max_images_per_request is not None and (
            type(self.max_images_per_request) is not int
            or self.max_images_per_request <= 0
        ):
            raise ValueError("max_images_per_request must be a positive integer or None.")
        if not isinstance(self.supported_image_media_types, frozenset) or not all(
            isinstance(media_type, str) and media_type for media_type in self.supported_image_media_types
        ):
            raise TypeError("supported_image_media_types must be a frozenset of strings.")
        if not self.supports_images and (
            self.max_images_per_request is not None or self.supported_image_media_types
        ):
            raise ValueError(
                "A provider without image support cannot declare image capabilities."
            )
        if self.supports_images and (
            self.max_images_per_request is None or not self.supported_image_media_types
        ):
            raise ValueError(
                "An image-capable provider must declare an image limit and media types."
            )
        if self.max_tool_calls_per_response is not None and (
            type(self.max_tool_calls_per_response) is not int
            or self.max_tool_calls_per_response <= 0
        ):
            raise ValueError("max_tool_calls_per_response must be positive or None.")
        if not self.supports_tools and (
            self.supports_parallel_tool_calls or self.max_tool_calls_per_response is not None
        ):
            raise ValueError("A provider without tools cannot declare tool capabilities.")


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """One provider-neutral LLM turn with text-only history and ordered user parts."""

    system_prompt: str | None
    conversation_messages: tuple[ConversationMessage, ...]
    user_message: MultimodalMessage
    model_config: Mapping[str, object] | None = None
    tools: tuple[ToolDefinition, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()
    tool_choice_policy: ToolChoicePolicy = ToolChoicePolicy.NONE

    def __post_init__(self) -> None:
        if self.system_prompt is not None and not isinstance(self.system_prompt, str):
            raise TypeError("system_prompt must be a string or None.")
        if not isinstance(self.conversation_messages, tuple) or not all(
            isinstance(message, ConversationMessage)
            for message in self.conversation_messages
        ):
            raise InvalidMultimodalRequestError(
                "conversation_messages must be a tuple of ConversationMessage values."
            )
        if any(
            message.role not in {"system", "user", "assistant"}
            or not isinstance(message.content, str)
            for message in self.conversation_messages
        ):
            raise InvalidMultimodalRequestError(
                "conversation_messages must contain text-only system, user, or assistant messages."
            )
        if not isinstance(self.user_message, MultimodalMessage):
            raise InvalidMultimodalRequestError(
                "user_message must be a MultimodalMessage."
            )
        if self.user_message.role != "user":
            raise InvalidMultimodalRequestError("user_message role must be user.")
        if self.user_message.context_source is not ConversationContextSource.CURRENT_REQUEST:
            raise InvalidMultimodalRequestError(
                "LLMRequest.user_message must be the typed current request."
            )
        if any(
            message.context_source is ConversationContextSource.CURRENT_REQUEST
            for message in self.conversation_messages
        ):
            raise InvalidMultimodalRequestError(
                "The current request cannot occur in conversation history."
            )
        if self.model_config is not None:
            if not isinstance(self.model_config, Mapping) or not all(
                isinstance(key, str) for key in self.model_config
            ):
                raise InvalidMultimodalRequestError(
                    "model_config must be a mapping with string keys."
                )
            forbidden_keys = {
                key
                for key in self.model_config
                if key.casefold() in {"api_key", "authorization", "token", "secret"}
            }
            if forbidden_keys:
                raise InvalidMultimodalRequestError(
                    "LLMRequest.model_config must not contain credential values."
                )
            object.__setattr__(
                self, "model_config", MappingProxyType(dict(self.model_config))
            )
        if not isinstance(self.tools, tuple) or not all(
            isinstance(item, ToolDefinition) for item in self.tools
        ):
            raise InvalidMultimodalRequestError("tools must be a tuple of ToolDefinition.")
        if not isinstance(self.tool_results, tuple) or not all(
            isinstance(item, ToolResult) for item in self.tool_results
        ):
            raise InvalidMultimodalRequestError("tool_results must be a tuple of ToolResult.")
        if not isinstance(self.tool_choice_policy, ToolChoicePolicy):
            raise InvalidMultimodalRequestError("tool_choice_policy is invalid.")
        if self.tool_choice_policy is ToolChoicePolicy.NONE and (
            self.tools or self.tool_results
        ):
            raise InvalidMultimodalRequestError("NONE tool policy cannot carry tool data.")

    @property
    def user_text(self) -> str:
        """Return ordered text parts as the legacy text-provider user input."""
        return "\n".join(
            part.text
            for part in self.user_message.parts
            if isinstance(part, TextContent)
        )

    @property
    def image_parts(self) -> tuple[ImageContent, ...]:
        """Return ordered image parts for future provider adapter detail hints."""
        return tuple(
            part
            for part in self.user_message.parts
            if isinstance(part, ImageContent)
        )

    @property
    def images(self) -> tuple[ImageInput, ...]:
        """Return ordered image inputs without converting their binary bytes."""
        return tuple(part.image for part in self.image_parts)


@dataclass(frozen=True, slots=True)
class AssistantTurnResult:
    """One provider turn which may carry final text, calls, or both."""

    text: str | None
    tool_calls: tuple[ToolCall, ...]
    provider_name: str
    model_name: str
    usage: ProviderUsage
    finish_reason: str | None
    duration_ms: int | None

    def __post_init__(self) -> None:
        if self.text is not None and not isinstance(self.text, str):
            raise TypeError("text must be a string or None.")
        if not isinstance(self.tool_calls, tuple) or not all(
            isinstance(item, ToolCall) for item in self.tool_calls
        ):
            raise TypeError("tool_calls must be a tuple of ToolCall.")
        if self.text is None and not self.tool_calls:
            raise ValueError("Assistant turn must contain text or tool calls.")
        if not isinstance(self.provider_name, str) or not self.provider_name.strip():
            raise ValueError("provider_name must be non-blank.")
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be non-blank.")
        if not isinstance(self.usage, ProviderUsage):
            raise TypeError("usage must be ProviderUsage.")
        if self.usage.provider_name != self.provider_name or self.usage.model_name != self.model_name:
            raise ValueError("usage metadata must match the turn provider.")


class LLMProvider(ABC):
    """Common asynchronous interface implemented by every LLM provider."""

    @property
    @abstractmethod
    def capabilities(self) -> ProviderCapabilities:
        """Return static capability declarations without a network call."""

    @abstractmethod
    async def generate_request(self, request: LLMRequest) -> LLMResult:
        """Generate one provider-neutral request with safe usage metadata."""

    async def generate(
        self,
        *,
        user_message: str,
        system_prompt: str | None = None,
        conversation_messages: Sequence[ConversationMessage] = (),
        model_config: Mapping[str, object] | None = None,
    ) -> LLMResult:
        """Compatibility wrapper that creates one text-only ``LLMRequest``."""
        return await self.generate_request(
            LLMRequest(
                system_prompt=system_prompt,
                conversation_messages=tuple(conversation_messages),
                user_message=MultimodalMessage(
                    role="user", parts=(TextContent(user_message),)
                ),
                model_config=model_config,
            )
        )
