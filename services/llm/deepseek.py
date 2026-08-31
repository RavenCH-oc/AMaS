"""DeepSeek implementation of the LLM provider interface."""

import inspect
import logging
import os
import time
from collections.abc import Mapping, Sequence
from typing import Protocol

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    RateLimitError,
)

from services.config_loader import DEEPSEEK_FLASH_MODEL, DeepSeekSettings
from .base import (
    ConversationMessage,
    LLMProvider,
    LLMRequest,
    ProviderCapabilities,
    UnsupportedModalityError,
)
from services.usage.models import LLMResult, ProviderUsage


DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = DEEPSEEK_FLASH_MODEL
logger = logging.getLogger(__name__)


class DeepSeekProviderError(RuntimeError):
    """Base error raised when a DeepSeek request cannot be completed."""


class DeepSeekConfigurationError(DeepSeekProviderError):
    """Raised when the DeepSeek provider has no API key configuration."""


class DeepSeekAuthenticationError(DeepSeekProviderError):
    """Raised when DeepSeek rejects the API credentials."""


class DeepSeekInsufficientBalanceError(DeepSeekProviderError):
    """Raised when the DeepSeek account has insufficient balance."""


class DeepSeekTimeoutError(DeepSeekProviderError):
    """Raised when a DeepSeek API request times out."""


class DeepSeekRateLimitError(DeepSeekProviderError):
    """Raised when DeepSeek rate-limits a request."""


class DeepSeekConnectionError(DeepSeekProviderError):
    """Raised when the DeepSeek API cannot be reached."""


class DeepSeekAPIError(DeepSeekProviderError):
    """Raised for other DeepSeek API failures."""


class DeepSeekResponseError(DeepSeekProviderError):
    """Raised when a DeepSeek response has no text content."""


class ChatCompletionsResource(Protocol):
    """Subset of the OpenAI SDK resource used by this provider."""

    async def create(self, **kwargs: object) -> object:
        """Create a non-streaming chat completion."""


class ChatResource(Protocol):
    """Subset of the OpenAI SDK chat resource used by this provider."""

    completions: ChatCompletionsResource


class AsyncOpenAIClient(Protocol):
    """Minimal async OpenAI-compatible client required by this provider."""

    chat: ChatResource


def create_deepseek_client(*, base_url: str) -> AsyncOpenAIClient:
    """Build one reusable non-retrying DeepSeek client without logging credentials."""
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise DeepSeekConfigurationError("DEEPSEEK_API_KEY is not set.")
    return AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        max_retries=0,
    )


class DeepSeekLLMProvider(LLMProvider):
    """Generate non-streaming text responses through DeepSeek's API."""

    _CAPABILITIES = ProviderCapabilities(
        supports_text=True,
        supports_images=False,
        max_images_per_request=None,
        supported_image_media_types=frozenset(),
        supports_streaming=False,
        supports_tools=False,
    )

    def __init__(
        self,
        *,
        client: AsyncOpenAIClient | None = None,
        model: str = DEEPSEEK_MODEL,
        base_url: str = DEEPSEEK_BASE_URL,
        timeout_seconds: float = 30.0,
        max_output_tokens: int | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-blank string.")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url must be a non-blank string.")
        if type(timeout_seconds) not in (int, float) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if max_output_tokens is not None and (
            type(max_output_tokens) is not int or not 128 <= max_output_tokens <= 4096
        ):
            raise ValueError("max_output_tokens must be between 128 and 4096.")
        self._model = model.strip()
        self._base_url = base_url.strip()
        self._timeout_seconds = float(timeout_seconds)
        self._max_output_tokens = max_output_tokens
        if client is not None:
            self._client = client
            return

        self._client = create_deepseek_client(base_url=self._base_url)

    @classmethod
    def from_environment(
        cls, settings: DeepSeekSettings, *, client: AsyncOpenAIClient | None = None
    ) -> "DeepSeekLLMProvider":
        """Construct the configured Flash provider without logging credentials."""
        return cls(
            client=client,
            model=settings.model,
            base_url=settings.base_url,
            timeout_seconds=settings.timeout_seconds,
            max_output_tokens=settings.max_output_tokens,
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        """Declare text-only support without inferring vision from a model name."""
        return self._CAPABILITIES

    @property
    def model_name(self) -> str:
        """Return fixed model metadata without exposing configuration secrets."""
        return self._model

    @property
    def request_timeout_seconds(self) -> float:
        """Expose the validated provider timeout to the shared chat service."""
        return self._timeout_seconds

    async def generate_request(self, request: LLMRequest) -> LLMResult:
        """Reject images locally, then preserve the existing text API request shape."""
        if request.images:
            raise UnsupportedModalityError(
                "DeepSeekLLMProvider does not support image input in this phase."
            )
        return await self._generate_text(
            user_message=request.user_text,
            system_prompt=request.system_prompt,
            conversation_messages=request.conversation_messages,
            model_config=request.model_config,
        )

    async def _generate_text(
        self,
        *,
        user_message: str,
        system_prompt: str | None,
        conversation_messages: Sequence[ConversationMessage],
        model_config: Mapping[str, object] | None,
    ) -> LLMResult:
        request_options = dict(model_config or {})
        if self._max_output_tokens is not None:
            request_options.setdefault("max_tokens", self._max_output_tokens)
        self._validate_model_config(request_options)

        messages: list[dict[str, str]] = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})

        messages.extend(
            {"role": message.role, "content": message.content}
            for message in conversation_messages
        )
        messages.append({"role": "user", "content": user_message})

        started_at = time.monotonic()
        try:
            completion = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                stream=False,
                extra_body={"thinking": {"type": "disabled"}},
                **request_options,
            )
        except AuthenticationError as error:
            raise DeepSeekAuthenticationError("DeepSeek authentication failed.") from error
        except RateLimitError as error:
            raise DeepSeekRateLimitError("DeepSeek rate limit reached.") from error
        except APITimeoutError as error:
            raise DeepSeekTimeoutError("DeepSeek request timed out.") from error
        except APIConnectionError as error:
            raise DeepSeekConnectionError("Could not connect to DeepSeek.") from error
        except APIStatusError as error:
            if error.status_code == 402:
                raise DeepSeekInsufficientBalanceError(
                    "DeepSeek account has insufficient balance."
                ) from error
            raise DeepSeekAPIError("DeepSeek API returned an error.") from error
        except APIError as error:
            raise DeepSeekAPIError("DeepSeek API request failed.") from error

        duration_ms = round((time.monotonic() - started_at) * 1000)
        text = self._extract_content(completion)
        usage = self._extract_usage(
            completion, image_count=0, model_name=self._model
        )
        finish_reason = self._extract_finish_reason(completion)
        return LLMResult(
            text=text,
            provider_name="deepseek",
            model_name=self._model,
            usage=usage,
            finish_reason=finish_reason,
            duration_ms=duration_ms,
        )

    @staticmethod
    def _validate_model_config(model_config: Mapping[str, object]) -> None:
        reserved_keys = {"model", "messages", "stream", "extra_body"}
        overridden_keys = reserved_keys.intersection(model_config)
        if overridden_keys:
            key_list = ", ".join(sorted(overridden_keys))
            raise ValueError(f"model_config cannot override provider settings: {key_list}")

    @staticmethod
    def _extract_content(completion: object) -> str:
        try:
            content = getattr(getattr(completion, "choices")[0], "message").content
        except (AttributeError, IndexError, TypeError) as error:
            raise DeepSeekResponseError("DeepSeek returned an invalid response.") from error

        if not isinstance(content, str):
            raise DeepSeekResponseError("DeepSeek response did not include text content.")

        return content

    @staticmethod
    def _extract_finish_reason(completion: object) -> str | None:
        try:
            finish_reason = getattr(getattr(completion, "choices")[0], "finish_reason")
        except (AttributeError, IndexError, TypeError):
            return None
        return finish_reason if isinstance(finish_reason, str) else None

    @staticmethod
    def _extract_usage(
        completion: object, *, image_count: int, model_name: str = DEEPSEEK_MODEL
    ) -> ProviderUsage:
        """Parse only token counters; malformed metadata never discards text."""
        try:
            raw_usage = getattr(completion, "usage")
            if raw_usage is None:
                raise AttributeError("usage is absent")
            input_tokens = DeepSeekLLMProvider._usage_integer(
                getattr(raw_usage, "prompt_tokens", None)
            )
            output_tokens = DeepSeekLLMProvider._usage_integer(
                getattr(raw_usage, "completion_tokens", None)
            )
            total_tokens = DeepSeekLLMProvider._usage_integer(
                getattr(raw_usage, "total_tokens", None)
            )
            details = getattr(raw_usage, "prompt_tokens_details", None)
            cached_input_tokens = DeepSeekLLMProvider._usage_integer(
                getattr(details, "cached_tokens", None) if details is not None else None
            )
            if all(
                value is None
                for value in (
                    input_tokens,
                    output_tokens,
                    total_tokens,
                    cached_input_tokens,
                )
            ):
                raise ValueError("usage contains no token counters")
            return ProviderUsage(
                provider_name="deepseek",
                model_name=model_name,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                cached_input_tokens=cached_input_tokens,
                image_count=image_count,
                usage_available=True,
            )
        except (AttributeError, TypeError, ValueError) as error:
            logger.warning(
                "DeepSeek usage metadata unavailable provider=deepseek model=%s error_type=%s.",
                model_name,
                type(error).__name__,
            )
            return ProviderUsage(
                provider_name="deepseek",
                model_name=model_name,
                input_tokens=None,
                output_tokens=None,
                total_tokens=None,
                cached_input_tokens=None,
                image_count=image_count,
                usage_available=False,
            )

    @staticmethod
    def _usage_integer(value: object) -> int | None:
        if value is None:
            return None
        if type(value) is not int or value < 0:
            raise ValueError("usage counter is invalid")
        return value

    async def aclose(self) -> None:
        """Close the reusable async SDK client when the bot shuts down."""
        close = getattr(self._client, "close", None)
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                await result
