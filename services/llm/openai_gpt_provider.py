"""Optional, non-streaming OpenAI GPT Premium provider."""

import inspect
import logging
import os
import time
from typing import Protocol

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    PermissionDeniedError,
    RateLimitError,
)

from services.config_loader import OpenAIGPTSettings
from services.usage.models import LLMResult, ProviderUsage

from .base import LLMProvider, LLMRequest, ProviderCapabilities
from .openai_gpt_payload_adapter import (
    OPENAI_GPT_SUPPORTED_IMAGE_MEDIA_TYPES,
    OpenAIGPTPayloadAdapter,
)
from .provider_errors import (
    EmptyProviderResponseError,
    ProviderAuthenticationError,
    ProviderBadRequestError,
    ProviderConnectionError,
    ProviderPermissionError,
    ProviderRateLimitError,
    ProviderResponseSchemaError,
    ProviderServerError,
    ProviderTimeoutError,
)


logger = logging.getLogger(__name__)
OPENAI_GPT_MODEL = "gpt-5.5"


class _Completions(Protocol):
    async def create(self, **kwargs: object) -> object: ...


class _Chat(Protocol):
    completions: _Completions


class AsyncOpenAIClient(Protocol):
    chat: _Chat


class OpenAIGPTProvider(LLMProvider):
    """One explicit GPT Premium request. It never retries or falls back."""

    def __init__(
        self,
        *,
        client: AsyncOpenAIClient,
        model: str = OPENAI_GPT_MODEL,
        timeout_seconds: float = 180.0,
        max_output_tokens: int = 1200,
        reasoning_effort: str = "medium",
        max_images_per_request: int = 4,
        max_raw_image_bytes: int = 7_000_000,
        max_total_raw_image_bytes: int = 16_000_000,
    ) -> None:
        if model != OPENAI_GPT_MODEL:
            raise ValueError("OpenAI GPT Premium model must be gpt-5.5.")
        if type(timeout_seconds) not in (int, float) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if type(max_output_tokens) is not int or not 128 <= max_output_tokens <= 4096:
            raise ValueError("max_output_tokens must be between 128 and 4096.")
        if reasoning_effort not in {"none", "low", "medium", "high", "xhigh"}:
            raise ValueError("reasoning_effort is invalid.")
        if type(max_images_per_request) is not int or max_images_per_request <= 0:
            raise ValueError("max_images_per_request must be positive.")
        if (
            type(max_raw_image_bytes) is not int
            or type(max_total_raw_image_bytes) is not int
            or max_raw_image_bytes <= 0
            or max_total_raw_image_bytes < max_raw_image_bytes
        ):
            raise ValueError("GPT Premium image byte limits are invalid.")
        self._client = client
        self._model = model
        self._timeout_seconds = float(timeout_seconds)
        self._max_output_tokens = max_output_tokens
        self._reasoning_effort = reasoning_effort
        self._max_raw_image_bytes = max_raw_image_bytes
        self._max_total_raw_image_bytes = max_total_raw_image_bytes
        self._capabilities = ProviderCapabilities(
            supports_text=True,
            supports_images=True,
            max_images_per_request=max_images_per_request,
            supported_image_media_types=OPENAI_GPT_SUPPORTED_IMAGE_MEDIA_TYPES,
            supports_streaming=False,
            supports_tools=True,
            supports_parallel_tool_calls=False,
            max_tool_calls_per_response=4,
        )
        self._adapter = OpenAIGPTPayloadAdapter()

    @classmethod
    def from_environment(
        cls, settings: OpenAIGPTSettings, *, client: AsyncOpenAIClient | None = None
    ) -> "OpenAIGPTProvider":
        """Create the optional client only after enabled startup validation."""
        if not settings.enabled:
            raise ValueError("OpenAI GPT Premium is disabled.")
        if client is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ProviderAuthenticationError("OPENAI_API_KEY is not set.")
            client = AsyncOpenAI(
                api_key=api_key,
                base_url=settings.base_url,
                max_retries=settings.max_retries,
                timeout=settings.timeout_seconds,
            )
        return cls(
            client=client,
            model=settings.model,
            timeout_seconds=settings.timeout_seconds,
            max_output_tokens=settings.max_output_tokens,
            reasoning_effort=settings.reasoning_effort,
            max_images_per_request=settings.max_images_per_request,
            max_raw_image_bytes=settings.max_raw_image_bytes,
            max_total_raw_image_bytes=settings.max_total_raw_image_bytes,
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def request_timeout_seconds(self) -> float:
        return self._timeout_seconds

    async def generate_request(self, request: LLMRequest) -> LLMResult:
        self._validate_images(request)
        messages = self._adapter.build_messages(request)
        started_at = time.monotonic()
        try:
            completion = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                stream=False,
                max_completion_tokens=self._max_output_tokens,
                reasoning_effort=self._reasoning_effort,
                timeout=self._timeout_seconds,
            )
        except AuthenticationError as error:
            raise ProviderAuthenticationError("OpenAI authentication failed.") from error
        except PermissionDeniedError as error:
            raise ProviderPermissionError("OpenAI access was denied.") from error
        except RateLimitError as error:
            raise ProviderRateLimitError("OpenAI rate limit reached.") from error
        except APITimeoutError as error:
            raise ProviderTimeoutError("OpenAI request timed out.") from error
        except APIConnectionError as error:
            raise ProviderConnectionError("Could not connect to OpenAI.") from error
        except BadRequestError as error:
            raise ProviderBadRequestError("OpenAI rejected the request.") from error
        except InternalServerError as error:
            raise ProviderServerError("OpenAI server error.") from error
        except APIStatusError as error:
            raise ProviderServerError("OpenAI API returned an error.") from error
        except APIError as error:
            raise ProviderServerError("OpenAI API request failed.") from error

        text = self._extract_content(completion)
        return LLMResult(
            text=text,
            provider_name="openai_gpt",
            model_name=self._model,
            usage=self._extract_usage(completion, image_count=len(request.images)),
            finish_reason=self._extract_finish_reason(completion),
            duration_ms=round((time.monotonic() - started_at) * 1000),
        )

    def _validate_images(self, request: LLMRequest) -> None:
        if len(request.images) > self._capabilities.max_images_per_request:
            raise ProviderBadRequestError("GPT Premium image count exceeds its limit.")
        total_bytes = sum(len(image.data) for image in request.images)
        if total_bytes > self._max_total_raw_image_bytes or any(
            len(image.data) > self._max_raw_image_bytes for image in request.images
        ):
            raise ProviderBadRequestError("GPT Premium image bytes exceed its limit.")

    @staticmethod
    def _extract_content(completion: object) -> str:
        try:
            content = getattr(getattr(completion, "choices")[0], "message").content
        except (AttributeError, IndexError, TypeError) as error:
            raise ProviderResponseSchemaError("OpenAI response had an invalid shape.") from error
        if not isinstance(content, str):
            raise ProviderResponseSchemaError("OpenAI response did not include text content.")
        if not content.strip():
            raise EmptyProviderResponseError("OpenAI response was empty.")
        return content

    @staticmethod
    def _extract_finish_reason(completion: object) -> str | None:
        try:
            value = getattr(getattr(completion, "choices")[0], "finish_reason")
        except (AttributeError, IndexError, TypeError):
            return None
        return value if isinstance(value, str) else None

    @staticmethod
    def _usage_integer(value: object) -> int | None:
        if value is None:
            return None
        if type(value) is not int or value < 0:
            raise ValueError("invalid usage counter")
        return value

    def _extract_usage(self, completion: object, *, image_count: int) -> ProviderUsage:
        try:
            usage = getattr(completion, "usage")
            prompt = self._usage_integer(getattr(usage, "prompt_tokens", None))
            output = self._usage_integer(getattr(usage, "completion_tokens", None))
            total = self._usage_integer(getattr(usage, "total_tokens", None))
            details = getattr(usage, "prompt_tokens_details", None)
            cached = self._usage_integer(
                getattr(details, "cached_tokens", None) if details is not None else None
            )
            if all(value is None for value in (prompt, output, total, cached)):
                raise ValueError("usage absent")
            return ProviderUsage("openai_gpt", self._model, prompt, output, total, cached, image_count, True)
        except (AttributeError, TypeError, ValueError) as error:
            logger.warning("OpenAI usage metadata unavailable provider=openai_gpt error_type=%s.", type(error).__name__)
            return ProviderUsage("openai_gpt", self._model, None, None, None, None, image_count, False)

    async def aclose(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                await result
