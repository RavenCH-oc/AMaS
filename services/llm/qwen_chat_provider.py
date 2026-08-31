"""Shared OpenAI-compatible Qwen chat-completions transport."""

from __future__ import annotations

import inspect
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Protocol

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    PermissionDeniedError,
    RateLimitError,
)

from services.usage.models import LLMResult, ProviderUsage

from .base import LLMProvider, LLMRequest, ProviderCapabilities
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
from .qwen_payload_adapter import QwenPayloadAdapter


class ChatCompletionsResource(Protocol):
    """Minimal asynchronous chat-completions resource required by Qwen."""

    async def create(self, **kwargs: object) -> object:
        """Create one non-streaming completion."""


class AsyncOpenAIClient(Protocol):
    """Minimal async OpenAI-compatible client surface used by Qwen."""

    chat: object


class QwenChatProviderBase(LLMProvider, ABC):
    """Share Qwen transport without merging text and vision identities."""

    def __init__(
        self,
        *,
        client: AsyncOpenAIClient,
        provider_name: str,
        model: str,
        timeout_seconds: float,
        enable_thinking: bool | None,
        thinking_budget: int | None,
        max_output_tokens: int,
        max_request_output_tokens: int,
        output_override_key: str,
        capabilities: ProviderCapabilities,
        provider_logger: logging.Logger,
        payload_adapter: QwenPayloadAdapter | None = None,
    ) -> None:
        if not isinstance(provider_name, str) or not provider_name.strip():
            raise ValueError("provider_name must be a non-blank string.")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-blank string.")
        if type(timeout_seconds) not in (int, float) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if enable_thinking is not None and type(enable_thinking) is not bool:
            raise TypeError("enable_thinking must be a boolean or None.")
        if enable_thinking and (
            type(thinking_budget) is not int or thinking_budget <= 0
        ):
            raise ValueError("thinking_budget must be positive when thinking is enabled.")
        if enable_thinking is None and thinking_budget is not None:
            raise ValueError("thinking_budget must be omitted when thinking is unsupported.")
        for name, value in (
            ("max_output_tokens", max_output_tokens),
            ("max_request_output_tokens", max_request_output_tokens),
        ):
            if type(value) is not int or not 128 <= value <= 4096:
                raise ValueError(f"{name} must be between 128 and 4096.")
        if max_request_output_tokens < max_output_tokens:
            raise ValueError("max_request_output_tokens must cover the configured default.")
        if output_override_key not in {"max_tokens", "output_token_limit"}:
            raise ValueError("output_override_key is invalid.")
        if not isinstance(capabilities, ProviderCapabilities):
            raise TypeError("capabilities must be ProviderCapabilities.")

        self._client = client
        self._provider_name = provider_name.strip()
        self._model = model.strip()
        self._timeout_seconds = float(timeout_seconds)
        self._enable_thinking = enable_thinking
        self._thinking_budget = thinking_budget
        self._max_output_tokens = max_output_tokens
        self._max_request_output_tokens = max_request_output_tokens
        self._output_override_key = output_override_key
        self._capabilities = capabilities
        self._logger = provider_logger
        self._payload_adapter = payload_adapter or QwenPayloadAdapter()
        self.last_request_duration_ms = 0
        self.last_finish_reason: str | None = None

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    @property
    def request_timeout_seconds(self) -> float:
        """Expose the configured request timeout."""
        return self._timeout_seconds

    @property
    def model_name(self) -> str:
        """Return the configured model name for safe metadata logging."""
        return self._model

    @property
    def provider_name(self) -> str:
        """Return the provider's operational identity."""
        return self._provider_name

    @property
    def max_output_tokens(self) -> int:
        """Return the configured ordinary output cap."""
        return self._max_output_tokens

    async def generate_request(self, request: LLMRequest) -> LLMResult:
        """Validate modality, make one Qwen call, and return final content only."""
        self._validate_request(request)
        request_options = dict(request.model_config or {})
        output_token_limit = request_options.pop(
            self._output_override_key, self._max_output_tokens
        )
        request_timeout_seconds = request_options.pop(
            "request_timeout_seconds", self._timeout_seconds
        )
        if (
            type(output_token_limit) is not int
            or not 128 <= output_token_limit <= self._max_request_output_tokens
        ):
            raise ValueError(
                "Qwen request output limit must be between 128 and the safe maximum."
            )
        if (
            type(request_timeout_seconds) not in (int, float)
            or request_timeout_seconds <= 0
        ):
            raise ValueError("request_timeout_seconds must be positive.")
        self._validate_model_config(request_options)
        messages = self._payload_adapter.build_messages(request)
        started_at = time.monotonic()
        try:
            completion_options: dict[str, object] = {
                "model": self._model,
                "messages": messages,
                "stream": False,
                "timeout": float(request_timeout_seconds),
                "max_tokens": output_token_limit,
                **request_options,
            }
            thinking_extra_body = self._thinking_extra_body()
            if thinking_extra_body is not None:
                completion_options["extra_body"] = thinking_extra_body
            completion = await self._chat_completions().create(
                **completion_options,
            )
        except AuthenticationError as error:
            raise ProviderAuthenticationError("Qwen authentication failed.") from error
        except PermissionDeniedError as error:
            raise ProviderPermissionError("Qwen permission denied.") from error
        except RateLimitError as error:
            raise ProviderRateLimitError("Qwen rate limit reached.") from error
        except APITimeoutError as error:
            raise ProviderTimeoutError("Qwen request timed out.") from error
        except APIConnectionError as error:
            raise ProviderConnectionError("Could not connect to Qwen.") from error
        except BadRequestError as error:
            raise ProviderBadRequestError("Qwen rejected the request.") from error
        except InternalServerError as error:
            raise ProviderServerError("Qwen server error.") from error
        except APIStatusError as error:
            raise ProviderServerError("Qwen API returned an error.") from error
        except APIError as error:
            raise ProviderServerError("Qwen API request failed.") from error

        self.last_request_duration_ms = round((time.monotonic() - started_at) * 1000)
        response = self._extract_final_content(completion)
        self.last_finish_reason = self._extract_finish_reason(completion)
        self._logger.info(
            "Qwen completion finished provider=%s model=%s qwen_max_output_tokens=%d "
            "finish_reason=%s response_character_count=%d request_duration_ms=%d.",
            self._provider_name,
            self._model,
            output_token_limit,
            self.last_finish_reason,
            len(response),
            self.last_request_duration_ms,
        )
        return LLMResult(
            text=response,
            provider_name=self._provider_name,
            model_name=self._model,
            usage=self._extract_usage(completion, image_count=len(request.images)),
            finish_reason=self.last_finish_reason,
            duration_ms=self.last_request_duration_ms,
        )

    @abstractmethod
    def _validate_request(self, request: LLMRequest) -> None:
        """Validate provider-specific modality and size constraints."""

    def _chat_completions(self) -> ChatCompletionsResource:
        try:
            return self._client.chat.completions  # type: ignore[union-attr]
        except AttributeError as error:
            raise ProviderResponseSchemaError(
                "Qwen client has no chat completions API."
            ) from error

    def _thinking_extra_body(self) -> dict[str, object] | None:
        if self._enable_thinking is None:
            return None
        if not self._enable_thinking:
            return {"enable_thinking": False}
        return {
            "enable_thinking": True,
            "thinking_budget": self._thinking_budget,
        }

    @staticmethod
    def _validate_model_config(model_config: Mapping[str, object]) -> None:
        """Prevent callers from overriding fixed provider transport settings."""
        reserved_keys = {
            "model",
            "messages",
            "stream",
            "extra_body",
            "timeout",
            "max_tokens",
            "max_completion_tokens",
            "output_token_limit",
            "request_timeout_seconds",
        }
        overridden_keys = reserved_keys.intersection(model_config)
        if overridden_keys:
            key_list = ", ".join(sorted(overridden_keys))
            raise ValueError(
                f"model_config cannot override provider settings: {key_list}"
            )

    @staticmethod
    def _extract_final_content(completion: object) -> str:
        try:
            content = getattr(getattr(completion, "choices")[0], "message").content
        except (AttributeError, IndexError, TypeError) as error:
            raise ProviderResponseSchemaError(
                "Qwen returned an invalid response schema."
            ) from error
        if not isinstance(content, str) or not content.strip():
            raise EmptyProviderResponseError("Qwen returned no final response content.")
        return content

    @staticmethod
    def _extract_finish_reason(completion: object) -> str | None:
        """Read safe SDK metadata only; it never includes response content."""
        try:
            finish_reason = getattr(getattr(completion, "choices")[0], "finish_reason")
        except (AttributeError, IndexError, TypeError):
            return None
        return finish_reason if isinstance(finish_reason, str) else None

    def _extract_usage(self, completion: object, *, image_count: int) -> ProviderUsage:
        """Safely parse optional OpenAI-compatible token counters."""
        try:
            raw_usage = getattr(completion, "usage")
            if raw_usage is None:
                raise AttributeError("usage is absent")
            input_tokens = self._usage_integer(
                getattr(raw_usage, "prompt_tokens", None)
            )
            output_tokens = self._usage_integer(
                getattr(raw_usage, "completion_tokens", None)
            )
            total_tokens = self._usage_integer(
                getattr(raw_usage, "total_tokens", None)
            )
            details = getattr(raw_usage, "prompt_tokens_details", None)
            if details is None:
                details = getattr(raw_usage, "input_tokens_details", None)
            cached_input_tokens = self._usage_integer(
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
                provider_name=self._provider_name,
                model_name=self._model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                cached_input_tokens=cached_input_tokens,
                image_count=image_count,
                usage_available=True,
            )
        except (AttributeError, TypeError, ValueError) as error:
            self._logger.warning(
                "Qwen usage metadata unavailable provider=%s model=%s error_type=%s.",
                self._provider_name,
                self._model,
                type(error).__name__,
            )
            return ProviderUsage(
                provider_name=self._provider_name,
                model_name=self._model,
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
        """Close an injected async client when it exposes an async close method."""
        close = getattr(self._client, "close", None)
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                await result
