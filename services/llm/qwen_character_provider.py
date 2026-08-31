"""Isolated text-only adapter for the opt-in Qwen Character model."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import replace
from urllib.parse import urlparse

from openai import AsyncOpenAI

from services.config_loader import (
    QWEN_CHARACTER_DEFAULT_TEMPERATURE,
    QwenCharacterSettings,
)
from services.tools.models import ToolChoicePolicy
from services.usage.models import LLMResult

from .base import LLMRequest, ProviderCapabilities, UnsupportedModalityError
from .qwen_chat_provider import AsyncOpenAIClient, QwenChatProviderBase
from .qwen_errors import QwenConfigurationError
from .qwen_payload_adapter import QwenPayloadAdapter


logger = logging.getLogger(__name__)


class QwenCharacterProvider(QwenChatProviderBase):
    """Generate text with ``qwen-plus-character`` without altering normal routes."""

    _provider_name = "qwen_character"
    _logger = logger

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
        client: AsyncOpenAIClient,
        model: str,
        temperature: float = QWEN_CHARACTER_DEFAULT_TEMPERATURE,
        timeout_seconds: float,
        max_output_tokens: int,
        payload_adapter: QwenPayloadAdapter | None = None,
    ) -> None:
        if type(temperature) not in (int, float) or not 0 <= temperature < 2:
            raise ValueError(
                "temperature must be a finite number greater than or equal to 0 "
                "and less than 2."
            )
        super().__init__(
            client=client,
            provider_name="qwen_character",
            model=model,
            timeout_seconds=timeout_seconds,
            enable_thinking=None,
            thinking_budget=None,
            max_output_tokens=max_output_tokens,
            max_request_output_tokens=max_output_tokens,
            output_override_key="max_tokens",
            capabilities=self._CAPABILITIES,
            provider_logger=logger,
            payload_adapter=payload_adapter,
        )
        self._temperature = float(temperature)

    @property
    def temperature(self) -> float:
        """Return the configured Character sampling temperature."""
        return self._temperature

    @classmethod
    def from_environment(
        cls,
        settings: QwenCharacterSettings,
        *,
        environment: Mapping[str, str] | None = None,
        client_factory: Callable[..., AsyncOpenAIClient] = AsyncOpenAI,
    ) -> "QwenCharacterProvider":
        """Reuse the existing DashScope credential and OpenAI-compatible endpoint."""
        source = environment if environment is not None else os.environ
        api_key = source.get("DASHSCOPE_API_KEY")
        base_url = source.get("QWEN_BASE_URL")
        if not api_key:
            raise QwenConfigurationError("DASHSCOPE_API_KEY is not set.")
        if not base_url:
            raise QwenConfigurationError("QWEN_BASE_URL is not set.")
        parsed_base_url = urlparse(base_url)
        if parsed_base_url.scheme != "https" or not parsed_base_url.netloc:
            raise QwenConfigurationError("QWEN_BASE_URL must be an HTTPS URL.")

        client = client_factory(
            api_key=api_key,
            base_url=base_url,
            max_retries=settings.max_retries,
        )
        return cls(
            client=client,
            model=settings.model,
            temperature=settings.temperature,
            timeout_seconds=settings.timeout_seconds,
            max_output_tokens=settings.max_output_tokens,
        )

    async def generate_request(self, request: LLMRequest) -> LLMResult:
        """Pin Character sampling without changing shared Qwen transport defaults."""
        request_options = dict(request.model_config or {})
        caller_sampling_options = {"temperature", "top_p"}.intersection(
            request_options
        )
        if caller_sampling_options:
            key_list = ", ".join(sorted(caller_sampling_options))
            raise ValueError(
                "model_config cannot override Character sampling settings: "
                f"{key_list}"
            )
        request_options["temperature"] = self._temperature
        return await super().generate_request(
            replace(request, model_config=request_options)
        )

    def _validate_request(self, request: LLMRequest) -> None:
        if request.images:
            raise UnsupportedModalityError(
                "QwenCharacterProvider does not support image input."
            )
        if (
            request.tools
            or request.tool_results
            or request.tool_choice_policy is not ToolChoicePolicy.NONE
        ):
            raise UnsupportedModalityError(
                "QwenCharacterProvider does not support tool requests."
            )

    @staticmethod
    def _validate_model_config(model_config: Mapping[str, object]) -> None:
        QwenChatProviderBase._validate_model_config(model_config)
        forbidden_keys = {"tools", "tool_choice", "parallel_tool_calls"}
        overridden_keys = forbidden_keys.intersection(model_config)
        if overridden_keys:
            key_list = ", ".join(sorted(overridden_keys))
            raise ValueError(
                "model_config cannot request unsupported Character tools: "
                f"{key_list}"
            )
