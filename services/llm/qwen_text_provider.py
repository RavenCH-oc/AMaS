"""Independent text-only Qwen provider contract."""

import logging
import os
from collections.abc import Callable, Mapping
from urllib.parse import urlparse

from openai import AsyncOpenAI

from services.config_loader import QwenTextSettings

from .base import (
    LLMRequest,
    ProviderCapabilities,
    UnsupportedModalityError,
)
from .qwen_chat_provider import AsyncOpenAIClient, QwenChatProviderBase
from .qwen_errors import QwenConfigurationError
from .qwen_payload_adapter import QwenPayloadAdapter


logger = logging.getLogger(__name__)


class QwenTextProvider(QwenChatProviderBase):
    """Generate text-only responses under the distinct ``qwen_text`` identity."""

    _provider_name = "qwen_text"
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
        timeout_seconds: float,
        enable_thinking: bool,
        max_output_tokens: int,
        payload_adapter: QwenPayloadAdapter | None = None,
    ) -> None:
        if enable_thinking is not False:
            raise ValueError("Qwen text thinking must remain disabled in MM1.")
        super().__init__(
            client=client,
            provider_name="qwen_text",
            model=model,
            timeout_seconds=timeout_seconds,
            enable_thinking=False,
            thinking_budget=None,
            max_output_tokens=max_output_tokens,
            max_request_output_tokens=max_output_tokens,
            output_override_key="max_tokens",
            capabilities=self._CAPABILITIES,
            provider_logger=logger,
            payload_adapter=payload_adapter,
        )

    @classmethod
    def from_environment(
        cls,
        settings: QwenTextSettings,
        *,
        environment: Mapping[str, str] | None = None,
        client_factory: Callable[..., AsyncOpenAIClient] = AsyncOpenAI,
    ) -> "QwenTextProvider":
        """Use the existing DashScope secret/endpoint contract without duplication."""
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
            timeout_seconds=settings.timeout_seconds,
            enable_thinking=settings.enable_thinking,
            max_output_tokens=settings.max_output_tokens,
        )

    def _validate_request(self, request: LLMRequest) -> None:
        if request.images:
            raise UnsupportedModalityError(
                "QwenTextProvider does not support image input."
            )
