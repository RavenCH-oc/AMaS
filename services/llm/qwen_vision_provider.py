"""Alibaba Cloud Model Studio Qwen vision provider."""

import logging
import os
from collections.abc import Callable, Mapping
from urllib.parse import urlparse

from openai import AsyncOpenAI

from services.config_loader import QwenVisionSettings

from .base import (
    LLMRequest,
    ProviderCapabilities,
    TooManyImagesForProviderError,
    UnsupportedImageMediaTypeError,
)
from .qwen_chat_provider import AsyncOpenAIClient, QwenChatProviderBase
from .qwen_errors import (
    QwenConfigurationError,
    QwenImageTooLargeError,
    QwenTotalImageSizeExceededError,
)
from .qwen_payload_adapter import QWEN_SUPPORTED_IMAGE_MEDIA_TYPES, QwenPayloadAdapter


logger = logging.getLogger(__name__)


# The image-research extractor has its own validated 128-1200 output budget.
# Keep ordinary Qwen answers on the vision provider's configured default.
_MAX_INTERNAL_OUTPUT_TOKEN_LIMIT = 1200


class QwenVisionProvider(QwenChatProviderBase):
    """Generate final Qwen responses while preserving vision-specific constraints."""

    # Retain the legacy parser characterization seam used without ``__init__``.
    _provider_name = "qwen_vision"
    _logger = logger

    def __init__(
        self,
        *,
        client: AsyncOpenAIClient,
        model: str,
        timeout_seconds: float,
        enable_thinking: bool,
        thinking_budget: int,
        max_output_tokens: int,
        max_images_per_request: int,
        max_raw_image_bytes: int,
        max_total_raw_image_bytes: int,
        payload_adapter: QwenPayloadAdapter | None = None,
    ) -> None:
        integer_limits = (
            thinking_budget,
            max_images_per_request,
            max_raw_image_bytes,
            max_total_raw_image_bytes,
        )
        if any(type(value) is not int or value <= 0 for value in integer_limits):
            raise ValueError("Qwen integer limits must be positive integers.")
        if max_total_raw_image_bytes < max_raw_image_bytes:
            raise ValueError("max_total_raw_image_bytes must cover one raw image.")

        self._max_raw_image_bytes = max_raw_image_bytes
        self._max_total_raw_image_bytes = max_total_raw_image_bytes
        super().__init__(
            client=client,
            provider_name="qwen_vision",
            model=model,
            timeout_seconds=timeout_seconds,
            enable_thinking=enable_thinking,
            thinking_budget=thinking_budget,
            max_output_tokens=max_output_tokens,
            max_request_output_tokens=max(
                max_output_tokens, _MAX_INTERNAL_OUTPUT_TOKEN_LIMIT
            ),
            output_override_key="output_token_limit",
            capabilities=ProviderCapabilities(
                supports_text=True,
                supports_images=True,
                max_images_per_request=max_images_per_request,
                supported_image_media_types=QWEN_SUPPORTED_IMAGE_MEDIA_TYPES,
                supports_streaming=False,
                supports_tools=False,
            ),
            provider_logger=logger,
            payload_adapter=payload_adapter,
        )

    @classmethod
    def from_environment(
        cls,
        settings: QwenVisionSettings,
        *,
        model: str | None = None,
        environment: Mapping[str, str] | None = None,
        client_factory: Callable[..., AsyncOpenAIClient] = AsyncOpenAI,
    ) -> "QwenVisionProvider":
        """Build one production provider without reading secrets at import time."""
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
            model=model if model is not None else settings.model,
            timeout_seconds=settings.timeout_seconds,
            enable_thinking=settings.enable_thinking,
            thinking_budget=settings.thinking_budget,
            max_output_tokens=settings.max_output_tokens,
            max_images_per_request=settings.max_images_per_request,
            max_raw_image_bytes=settings.max_raw_image_bytes,
            max_total_raw_image_bytes=settings.max_total_raw_image_bytes,
        )

    def _validate_request(self, request: LLMRequest) -> None:
        """Preserve the existing MIME, image-count, and byte-limit validation."""
        images = request.images
        max_images = self.capabilities.max_images_per_request
        assert max_images is not None
        if len(images) > max_images:
            raise TooManyImagesForProviderError("Qwen image count limit exceeded.")
        total_raw_bytes = 0
        for image in images:
            if image.media_type not in self.capabilities.supported_image_media_types:
                raise UnsupportedImageMediaTypeError(
                    "Qwen does not support this image media type."
                )
            if len(image.data) > self._max_raw_image_bytes:
                raise QwenImageTooLargeError("Qwen raw image size limit exceeded.")
            total_raw_bytes += len(image.data)
            if total_raw_bytes > self._max_total_raw_image_bytes:
                raise QwenTotalImageSizeExceededError(
                    "Qwen total raw image size limit exceeded."
                )

    # Preserve the existing private characterization seam used by older tests/tools.
    def _validate_images(self, request: LLMRequest) -> None:
        self._validate_request(request)
