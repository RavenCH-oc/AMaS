"""Network-free multimodal provider used only by automated tests."""

from .base import (
    LLMProvider,
    LLMRequest,
    ProviderCapabilities,
    TooManyImagesForProviderError,
    UnsupportedImageMediaTypeError,
)
from services.usage.models import LLMResult, ProviderUsage


class MockMultimodalLLMProvider(LLMProvider):
    """Validate provider-neutral image inputs without analysing or logging bytes."""

    _CAPABILITIES = ProviderCapabilities(
        supports_text=True,
        supports_images=True,
        max_images_per_request=4,
        supported_image_media_types=frozenset(
            {"image/jpeg", "image/png", "image/webp"}
        ),
        supports_streaming=False,
        supports_tools=False,
    )

    def __init__(self) -> None:
        self.last_request: LLMRequest | None = None

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._CAPABILITIES

    async def generate_request(self, request: LLMRequest) -> LLMResult:
        """Record one test request after deterministic metadata validation only."""
        images = request.images
        if len(images) > self._CAPABILITIES.max_images_per_request:
            raise TooManyImagesForProviderError("Mock multimodal image limit exceeded.")
        for image in images:
            if image.media_type not in self._CAPABILITIES.supported_image_media_types:
                raise UnsupportedImageMediaTypeError(
                    "Mock multimodal provider does not support this image media type."
                )
            if not image.data:
                raise ValueError("ImageInput data must not be empty.")

        self.last_request = request
        text = (
            "Mock multimodal text response"
            if not images
            else f"Mock multimodal response: received {len(images)} image(s)."
        )
        usage = ProviderUsage(
            provider_name="mock_multimodal",
            model_name="mock-multimodal",
            input_tokens=1,
            output_tokens=1,
            total_tokens=2,
            cached_input_tokens=None,
            image_count=len(images),
            usage_available=True,
        )
        return LLMResult(
            text=text,
            provider_name="mock_multimodal",
            model_name="mock-multimodal",
            usage=usage,
            finish_reason="stop",
            duration_ms=0,
        )
