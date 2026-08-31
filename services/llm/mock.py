"""Local text-only mock implementation of the LLM provider interface."""

from services.usage.models import LLMResult, ProviderUsage

from .base import LLMProvider, LLMRequest, ProviderCapabilities, UnsupportedModalityError


class MockLLMProvider(LLMProvider):
    """Return a fixed response without contacting an external service."""

    _CAPABILITIES = ProviderCapabilities(
        supports_text=True,
        supports_images=False,
        max_images_per_request=None,
        supported_image_media_types=frozenset(),
        supports_streaming=False,
        supports_tools=False,
    )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._CAPABILITIES

    async def generate_request(self, request: LLMRequest) -> LLMResult:
        if request.images:
            raise UnsupportedModalityError("MockLLMProvider does not support images.")
        usage = ProviderUsage(
            provider_name="mock",
            model_name="mock-text",
            input_tokens=1,
            output_tokens=1,
            total_tokens=2,
            cached_input_tokens=None,
            image_count=0,
            usage_available=True,
        )
        return LLMResult(
            text="這是一個 Mock LLM 回應。",
            provider_name="mock",
            model_name="mock-text",
            usage=usage,
            finish_reason="stop",
            duration_ms=0,
        )
