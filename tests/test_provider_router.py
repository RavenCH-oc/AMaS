"""Deterministic, network-free provider-routing tests."""

import unittest

from services.image_input import ImageInput
from services.llm.base import LLMProvider, LLMRequest, ProviderCapabilities
from services.llm.content import ImageContent, MultimodalMessage, TextContent
from services.llm.provider_router import (
    ProviderRouteReason,
    ProviderRouter,
    ProviderRouterConfigurationError,
)


class RecordingProvider(LLMProvider):
    def __init__(self, capabilities: ProviderCapabilities, response: str) -> None:
        self._capabilities = capabilities
        self.response = response
        self.requests: list[LLMRequest] = []

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    async def generate_request(self, request: LLMRequest) -> str:
        self.requests.append(request)
        return self.response


TEXT_CAPABILITIES = ProviderCapabilities(
    supports_text=True,
    supports_images=False,
    max_images_per_request=None,
    supported_image_media_types=frozenset(),
)
VISION_CAPABILITIES = ProviderCapabilities(
    supports_text=True,
    supports_images=True,
    max_images_per_request=4,
    supported_image_media_types=frozenset({"image/jpeg", "image/png", "image/webp"}),
)


def request(*, with_image: bool) -> LLMRequest:
    parts = [TextContent("current text")]
    if with_image:
        parts.append(
            ImageContent(
                ImageInput(
                    filename="image.jpg",
                    media_type="image/jpeg",
                    data=b"image-data",
                    source_message_id=1,
                    source_author_id=2,
                    source_attachment_id=3,
                )
            )
        )
    return LLMRequest(
        system_prompt="system",
        conversation_messages=(),
        user_message=MultimodalMessage(role="user", parts=tuple(parts)),
    )


class ProviderRouterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.deepseek = RecordingProvider(TEXT_CAPABILITIES, "deepseek")
        self.qwen = RecordingProvider(VISION_CAPABILITIES, "qwen")
        self.router = ProviderRouter(
            deepseek_provider=self.deepseek,
            qwen_vision_provider=self.qwen,
        )

    def test_text_only_request_selects_deepseek(self) -> None:
        result = self.router.route(request(with_image=False))

        self.assertIs(result.provider, self.deepseek)
        self.assertEqual(result.provider_name, "deepseek")
        self.assertIs(result.reason, ProviderRouteReason.TEXT_ONLY)

    def test_any_current_image_selects_qwen_without_a_second_provider(self) -> None:
        result = self.router.route(request(with_image=True))

        self.assertIs(result.provider, self.qwen)
        self.assertEqual(result.provider_name, "qwen_vision")
        self.assertIs(result.reason, ProviderRouteReason.IMAGE_PRESENT)
        self.assertEqual(self.deepseek.requests, [])

    def test_explicit_character_text_route_selects_only_constructed_character_provider(self) -> None:
        character = RecordingProvider(TEXT_CAPABILITIES, "character")
        router = ProviderRouter(
            deepseek_provider=self.deepseek,
            qwen_character_provider=character,
            qwen_vision_provider=self.qwen,
        )

        result = router.route_character_text(request(with_image=False))

        self.assertTrue(router.character_provider_available)
        self.assertIs(result.provider, character)
        self.assertEqual(result.provider_name, "qwen_character")
        self.assertIs(result.reason, ProviderRouteReason.CHARACTER_TEXT_MODE)

    def test_character_route_never_accepts_images(self) -> None:
        character = RecordingProvider(TEXT_CAPABILITIES, "character")
        router = ProviderRouter(
            deepseek_provider=self.deepseek,
            qwen_character_provider=character,
            qwen_vision_provider=self.qwen,
        )

        with self.assertRaises(ProviderRouterConfigurationError):
            router.route_character_text(request(with_image=True))

    def test_missing_character_provider_is_not_a_normal_route(self) -> None:
        self.assertFalse(self.router.character_provider_available)

        with self.assertRaises(ProviderRouterConfigurationError):
            self.router.route_character_text(request(with_image=False))


if __name__ == "__main__":
    unittest.main()
