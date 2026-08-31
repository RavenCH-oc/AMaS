"""Tests for the network-free mock multimodal provider."""

import unittest

from services.image_input import ImageInput
from services.llm.base import (
    LLMRequest,
    TooManyImagesForProviderError,
    UnsupportedImageMediaTypeError,
)
from services.llm.content import ImageContent, MultimodalMessage, TextContent
from services.llm.mock import MockLLMProvider
from services.llm.mock_multimodal import MockMultimodalLLMProvider


def image(*, attachment_id: int, media_type: str = "image/jpeg") -> ImageInput:
    return ImageInput(
        filename="image.jpg",
        media_type=media_type,
        data=b"image-data",
        source_message_id=10,
        source_author_id=20,
        source_attachment_id=attachment_id,
    )


def request(*images: ImageInput) -> LLMRequest:
    return LLMRequest(
        system_prompt="system",
        conversation_messages=(),
        user_message=MultimodalMessage(
            role="user",
            parts=(TextContent("current"), *(ImageContent(item) for item in images)),
        ),
    )


class MockMultimodalProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_capabilities_are_static_and_do_not_contain_secrets(self) -> None:
        text_only = MockLLMProvider().capabilities
        multimodal = MockMultimodalLLMProvider().capabilities

        self.assertTrue(text_only.supports_text)
        self.assertFalse(text_only.supports_images)
        self.assertTrue(multimodal.supports_images)
        self.assertEqual(multimodal.max_images_per_request, 4)
        self.assertEqual(
            multimodal.supported_image_media_types,
            frozenset({"image/jpeg", "image/png", "image/webp"}),
        )
        self.assertNotIn("key", repr(multimodal).casefold())

    async def test_text_and_image_requests_return_deterministic_responses(self) -> None:
        provider = MockMultimodalLLMProvider()

        self.assertEqual(
            (await provider.generate_request(request())).text,
            "Mock multimodal text response",
        )
        self.assertEqual(
            (await provider.generate_request(request(image(attachment_id=1)))).text,
            "Mock multimodal response: received 1 image(s).",
        )
        multi_request = request(image(attachment_id=1), image(attachment_id=2))
        self.assertEqual(
            (await provider.generate_request(multi_request)).text,
            "Mock multimodal response: received 2 image(s).",
        )
        self.assertIs(provider.last_request, multi_request)
        self.assertEqual(
            [part.source_attachment_id for part in provider.last_request.images],
            [1, 2],
        )

    async def test_unsupported_type_and_too_many_images_are_rejected_without_recording(self) -> None:
        provider = MockMultimodalLLMProvider()
        with self.assertRaises(UnsupportedImageMediaTypeError):
            await provider.generate_request(request(image(attachment_id=1, media_type="image/gif")))
        self.assertIsNone(provider.last_request)

        with self.assertRaises(TooManyImagesForProviderError):
            await provider.generate_request(
                request(*(image(attachment_id=index) for index in range(1, 6)))
            )
        self.assertIsNone(provider.last_request)

    async def test_provider_does_not_log_image_bytes(self) -> None:
        provider = MockMultimodalLLMProvider()
        image_with_private_bytes = ImageInput(
            filename="image.jpg",
            media_type="image/jpeg",
            data=b"image-bytes-must-not-be-logged",
            source_message_id=10,
            source_author_id=20,
            source_attachment_id=1,
        )

        with self.assertNoLogs("services.llm.mock_multimodal", level="INFO"):
            await provider.generate_request(request(image_with_private_bytes))


if __name__ == "__main__":
    unittest.main()
