"""Tests for immutable, provider-neutral multimodal request data."""

from dataclasses import FrozenInstanceError
import unittest

from services.image_input import ImageInput
from services.llm.base import ConversationMessage, InvalidMultimodalRequestError, LLMRequest
from services.llm.content import ImageContent, ImageDetail, MultimodalMessage, TextContent


def image(
    *, attachment_id: int = 1, media_type: str = "image/jpeg", data: bytes = b"image"
) -> ImageInput:
    return ImageInput(
        filename="photo.jpg",
        media_type=media_type,
        data=data,
        source_message_id=100,
        source_author_id=200,
        source_attachment_id=attachment_id,
    )


class MultimodalContentTests(unittest.TestCase):
    def test_text_content_requires_non_blank_text_and_is_immutable(self) -> None:
        text = TextContent("hello")
        self.assertEqual(text.text, "hello")
        with self.assertRaises(ValueError):
            TextContent("   ")
        with self.assertRaises(FrozenInstanceError):
            text.text = "changed"  # type: ignore[misc]

    def test_image_content_holds_an_image_input_without_provider_payload_data(self) -> None:
        image_input = image()
        part = ImageContent(image_input, detail=ImageDetail.HIGH)

        self.assertEqual(part.image.source_attachment_id, 1)
        self.assertIs(part.detail, ImageDetail.HIGH)
        self.assertFalse(hasattr(part, "image_url"))
        with self.assertRaises(FrozenInstanceError):
            part.detail = ImageDetail.LOW  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            image_input.data = b"changed"  # type: ignore[misc]

    def test_user_message_keeps_text_then_image_order_and_allows_image_only(self) -> None:
        message = MultimodalMessage(
            role="user",
            parts=(
                TextContent("請比較這些圖片"),
                ImageContent(image(attachment_id=1)),
                ImageContent(image(attachment_id=2, media_type="image/png")),
            ),
            author_id=200,
            author_display_name="ExampleUser",
        )
        image_only = MultimodalMessage(
            role="user", parts=(ImageContent(image()),)
        )

        self.assertEqual(
            [type(part).__name__ for part in message.parts],
            ["TextContent", "ImageContent", "ImageContent"],
        )
        self.assertEqual(
            [part.image.source_attachment_id for part in message.parts[1:]], [1, 2]
        )
        self.assertEqual(len(image_only.parts), 1)

        image_only_request = LLMRequest(
            system_prompt=None,
            conversation_messages=(),
            user_message=image_only,
        )
        self.assertEqual(image_only_request.user_text, "")
        self.assertEqual(len(image_only_request.images), 1)

    def test_invalid_message_roles_parts_and_duplicate_images_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MultimodalMessage(role="tool", parts=(TextContent("x"),))
        with self.assertRaises(ValueError):
            MultimodalMessage(role="user", parts=())
        with self.assertRaises(ValueError):
            MultimodalMessage(role="assistant", parts=(ImageContent(image()),))
        duplicate = image()
        with self.assertRaises(ValueError):
            MultimodalMessage(
                role="user",
                parts=(ImageContent(duplicate), ImageContent(duplicate)),
            )

    def test_llm_request_keeps_current_user_turn_once_and_freezes_model_config(self) -> None:
        original_config = {"temperature": 0.1}
        request = LLMRequest(
            system_prompt="system",
            conversation_messages=(ConversationMessage(role="assistant", content="prior"),),
            user_message=MultimodalMessage(
                role="user",
                parts=(TextContent("current"), ImageContent(image())),
            ),
            model_config=original_config,
        )
        original_config["temperature"] = 0.9

        self.assertEqual(request.user_text, "current")
        self.assertEqual(len(request.images), 1)
        self.assertEqual(request.images[0].source_attachment_id, 1)
        self.assertEqual(request.model_config["temperature"], 0.1)
        self.assertNotIn("api_key", request.model_config)
        with self.assertRaises(TypeError):
            request.model_config["temperature"] = 0.2  # type: ignore[index]

    def test_invalid_user_turn_and_credentials_are_rejected(self) -> None:
        with self.assertRaises(InvalidMultimodalRequestError):
            LLMRequest(
                system_prompt=None,
                conversation_messages=(),
                user_message=MultimodalMessage(
                    role="assistant", parts=(TextContent("not a user turn"),)
                ),
            )
        with self.assertRaises(InvalidMultimodalRequestError):
            LLMRequest(
                system_prompt=None,
                conversation_messages=(),
                user_message=MultimodalMessage(role="user", parts=(TextContent("x"),)),
                model_config={"api_key": "must-not-be-here"},
            )


if __name__ == "__main__":
    unittest.main()
