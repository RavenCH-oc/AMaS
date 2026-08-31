"""Tests for one-shot trusted Reply attachment reloads without Discord network calls."""

import unittest
from types import SimpleNamespace

from handlers.reply_attachment_loader import ReplyAttachmentLoader
from services.config_loader import ImageSettings
from services.image_attachment_service import ImageAttachmentService
from services.transient_context import ReplyAuthorType, ReplyContext


class FakeAttachment:
    def __init__(self, *, attachment_id: int = 1, data: bytes = b"\xff\xd8\xffreply") -> None:
        self.id = attachment_id
        self.filename = "private-name.jpg"
        self.content_type = "image/jpeg"
        self.size = len(data)
        self.width = 10
        self.height = 10
        self.url = "https://cdn.discordapp.com/attachments/50/reply.jpg"
        self._data = data
        self.read_calls = 0

    async def read(self) -> bytes:
        self.read_calls += 1
        return self._data


def image_service() -> ImageAttachmentService:
    return ImageAttachmentService(
        ImageSettings(
            enabled=True,
            max_images_per_message=4,
            max_image_bytes=100,
            max_total_image_bytes=200,
            download_timeout_seconds=1,
            allowed_media_types=frozenset({"image/jpeg", "image/png", "image/webp"}),
        )
    )


class ReplyAttachmentLoaderTests(unittest.IsolatedAsyncioTestCase):
    async def test_loads_validated_images_into_immutable_request_context_only(self) -> None:
        attachment = FakeAttachment(attachment_id=10)
        referenced_message = SimpleNamespace(
            id=50,
            author=SimpleNamespace(id=200),
            attachments=(attachment,),
        )
        reply_context = ReplyContext(
            message_id=50,
            author_id=200,
            content="reply text",
            author_type=ReplyAuthorType.HUMAN,
        )

        result = await ReplyAttachmentLoader(image_service()).load(
            referenced_message, reply_context
        )

        self.assertFalse(result.failed)
        self.assertTrue(result.had_attachments)
        assert result.attachment_context is not None
        self.assertEqual(result.attachment_context.source_message_id, 50)
        self.assertEqual(result.attachment_context.source_author_id, 200)
        self.assertEqual(result.attachment_context.images[0].source_attachment_id, 10)
        self.assertEqual(
            result.attachment_context.images[0].source_url,
            "https://cdn.discordapp.com/attachments/50/reply.jpg",
        )
        self.assertFalse(hasattr(result.attachment_context, "message"))
        self.assertFalse(hasattr(result.attachment_context, "attachment"))
        self.assertEqual(attachment.read_calls, 1)

    async def test_missing_context_or_attachments_never_downloads(self) -> None:
        attachment = FakeAttachment()
        referenced_message = SimpleNamespace(
            id=50,
            author=SimpleNamespace(id=200),
            attachments=(attachment,),
        )
        loader = ReplyAttachmentLoader(image_service())

        result = await loader.load(referenced_message, None)

        self.assertIsNone(result.attachment_context)
        self.assertEqual(attachment.read_calls, 0)


if __name__ == "__main__":
    unittest.main()
