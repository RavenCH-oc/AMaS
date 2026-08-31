"""Tests for request-only reply/current image merging without persistent storage."""

import unittest

from services.image_context import (
    CURRENT_IMAGE_SOURCE_LABEL,
    merge_reply_and_current_images,
    reply_image_source_label,
)
from services.image_input import ImageInput


def image(*, attachment_id: int, message_id: int, author_id: int) -> ImageInput:
    return ImageInput(
        filename="ignored.jpg",
        media_type="image/jpeg",
        data=b"\xff\xd8\xffimage",
        source_message_id=message_id,
        source_author_id=author_id,
        source_attachment_id=attachment_id,
    )


class ImageContextTests(unittest.TestCase):
    def test_reply_images_precede_current_images_and_each_group_preserves_order(self) -> None:
        result = merge_reply_and_current_images(
            (image(attachment_id=1, message_id=10, author_id=200), image(attachment_id=2, message_id=10, author_id=200)),
            (image(attachment_id=3, message_id=20, author_id=100),),
        )

        self.assertEqual(
            [item.source_attachment_id for item in result.images], [1, 2, 3]
        )
        self.assertEqual(result.duplicate_attachments_removed, 0)
        self.assertEqual(
            reply_image_source_label(result.reply_images),
            "以下圖片來自使用者正在回覆的 Discord 訊息。原作者 User ID：200。",
        )
        self.assertEqual(CURRENT_IMAGE_SOURCE_LABEL, "以下圖片由目前使用者在本次訊息中上傳。")

    def test_only_same_attachment_identity_is_removed(self) -> None:
        result = merge_reply_and_current_images(
            (image(attachment_id=1, message_id=10, author_id=200),),
            (
                image(attachment_id=1, message_id=10, author_id=200),
                image(attachment_id=2, message_id=20, author_id=100),
            ),
        )

        self.assertEqual(
            [item.source_attachment_id for item in result.images], [1, 2]
        )
        self.assertEqual(result.duplicate_attachments_removed, 1)


if __name__ == "__main__":
    unittest.main()
