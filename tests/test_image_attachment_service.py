"""Tests for bounded RAM-only Discord image attachment intake."""

import asyncio
import struct
import unittest
import zlib
from types import SimpleNamespace

from services.config_loader import ImageSettings
from services.image_attachment_service import (
    ImageAttachmentService,
    ImageDownloadError,
    ImageFileTooLargeError,
    ImageLimitExceededError,
    ImageMediaTypeMismatchError,
    ImageTotalSizeExceededError,
    UnsupportedImageMediaTypeError,
)


JPEG_BYTES = b"\xff\xd8\xffjpeg-data"
PNG_BYTES = b"\x89PNG\r\n\x1a\nimage-data"
WEBP_BYTES = b"RIFF\x00\x00\x00\x00WEBPimage-data"


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    checksum = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", checksum)


def valid_png_with_multiple_idat_chunks() -> bytes:
    compressed = zlib.compress(b"\x00\x00\x00\x00")
    split_at = max(1, len(compressed) // 2)
    return b"".join(
        (
            b"\x89PNG\r\n\x1a\n",
            _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)),
            _png_chunk(b"IDAT", compressed[:split_at]),
            _png_chunk(b"IDAT", compressed[split_at:]),
            _png_chunk(b"IEND", b""),
        )
    )


class FakeAttachment:
    def __init__(
        self,
        *,
        attachment_id: int = 1,
        filename: str = "photo.jpg",
        content_type: str | None = "image/jpeg",
        data: bytes = JPEG_BYTES,
        size: int | None = None,
        width: int | None = 640,
        height: int | None = 480,
        error: Exception | None = None,
        delay_seconds: float = 0,
        url: str | None = "https://cdn.discordapp.com/attachments/1/photo.jpg",
    ) -> None:
        self.id = attachment_id
        self.filename = filename
        self.content_type = content_type
        self.data = data
        self.size = len(data) if size is None else size
        self.width = width
        self.height = height
        self.error = error
        self.delay_seconds = delay_seconds
        self.url = url
        self.read_calls = 0

    async def read(self) -> bytes:
        self.read_calls += 1
        if self.delay_seconds:
            await asyncio.sleep(self.delay_seconds)
        if self.error is not None:
            raise self.error
        return self.data


class FakeMessage:
    def __init__(self, attachments: tuple[FakeAttachment, ...]) -> None:
        self.id = 50
        self.author = SimpleNamespace(id=100)
        self.attachments = attachments


def settings(**overrides: object) -> ImageSettings:
    values: dict[str, object] = {
        "enabled": True,
        "max_images_per_message": 4,
        "max_image_bytes": 100,
        "max_total_image_bytes": 200,
        "download_timeout_seconds": 0.05,
        "allowed_media_types": frozenset({"image/jpeg", "image/png", "image/webp"}),
    }
    values.update(overrides)
    return ImageSettings(**values)  # type: ignore[arg-type]


class ImageAttachmentServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_downloads_valid_images_as_provider_neutral_ram_only_inputs(self) -> None:
        first = FakeAttachment(
            attachment_id=1,
            filename="folders\\red photo.jpg",
            content_type="Image/JPEG; charset=binary",
            data=JPEG_BYTES,
        )
        second = FakeAttachment(
            attachment_id=2,
            filename="blue.png",
            content_type="image/png",
            data=PNG_BYTES,
            width=None,
            height=None,
        )

        images = await ImageAttachmentService(settings()).extract_from_message(
            FakeMessage((first, second))
        )

        self.assertEqual(len(images), 2)
        self.assertEqual(images[0].filename, "red_photo.jpg")
        self.assertEqual(images[0].media_type, "image/jpeg")
        self.assertEqual(images[0].data, JPEG_BYTES)
        self.assertEqual(images[0].source_message_id, 50)
        self.assertEqual(images[0].source_author_id, 100)
        self.assertEqual(images[0].source_attachment_id, 1)
        self.assertEqual(
            images[0].source_url,
            "https://cdn.discordapp.com/attachments/1/photo.jpg",
        )
        self.assertEqual(images[1].media_type, "image/png")
        self.assertIsNone(images[1].width)
        self.assertIsNone(images[1].height)

    async def test_missing_attachment_url_keeps_bytes_but_has_no_reverse_search_source_url(self) -> None:
        attachment = FakeAttachment(url=None)

        images = await ImageAttachmentService(settings()).extract_from_message(
            FakeMessage((attachment,))
        )

        self.assertEqual(len(images), 1)
        self.assertIsNone(images[0].source_url)

    async def test_valid_webp_signature_is_accepted(self) -> None:
        attachment = FakeAttachment(
            content_type="image/webp", filename="photo.webp", data=WEBP_BYTES
        )

        images = await ImageAttachmentService(settings()).extract_from_message(
            FakeMessage((attachment,))
        )

        self.assertEqual(images[0].media_type, "image/webp")

    async def test_missing_or_generic_content_type_uses_supported_extension_and_signature(self) -> None:
        png = valid_png_with_multiple_idat_chunks()
        for content_type in (None, "", "application/octet-stream"):
            with self.subTest(content_type=content_type):
                attachment = FakeAttachment(
                    filename="sample.png",
                    content_type=content_type,
                    data=png,
                )

                images = await ImageAttachmentService(settings()).extract_from_message(
                    FakeMessage((attachment,))
                )

                self.assertEqual(images[0].media_type, "image/png")
                self.assertEqual(attachment.read_calls, 1)

    async def test_unsupported_concrete_content_type_is_rejected_before_download(self) -> None:
        for content_type in ("image/gif", "image/svg+xml", "application/pdf"):
            with self.subTest(content_type=content_type):
                attachment = FakeAttachment(content_type=content_type)
                with self.assertRaises(UnsupportedImageMediaTypeError):
                    await ImageAttachmentService(settings()).extract_from_message(
                        FakeMessage((attachment,))
                    )
                self.assertEqual(attachment.read_calls, 0)

    async def test_supported_concrete_declared_mime_mismatch_is_accepted_when_filename_matches_signature(self) -> None:
        for declared_media_type in ("image/webp", "image/jpeg"):
            with self.subTest(declared_media_type=declared_media_type):
                attachment = FakeAttachment(
                    filename="sample.png",
                    content_type=declared_media_type,
                    data=valid_png_with_multiple_idat_chunks(),
                )

                with self.assertLogs(
                    "services.image_attachment_service", level="INFO"
                ) as captured:
                    images = await ImageAttachmentService(settings()).extract_from_message(
                        FakeMessage((attachment,))
                    )

                output = "\n".join(captured.output)
                self.assertEqual(images[0].media_type, "image/png")
                self.assertIn(f"declared_media_type={declared_media_type}", output)
                self.assertIn("filename_media_type=image/png", output)
                self.assertIn("signature_media_type=image/png", output)
                self.assertIn("decision=accepted_declared_mime_mismatch", output)
                self.assertNotIn(attachment.filename, output)
                self.assertNotIn(attachment.data.hex(), output)

    async def test_other_supported_concrete_declared_mime_mismatch_is_canonicalized_to_signature(self) -> None:
        attachment = FakeAttachment(
            filename="sample.webp",
            content_type="image/png",
            data=WEBP_BYTES,
        )

        images = await ImageAttachmentService(settings()).extract_from_message(
            FakeMessage((attachment,))
        )

        self.assertEqual(images[0].media_type, "image/webp")

    async def test_concrete_declared_type_conflict_without_filename_corroboration_remains_fail_closed(self) -> None:
        attachment = FakeAttachment(
            filename="misnamed.jpg",
            content_type="image/webp",
            data=valid_png_with_multiple_idat_chunks(),
        )

        with self.assertLogs(
            "services.image_attachment_service", level="INFO"
        ) as captured:
            with self.assertRaises(ImageMediaTypeMismatchError):
                await ImageAttachmentService(settings()).extract_from_message(
                    FakeMessage((attachment,))
                )

        output = "\n".join(captured.output)
        self.assertIn("declared_media_type=image/webp", output)
        self.assertIn("filename_media_type=image/jpeg", output)
        self.assertIn("signature_media_type=image/png", output)
        self.assertIn("rejection_category=declared_signature_mismatch", output)

    async def test_concrete_type_and_signature_remain_authoritative_over_filename(self) -> None:
        attachment = FakeAttachment(
            filename="misnamed.jpg",
            content_type="image/png",
            data=valid_png_with_multiple_idat_chunks(),
        )

        images = await ImageAttachmentService(settings()).extract_from_message(
            FakeMessage((attachment,))
        )

        self.assertEqual(images[0].media_type, "image/png")

    async def test_valid_png_with_multiple_legal_idat_chunks_is_accepted(self) -> None:
        png = valid_png_with_multiple_idat_chunks()
        self.assertGreater(png.count(b"IDAT"), 1)
        attachment = FakeAttachment(
            filename="sample.png",
            content_type="image/png",
            data=png,
        )

        images = await ImageAttachmentService(settings()).extract_from_message(
            FakeMessage((attachment,))
        )

        self.assertEqual(images[0].data, png)
        self.assertEqual(images[0].media_type, "image/png")

    async def test_malformed_and_oversized_png_remain_rejected(self) -> None:
        malformed = FakeAttachment(
            filename="sample.png",
            content_type="image/png",
            data=b"not-a-png",
        )
        with self.assertRaises(ImageMediaTypeMismatchError):
            await ImageAttachmentService(settings()).extract_from_message(
                FakeMessage((malformed,))
            )

        png = valid_png_with_multiple_idat_chunks()
        oversized = FakeAttachment(
            filename="sample.png",
            content_type="image/png",
            data=png,
            size=len(png),
        )
        with self.assertRaises(ImageFileTooLargeError):
            await ImageAttachmentService(
                settings(max_image_bytes=len(png) - 1)
            ).extract_from_message(FakeMessage((oversized,)))
        self.assertEqual(oversized.read_calls, 0)

    async def test_metadata_count_and_size_limits_fail_before_download(self) -> None:
        too_many = tuple(FakeAttachment(attachment_id=index + 1) for index in range(5))
        with self.assertRaises(ImageLimitExceededError):
            await ImageAttachmentService(settings()).extract_from_message(FakeMessage(too_many))
        self.assertTrue(all(attachment.read_calls == 0 for attachment in too_many))

        too_large = FakeAttachment(size=101)
        with self.assertRaises(ImageFileTooLargeError):
            await ImageAttachmentService(settings()).extract_from_message(
                FakeMessage((too_large,))
            )
        self.assertEqual(too_large.read_calls, 0)

        total_too_large = (
            FakeAttachment(attachment_id=1, size=101),
            FakeAttachment(attachment_id=2, size=101),
        )
        with self.assertRaises(ImageFileTooLargeError):
            await ImageAttachmentService(settings()).extract_from_message(
                FakeMessage(total_too_large)
            )
        self.assertTrue(all(attachment.read_calls == 0 for attachment in total_too_large))

    async def test_declared_total_limit_and_actual_limits_are_enforced(self) -> None:
        total_limited_service = ImageAttachmentService(
            settings(max_image_bytes=150, max_total_image_bytes=180)
        )
        declared_total_too_large = (
            FakeAttachment(attachment_id=1, size=100),
            FakeAttachment(attachment_id=2, size=100),
        )
        with self.assertRaises(ImageTotalSizeExceededError):
            await total_limited_service.extract_from_message(
                FakeMessage(declared_total_too_large)
            )
        self.assertTrue(
            all(attachment.read_calls == 0 for attachment in declared_total_too_large)
        )

        actual_too_large = FakeAttachment(data=JPEG_BYTES + (b"x" * 100), size=1)
        with self.assertRaises(ImageFileTooLargeError):
            await ImageAttachmentService(settings()).extract_from_message(
                FakeMessage((actual_too_large,))
            )
        self.assertEqual(actual_too_large.read_calls, 1)

        actual_total_too_large = (
            FakeAttachment(attachment_id=1, data=JPEG_BYTES + (b"x" * 90), size=1),
            FakeAttachment(attachment_id=2, data=JPEG_BYTES + (b"y" * 90), size=1),
        )
        with self.assertRaises(ImageTotalSizeExceededError):
            await ImageAttachmentService(
                settings(max_image_bytes=150, max_total_image_bytes=180)
            ).extract_from_message(FakeMessage(actual_total_too_large))
        self.assertEqual([item.read_calls for item in actual_total_too_large], [1, 1])

    async def test_invalid_signature_or_empty_download_is_rejected(self) -> None:
        cases = (
            ("photo.jpg", "image/jpeg", b"not-a-jpeg"),
            ("sample.png", "image/webp", b"not-a-png"),
            ("photo.jpg", "image/jpeg", b""),
        )
        for filename, content_type, data in cases:
            with self.subTest(filename=filename, content_type=content_type, data=data):
                attachment = FakeAttachment(
                    filename=filename,
                    content_type=content_type,
                    data=data,
                    size=len(data),
                )
                with self.assertRaises(ImageMediaTypeMismatchError):
                    await ImageAttachmentService(settings()).extract_from_message(
                        FakeMessage((attachment,))
                    )

    async def test_download_timeout_and_error_fail_once_without_partial_result(self) -> None:
        slow = FakeAttachment(delay_seconds=0.1)
        with self.assertRaises(ImageDownloadError):
            await ImageAttachmentService(settings()).extract_from_message(FakeMessage((slow,)))
        self.assertEqual(slow.read_calls, 1)

        failing = FakeAttachment(error=OSError("network unavailable"))
        with self.assertRaises(ImageDownloadError):
            await ImageAttachmentService(settings()).extract_from_message(
                FakeMessage((failing,))
            )
        self.assertEqual(failing.read_calls, 1)

        partial_then_failure = (
            FakeAttachment(attachment_id=1),
            FakeAttachment(attachment_id=2, error=OSError("network unavailable")),
        )
        with self.assertRaises(ImageDownloadError):
            await ImageAttachmentService(settings()).extract_from_message(
                FakeMessage(partial_then_failure)
            )
        self.assertEqual([item.read_calls for item in partial_then_failure], [1, 1])

    async def test_disabled_image_intake_does_not_download_attachments(self) -> None:
        attachment = FakeAttachment()

        images = await ImageAttachmentService(settings(enabled=False)).extract_from_message(
            FakeMessage((attachment,))
        )

        self.assertEqual(images, ())
        self.assertEqual(attachment.read_calls, 0)


if __name__ == "__main__":
    unittest.main()
