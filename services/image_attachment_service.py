"""Validate and download Discord image attachments into RAM-only ImageInput data."""

import asyncio
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import discord

from services.config_loader import ImageSettings
from services.image_input import ImageInput


logger = logging.getLogger(__name__)


class ImageAttachmentError(RuntimeError):
    """Base error for a safe, user-facing image attachment failure."""


class ImageLimitExceededError(ImageAttachmentError):
    """Raised when a message declares too many candidate images."""


class ImageFileTooLargeError(ImageAttachmentError):
    """Raised when one image exceeds its configured byte limit."""


class ImageTotalSizeExceededError(ImageAttachmentError):
    """Raised when all images exceed their configured total byte limit."""


class UnsupportedImageMediaTypeError(ImageAttachmentError):
    """Raised when metadata cannot identify a supported image candidate."""


class ImageDownloadError(ImageAttachmentError):
    """Raised when a Discord attachment cannot be downloaded safely."""


class ImageMediaTypeMismatchError(ImageAttachmentError):
    """Raised when downloaded bytes fail the signature-based media policy."""


class DiscordAttachment(Protocol):
    """Minimal async discord.py attachment surface used by this service."""

    id: int
    filename: str
    content_type: str | None
    size: int | None
    width: int | None
    height: int | None
    url: str | None

    async def read(self) -> bytes:
        """Download attachment bytes through Discord's controlled API."""


@dataclass(frozen=True, slots=True)
class _ValidatedAttachment:
    attachment: DiscordAttachment
    declared_media_type: str | None
    filename_media_type: str | None


class ImageAttachmentService:
    """Perform bounded metadata checks and all-or-nothing asynchronous downloads."""

    def __init__(self, settings: ImageSettings) -> None:
        self._settings = settings

    @property
    def settings(self) -> ImageSettings:
        """Expose immutable limits for transport-layer friendly error messages."""
        return self._settings

    async def extract_from_message(
        self, message: discord.Message
    ) -> tuple[ImageInput, ...]:
        """Return validated images for this request only; never write to disk.

        Direct failure is intentional for every Discord download error, including
        5xx responses. The service has no retry loop, and any error discards the
        entire local result so callers cannot accidentally use partial images.
        """
        if not self._settings.enabled:
            return ()

        attachments = tuple(getattr(message, "attachments", ()))
        if not attachments:
            return ()
        candidates = self._validate_metadata(attachments)
        started_at = time.monotonic()
        downloaded: list[ImageInput] = []
        actual_total_bytes = 0
        try:
            for candidate in candidates:
                attachment = candidate.attachment
                try:
                    data = await self._read_attachment(attachment)
                except ImageMediaTypeMismatchError:
                    _log_attachment_rejection(
                        candidate,
                        signature_media_type=None,
                        rejection_category="empty_or_invalid_attachment_bytes",
                    )
                    raise
                if len(data) > self._settings.max_image_bytes:
                    _log_attachment_rejection(
                        candidate,
                        signature_media_type=None,
                        rejection_category="actual_image_bytes_exceeded",
                    )
                    raise ImageFileTooLargeError("actual_image_bytes_exceeded")
                actual_total_bytes += len(data)
                if actual_total_bytes > self._settings.max_total_image_bytes:
                    _log_attachment_rejection(
                        candidate,
                        signature_media_type=None,
                        rejection_category="actual_total_image_bytes_exceeded",
                    )
                    raise ImageTotalSizeExceededError("actual_total_image_bytes_exceeded")
                signature_media_type = _detect_signature_media_type(data)
                if (
                    signature_media_type is None
                    or signature_media_type not in self._settings.allowed_media_types
                ):
                    _log_attachment_rejection(
                        candidate,
                        signature_media_type=signature_media_type,
                        rejection_category="unsupported_or_malformed_signature",
                    )
                    raise ImageMediaTypeMismatchError("image_signature_mismatch")
                declared_media_type = candidate.declared_media_type
                if (
                    declared_media_type is not None
                    and declared_media_type != "application/octet-stream"
                    and declared_media_type != signature_media_type
                ):
                    if candidate.filename_media_type == signature_media_type:
                        logger.info(
                            "Image attachment media type resolved declared_media_type=%s "
                            "filename_media_type=%s signature_media_type=%s "
                            "decision=accepted_declared_mime_mismatch.",
                            _diagnostic_media_type(declared_media_type),
                            _diagnostic_media_type(candidate.filename_media_type),
                            signature_media_type,
                        )
                    else:
                        _log_attachment_rejection(
                            candidate,
                            signature_media_type=signature_media_type,
                            rejection_category="declared_signature_mismatch",
                        )
                        raise ImageMediaTypeMismatchError("image_signature_mismatch")
                if (
                    declared_media_type in {None, "application/octet-stream"}
                    and candidate.filename_media_type != signature_media_type
                ):
                    _log_attachment_rejection(
                        candidate,
                        signature_media_type=signature_media_type,
                        rejection_category="filename_signature_mismatch",
                    )
                    raise ImageMediaTypeMismatchError("image_signature_mismatch")
                if declared_media_type in {None, "application/octet-stream"}:
                    logger.info(
                        "Image attachment media type resolved declared_media_type=%s "
                        "filename_media_type=%s signature_media_type=%s "
                        "resolution_category=signature_verified_generic_metadata.",
                        _diagnostic_media_type(declared_media_type),
                        _diagnostic_media_type(candidate.filename_media_type),
                        signature_media_type,
                    )
                downloaded.append(
                    ImageInput(
                        filename=_safe_filename(getattr(attachment, "filename", "")),
                        media_type=signature_media_type,
                        data=data,
                        source_message_id=_positive_message_identifier(message, "id"),
                        source_author_id=_positive_message_author_identifier(message),
                        source_attachment_id=_positive_identifier(
                            attachment, "id", "attachment"
                        ),
                        width=_optional_non_negative_int(getattr(attachment, "width", None)),
                        height=_optional_non_negative_int(getattr(attachment, "height", None)),
                        source_url=_optional_source_url(getattr(attachment, "url", None)),
                    )
                )
        except ImageAttachmentError:
            raise
        except Exception as error:
            logger.warning(
                "Image attachment download failed image_attachment_count=%d "
                "error_type=%s.",
                len(candidates),
                type(error).__name__,
            )
            raise ImageDownloadError("attachment_download_failed") from error

        duration_ms = round((time.monotonic() - started_at) * 1000)
        logger.info(
            "Image attachment intake succeeded image_attachment_count=%d "
            "accepted_image_count=%d total_image_bytes=%d media_types=%s "
            "download_duration_ms=%d",
            len(attachments),
            len(downloaded),
            actual_total_bytes,
            ",".join(sorted({image.media_type for image in downloaded})),
            duration_ms,
        )
        return tuple(downloaded)

    async def extract_from_attachments(
        self,
        attachments: Sequence[object],
        *,
        source_message_id: int,
        source_author_id: int,
    ) -> tuple[ImageInput, ...]:
        """Validate slash-command attachments with the same RAM-only safeguards."""
        if not attachments or not self._settings.enabled:
            return ()
        carrier = _AttachmentCarrier(
            id=source_message_id,
            author=_AttachmentAuthor(source_author_id),
            attachments=tuple(attachments),
        )
        return await self.extract_from_message(carrier)  # type: ignore[arg-type]

    def _validate_metadata(
        self, attachments: Sequence[object]
    ) -> tuple[_ValidatedAttachment, ...]:
        candidates: list[_ValidatedAttachment] = []
        declared_total_bytes = 0
        for attachment in attachments:
            declared_media_type = _normalize_media_type(
                getattr(attachment, "content_type", None)
            )
            filename_media_type = _filename_media_type(
                getattr(attachment, "filename", None)
            )
            candidate = _ValidatedAttachment(
                attachment=attachment,  # type: ignore[arg-type]
                declared_media_type=declared_media_type,
                filename_media_type=filename_media_type,
            )
            declared_is_generic = declared_media_type in {
                None,
                "application/octet-stream",
            }
            if (
                declared_media_type not in self._settings.allowed_media_types
                and not (
                    declared_is_generic
                    and filename_media_type in self._settings.allowed_media_types
                )
            ):
                _log_attachment_rejection(
                    candidate,
                    signature_media_type=None,
                    rejection_category="unsupported_declared_media_type",
                )
                raise UnsupportedImageMediaTypeError("unsupported_media_type")
            candidates.append(candidate)

            declared_size = getattr(attachment, "size", None)
            if type(declared_size) is int and declared_size >= 0:
                if declared_size > self._settings.max_image_bytes:
                    _log_attachment_rejection(
                        candidate,
                        signature_media_type=None,
                        rejection_category="declared_image_bytes_exceeded",
                    )
                    raise ImageFileTooLargeError("declared_image_bytes_exceeded")
                declared_total_bytes += declared_size

        if len(candidates) > self._settings.max_images_per_message:
            raise ImageLimitExceededError("image_count_exceeded")
        if declared_total_bytes > self._settings.max_total_image_bytes:
            raise ImageTotalSizeExceededError("declared_total_image_bytes_exceeded")
        return tuple(candidates)

    async def _read_attachment(self, attachment: DiscordAttachment) -> bytes:
        try:
            data = await asyncio.wait_for(
                attachment.read(), timeout=self._settings.download_timeout_seconds
            )
        except asyncio.TimeoutError as error:
            raise ImageDownloadError("attachment_download_timed_out") from error
        except (discord.Forbidden, discord.NotFound, discord.HTTPException) as error:
            raise ImageDownloadError("attachment_download_failed") from error
        if type(data) is not bytes or not data:
            raise ImageMediaTypeMismatchError("empty_or_invalid_attachment_bytes")
        return data


def _normalize_media_type(content_type: object) -> str | None:
    if not isinstance(content_type, str):
        return None
    media_type = content_type.split(";", 1)[0].strip().lower()
    return media_type or None


def _detect_signature_media_type(data: bytes) -> str | None:
    if len(data) >= 3 and data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 8 and data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _signature_matches(media_type: str, data: bytes) -> bool:
    """Retain the existing smoke-harness seam over signature detection."""
    return _detect_signature_media_type(data) == media_type


def _filename_media_type(filename: object) -> str | None:
    if not isinstance(filename, str):
        return None
    basename = filename.replace("\\", "/").split("/")[-1].casefold()
    extension = basename.rsplit(".", 1)[-1] if "." in basename else ""
    return {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "webp": "image/webp",
        "gif": "image/gif",
    }.get(extension)


def _log_attachment_rejection(
    candidate: _ValidatedAttachment,
    *,
    signature_media_type: str | None,
    rejection_category: str,
) -> None:
    logger.info(
        "Image attachment rejected declared_media_type=%s filename_media_type=%s "
        "signature_media_type=%s rejection_category=%s.",
        _diagnostic_media_type(candidate.declared_media_type),
        _diagnostic_media_type(candidate.filename_media_type),
        _diagnostic_media_type(signature_media_type, missing="not_inspected"),
        rejection_category,
    )


def _diagnostic_media_type(value: str | None, *, missing: str = "none") -> str:
    return value if value is not None else missing


def _safe_filename(filename: object) -> str:
    if not isinstance(filename, str):
        return "image"
    basename = filename.replace("\\", "/").split("/")[-1]
    sanitized = "".join(
        character if character.isalnum() or character in {".", "_", "-"} else "_"
        for character in basename
    ).strip(".")
    return sanitized[:128] or "image"


def _positive_message_identifier(message: object, attribute: str) -> int:
    return _positive_identifier(message, attribute, "message")


def _positive_identifier(source: object, attribute: str, source_name: str) -> int:
    value = getattr(source, attribute, None)
    if type(value) is not int or value <= 0:
        raise ImageDownloadError(f"invalid_{source_name}_{attribute}")
    return value


def _positive_message_author_identifier(message: object) -> int:
    author_id = getattr(getattr(message, "author", None), "id", None)
    if type(author_id) is not int or author_id <= 0:
        raise ImageDownloadError("invalid_message_author_id")
    return author_id


def _optional_non_negative_int(value: object) -> int | None:
    if type(value) is not int or value < 0:
        return None
    return value


def _optional_source_url(value: object) -> str | None:
    """Keep only a bounded request-local attachment URL; validate it at use time."""
    if not isinstance(value, str):
        return None
    source_url = value.strip()
    if not source_url or len(source_url) > 8_192:
        return None
    return source_url


@dataclass(frozen=True, slots=True)
class _AttachmentAuthor:
    id: int


@dataclass(frozen=True, slots=True)
class _AttachmentCarrier:
    id: int
    author: _AttachmentAuthor
    attachments: tuple[object, ...]
