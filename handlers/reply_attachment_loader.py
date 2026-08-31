"""Load trusted replied-message images once for the current chat request only."""

import logging
from dataclasses import dataclass

from services.image_attachment_service import ImageAttachmentError, ImageAttachmentService
from services.transient_context import ReplyAttachmentContext, ReplyContext


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ReplyImageLoadResult:
    """Request-scoped reply-image loading outcome without Discord objects."""

    attachment_context: ReplyAttachmentContext | None
    had_attachments: bool
    failed: bool


class ReplyAttachmentLoader:
    """Reuse Phase 12A attachment verification for one trusted reply target."""

    def __init__(self, image_attachment_service: ImageAttachmentService | None) -> None:
        self._image_attachment_service = image_attachment_service

    async def load(
        self, referenced_message: object | None, reply_context: ReplyContext | None
    ) -> ReplyImageLoadResult:
        """Return validated reply images, never retaining Discord attachment objects."""
        if self._image_attachment_service is None or referenced_message is None:
            return ReplyImageLoadResult(None, False, False)
        attachments = tuple(getattr(referenced_message, "attachments", ()))
        if not attachments:
            return ReplyImageLoadResult(None, False, False)
        if reply_context is None:
            return ReplyImageLoadResult(None, True, False)
        try:
            images = await self._image_attachment_service.extract_from_message(
                referenced_message  # type: ignore[arg-type]
            )
        except ImageAttachmentError as error:
            logger.warning(
                "Reply image reload failed error_type=%s attachment_count=%d.",
                type(error).__name__,
                len(attachments),
            )
            return ReplyImageLoadResult(None, True, True)
        if not images:
            return ReplyImageLoadResult(None, True, False)
        return ReplyImageLoadResult(
            ReplyAttachmentContext(
                source_message_id=reply_context.message_id,
                source_author_id=reply_context.author_id,
                images=images,
            ),
            True,
            False,
        )
