"""Deterministically merge request-only Discord image sources without caching."""

from dataclasses import dataclass

from services.image_input import ImageInput


@dataclass(frozen=True, slots=True)
class ImageMergeResult:
    """The safe, deduplicated image groups for exactly one LLM request."""

    reply_images: tuple[ImageInput, ...]
    current_images: tuple[ImageInput, ...]
    duplicate_attachments_removed: int

    @property
    def images(self) -> tuple[ImageInput, ...]:
        """Return reply images first, then current-message images."""
        return (*self.reply_images, *self.current_images)


def merge_reply_and_current_images(
    reply_images: tuple[ImageInput, ...],
    current_images: tuple[ImageInput, ...],
) -> ImageMergeResult:
    """Keep first-seen attachment identities in reply-then-current order.

    Discord attachment IDs are stable, mandatory fields on ``ImageInput``.  The
    function intentionally does not compare image bytes or visual similarity.
    """
    seen_attachment_ids: set[int] = set()
    deduplicated_reply: list[ImageInput] = []
    deduplicated_current: list[ImageInput] = []
    duplicates_removed = 0
    for source, destination in (
        (reply_images, deduplicated_reply),
        (current_images, deduplicated_current),
    ):
        for image in source:
            if image.source_attachment_id in seen_attachment_ids:
                duplicates_removed += 1
                continue
            seen_attachment_ids.add(image.source_attachment_id)
            destination.append(image)
    return ImageMergeResult(
        reply_images=tuple(deduplicated_reply),
        current_images=tuple(deduplicated_current),
        duplicate_attachments_removed=duplicates_removed,
    )


def reply_image_source_label(images: tuple[ImageInput, ...]) -> str:
    """Describe reply-image provenance without filenames, URLs, or attachment IDs."""
    author_ids = ", ".join(str(author_id) for author_id in sorted({image.source_author_id for image in images}))
    return (
        "以下圖片來自使用者正在回覆的 Discord 訊息。"
        f"原作者 User ID：{author_ids}。"
    )


CURRENT_IMAGE_SOURCE_LABEL = "以下圖片由目前使用者在本次訊息中上傳。"
REPLY_IMAGES_UNAVAILABLE_LABEL = (
    "被回覆訊息中的圖片目前無法取得；不得聲稱已看見或分析那些圖片。"
)
