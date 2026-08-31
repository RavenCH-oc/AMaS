"""Translate a provider-neutral LLM request to Qwen chat-completions payload data."""

import base64
import time

from services.image_context import CURRENT_IMAGE_SOURCE_LABEL, reply_image_source_label

from .base import LLMRequest, UnsupportedImageMediaTypeError
from .content import ImageSource
from .qwen_errors import QwenDataUriTooLargeError


QWEN_SUPPORTED_IMAGE_MEDIA_TYPES = frozenset(
    {"image/jpeg", "image/png", "image/webp"}
)
DEFAULT_MAX_DATA_URI_BYTES = 10_000_000


class QwenPayloadAdapter:
    """Build one ephemeral OpenAI-compatible Qwen payload without logging content."""

    def __init__(self, *, max_data_uri_bytes: int = DEFAULT_MAX_DATA_URI_BYTES) -> None:
        if type(max_data_uri_bytes) is not int or max_data_uri_bytes <= 0:
            raise ValueError("max_data_uri_bytes must be a positive integer.")
        self._max_data_uri_bytes = max_data_uri_bytes
        self.last_conversion_duration_ms = 0

    def build_messages(self, request: LLMRequest) -> list[dict[str, object]]:
        """Convert text history and the current ordered image turn for Qwen only."""
        started_at = time.monotonic()
        messages: list[dict[str, object]] = []
        if request.system_prompt is not None:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.extend(
            {"role": message.role, "content": message.content}
            for message in request.conversation_messages
        )

        user_content: list[dict[str, object]] = []
        image_parts = request.image_parts
        for source in (ImageSource.REPLIED_MESSAGE, ImageSource.CURRENT_MESSAGE):
            source_images = tuple(
                part.image for part in image_parts if part.source is source
            )
            if not source_images:
                continue
            label = (
                reply_image_source_label(source_images)
                if source is ImageSource.REPLIED_MESSAGE
                else CURRENT_IMAGE_SOURCE_LABEL
            )
            user_content.append({"type": "text", "text": label})
            user_content.extend(
                {
                    "type": "image_url",
                    "image_url": {"url": self._data_uri(image.media_type, image.data)},
                }
                for image in source_images
            )
        if request.user_text:
            user_content.append({"type": "text", "text": request.user_text})
        if not user_content:
            raise ValueError("Qwen user turn must contain text or images.")
        messages.append({"role": "user", "content": user_content})
        self.last_conversion_duration_ms = round((time.monotonic() - started_at) * 1000)
        return messages

    def _data_uri(self, media_type: str, data: bytes) -> str:
        if media_type not in QWEN_SUPPORTED_IMAGE_MEDIA_TYPES:
            raise UnsupportedImageMediaTypeError(
                "Qwen does not accept this image media type."
            )
        encoded_data = base64.b64encode(data).decode("ascii")
        data_uri = f"data:{media_type};base64,{encoded_data}"
        if len(data_uri.encode("ascii")) > self._max_data_uri_bytes:
            raise QwenDataUriTooLargeError("Qwen data URI exceeds the configured limit.")
        return data_uri
