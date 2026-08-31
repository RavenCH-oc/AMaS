"""Build an ephemeral OpenAI Chat Completions payload for GPT Premium."""

import base64

from .base import LLMRequest, UnsupportedImageMediaTypeError
from .content import ImageContent, TextContent


OPENAI_GPT_SUPPORTED_IMAGE_MEDIA_TYPES = frozenset(
    {"image/jpeg", "image/png", "image/webp"}
)


class OpenAIGPTPayloadAdapter:
    """Convert a neutral request without retaining image bytes or source metadata."""

    def build_messages(self, request: LLMRequest) -> list[dict[str, object]]:
        messages: list[dict[str, object]] = []
        if request.system_prompt is not None:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.extend(
            {"role": message.role, "content": message.content}
            for message in request.conversation_messages
        )

        current_parts: list[dict[str, object]] = []
        for part in request.user_message.parts:
            if isinstance(part, TextContent):
                current_parts.append({"type": "text", "text": part.text})
            elif isinstance(part, ImageContent):
                current_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": self._data_uri(part.image.media_type, part.image.data)
                        },
                    }
                )
        if not current_parts:
            raise ValueError("GPT user turn must contain text or images.")
        messages.append({"role": "user", "content": current_parts})
        return messages

    @staticmethod
    def _data_uri(media_type: str, data: bytes) -> str:
        if media_type not in OPENAI_GPT_SUPPORTED_IMAGE_MEDIA_TYPES:
            raise UnsupportedImageMediaTypeError(
                "GPT Premium does not accept this image media type."
            )
        return f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}"
