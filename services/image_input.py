"""Provider-neutral, RAM-only validated image input data."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ImageInput:
    """A validated image downloaded from one Discord attachment for this request."""

    filename: str
    media_type: str
    data: bytes
    source_message_id: int
    source_author_id: int
    source_attachment_id: int
    width: int | None = None
    height: int | None = None
    # Request-local original Discord CDN URL.  It is never persisted or logged.
    # Phase 19A only passes it to an optional reverse-image provider after URL
    # safety validation; bytes remain the canonical image payload.
    source_url: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.filename, str) or not self.filename:
            raise ValueError("filename must be a non-empty string.")
        if not isinstance(self.media_type, str) or not self.media_type:
            raise ValueError("media_type must be a non-empty string.")
        if type(self.data) is not bytes or not self.data:
            raise ValueError("data must be non-empty bytes.")
        if type(self.source_message_id) is not int or self.source_message_id <= 0:
            raise ValueError("source_message_id must be a positive integer.")
        if type(self.source_author_id) is not int or self.source_author_id <= 0:
            raise ValueError("source_author_id must be a positive integer.")
        if type(self.source_attachment_id) is not int or self.source_attachment_id <= 0:
            raise ValueError("source_attachment_id must be a positive integer.")
        if self.source_url is not None and (
            not isinstance(self.source_url, str)
            or not self.source_url.strip()
            or len(self.source_url) > 8_192
        ):
            raise ValueError("source_url must be a bounded non-blank string or None.")
