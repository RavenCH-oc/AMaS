"""Idempotent UTF-8 structured console logging for Windows and journald."""

import logging
import os
from datetime import datetime, timezone

from .secret_redactor import SecretRedactor


class SafeStructuredFormatter(logging.Formatter):
    """Render one safe key=value line and redact traceback text when present."""

    def __init__(self, redactor: SecretRedactor) -> None:
        super().__init__()
        self._redactor = redactor

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(
            timespec="milliseconds"
        ).replace("+00:00", "Z")
        rendered_message = self._redactor.redact(record.getMessage()).replace("\n", "\\n")
        parts = (
            f"timestamp={timestamp}",
            f"level={record.levelname}",
            f"logger={record.name}",
            f"message={rendered_message}",
        )
        if record.exc_info:
            exception_text = self._redactor.redact(self.formatException(record.exc_info))
            return " ".join(parts) + f" exception={exception_text.replace(chr(10), '\\n')}"
        return " ".join(parts)


def configure_logging(*, level: str | None = None, redactor: SecretRedactor | None = None) -> None:
    """Install exactly one AMI-owned stdout handler without disturbing test handlers."""
    selected_level = (level or os.getenv("AMI_LOG_LEVEL") or "INFO").upper()
    numeric_level = getattr(logging, selected_level, logging.INFO)
    # httpx logs complete request URLs at INFO, including Brave's ``q``
    # parameter.  AMI emits only bounded, content-free provider metadata.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    for handler in root_logger.handlers:
        if getattr(handler, "_ami_structured_handler", False):
            handler.setLevel(numeric_level)
            return
    handler = logging.StreamHandler()
    handler._ami_structured_handler = True  # type: ignore[attr-defined]
    handler.setLevel(numeric_level)
    handler.setFormatter(SafeStructuredFormatter(redactor or SecretRedactor()))
    root_logger.addHandler(handler)
