"""A defensive final redaction layer for operational logs."""

import os
import re
from collections.abc import Iterable


class SecretRedactor:
    """Mask known secrets and common credential-bearing fragments in text.

    Callers must still avoid logging payloads. This class deliberately returns a
    new string and never mutates the original exception or request object.
    """

    _BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
    _AUTHORIZATION = re.compile(
        r"(?i)(authorization\s*[:=]\s*)(?:Bearer\s+)?[^\s,;]+"
    )
    _DATA_URI = re.compile(r"(?i)data:[^\s,]+;base64,[A-Za-z0-9+/=_-]+")
    _LONG_BASE64 = re.compile(r"(?<![A-Za-z0-9+/=_-])[A-Za-z0-9+/_-]{40,}={0,2}")
    _QUERY_SECRET = re.compile(
        r"(?i)([?&](?:api[_-]?key|token|secret|authorization|signature)=)[^&#\s]+"
    )

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        configured = (
            os.getenv("DISCORD_TOKEN"),
            os.getenv("DEEPSEEK_API_KEY"),
            os.getenv("DASHSCOPE_API_KEY"),
            os.getenv("BRAVE_SEARCH_API_KEY"),
            os.getenv("GOOGLE_CLOUD_VISION_API_KEY"),
            os.getenv("SERPAPI_API_KEY"),
            os.getenv("OPENAI_API_KEY"),
        )
        self._secrets = tuple(
            sorted(
                {
                    value
                    for value in (*configured, *secrets)
                    if isinstance(value, str) and value
                },
                key=len,
                reverse=True,
            )
        )

    def redact(self, value: object) -> str:
        """Return a scrubbed text representation without retaining raw values."""
        text = str(value)
        for secret in self._secrets:
            text = text.replace(secret, "[REDACTED]")
        text = self._BEARER.sub("Bearer [REDACTED]", text)
        text = self._AUTHORIZATION.sub(r"\1[REDACTED]", text)
        text = self._DATA_URI.sub("data:[REDACTED]", text)
        text = self._QUERY_SECRET.sub(r"\1[REDACTED]", text)
        return self._LONG_BASE64.sub("[REDACTED_BASE64]", text)
