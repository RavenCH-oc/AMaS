"""Bounded decoding for already-accepted HTML or plain-text response bytes."""

from __future__ import annotations

import re
from dataclasses import dataclass


_META_CHARSET = re.compile(
    rb"<meta\b[^>]{0,1024}?charset\s*=\s*[\"']?\s*([a-zA-Z0-9._-]{2,40})",
    re.IGNORECASE,
)
_META_HTTP_EQUIV = re.compile(
    rb"<meta\b[^>]{0,1024}?content\s*=\s*[\"'][^\"']*charset\s*=\s*([a-zA-Z0-9._-]{2,40})",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class DecodeResult:
    text: str | None
    charset: str | None
    replacement_count: int
    warnings: tuple[str, ...]
    error_code: str | None = None


class ContentDecoder:
    """Never performs open-ended encoding detection or logs source text."""

    def __init__(self, *, max_characters: int) -> None:
        if type(max_characters) is not int or max_characters <= 0:
            raise ValueError("max_characters must be positive.")
        self._max_characters = max_characters

    def decode(
        self, payload: bytes, *, declared_charset: str | None, is_html: bool
    ) -> DecodeResult:
        if not isinstance(payload, bytes) or not payload:
            return DecodeResult(None, None, 0, (), "empty_content")
        if payload.count(b"\x00") > max(16, len(payload) // 100):
            return DecodeResult(None, None, 0, (), "binary_nul_content")
        candidates = _candidate_charsets(payload, declared_charset, is_html)
        warnings: list[str] = []
        for charset in candidates:
            try:
                text = payload.decode(charset, errors="replace")
            except (LookupError, UnicodeError):
                continue
            replacements = text.count("\ufffd")
            if replacements:
                warnings.append("decode_replacements")
            if replacements > max(64, len(text) // 50):
                warnings.append("many_decode_replacements")
            text = text.replace("\x00", "")
            if len(text) > self._max_characters:
                text = text[:self._max_characters]
                warnings.append("decoded_character_limit_reached")
            if not text.strip():
                return DecodeResult(None, charset, replacements, tuple(dict.fromkeys(warnings)), "empty_content")
            return DecodeResult(text, charset, replacements, tuple(dict.fromkeys(warnings)))
        return DecodeResult(None, None, 0, (), "decode_failed")


def _candidate_charsets(
    payload: bytes, declared_charset: str | None, is_html: bool
) -> tuple[str, ...]:
    values: list[str] = []
    if declared_charset:
        values.append(declared_charset.strip().casefold())
    if is_html:
        prefix = payload[:8_192]
        match = _META_CHARSET.search(prefix) or _META_HTTP_EQUIV.search(prefix)
        if match is not None:
            try:
                values.append(match.group(1).decode("ascii").casefold())
            except UnicodeDecodeError:
                pass
    # Kept intentionally short: no statistical detector and no unbounded trials.
    values.extend(("utf-8", "windows-1252"))
    return tuple(dict.fromkeys(value for value in values if value))

