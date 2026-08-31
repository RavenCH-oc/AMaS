"""Immutable provider-independent research contracts."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass(frozen=True, slots=True)
class ResearchRequest:
    """One caller-supplied research query without decision or provider policy."""

    original_query: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "original_query",
            _normalize_required_text(self.original_query, "original_query"),
        )


@dataclass(frozen=True, slots=True)
class ResearchSource:
    """Known source metadata; absent values remain unknown."""

    source_id: str | None = None
    title: str | None = None
    uri: str | None = None
    domain: str | None = None
    publisher: str | None = None
    published_at: str | None = None

    def __post_init__(self) -> None:
        for name in ("source_id", "title", "uri", "domain", "publisher", "published_at"):
            object.__setattr__(self, name, _normalize_optional_text(getattr(self, name), name))


@dataclass(frozen=True, slots=True)
class ResearchCitation:
    """Optional source linkage and UTF-8 byte-range metadata."""

    source_id: str | None = None
    text: str | None = None
    start_index: int | None = None
    end_index: int | None = None
    offset_unit: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_id", _normalize_optional_text(self.source_id, "source_id"))
        object.__setattr__(self, "text", _preserve_optional_text(self.text, "text"))
        object.__setattr__(
            self,
            "offset_unit",
            _normalize_optional_text(self.offset_unit, "offset_unit"),
        )
        if (self.start_index is None) != (self.end_index is None):
            raise ValueError("citation indexes must be provided together")
        for name in ("start_index", "end_index"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
                raise ValueError(f"citation {name} must be an integer")
            if value is not None and value < 0:
                raise ValueError(f"citation {name} must not be negative")
        if (
            self.start_index is not None
            and self.end_index is not None
            and self.end_index < self.start_index
        ):
            raise ValueError("citation end_index must not precede start_index")
        if self.offset_unit not in (None, "utf8_byte"):
            raise ValueError("citation offset_unit must be utf8_byte when provided")
        if self.offset_unit is not None and self.start_index is None:
            raise ValueError("citation offset_unit requires citation indexes")


@dataclass(frozen=True, slots=True)
class ResearchResult:
    """Normalized research evidence; raw provider objects never cross this boundary."""

    original_query: str
    grounded_text: str
    provider: str
    model: str
    search_queries: tuple[str, ...] = ()
    sources: tuple[ResearchSource, ...] = ()
    citations: tuple[ResearchCitation, ...] = ()
    warnings: tuple[str, ...] = ()
    searched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    search_used: bool = False
    grounded: bool = False
    provider_request_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "original_query",
            _normalize_required_text(self.original_query, "original_query"),
        )
        object.__setattr__(self, "grounded_text", _preserve_text(self.grounded_text, "grounded_text"))
        object.__setattr__(self, "provider", _normalize_required_text(self.provider, "provider"))
        object.__setattr__(self, "model", _normalize_required_text(self.model, "model"))
        object.__setattr__(
            self,
            "search_queries",
            _normalize_text_tuple(self.search_queries, "search_queries"),
        )
        object.__setattr__(self, "sources", _typed_tuple(self.sources, ResearchSource, "sources"))
        object.__setattr__(
            self,
            "citations",
            _typed_tuple(self.citations, ResearchCitation, "citations"),
        )
        object.__setattr__(self, "warnings", _normalize_text_tuple(self.warnings, "warnings"))
        if not isinstance(self.searched_at, datetime):
            raise TypeError("searched_at must be a datetime")
        if self.searched_at.tzinfo is None or self.searched_at.utcoffset() is None:
            raise ValueError("searched_at must be timezone-aware")
        if not isinstance(self.search_used, bool) or not isinstance(self.grounded, bool):
            raise TypeError("search_used and grounded must be booleans")
        object.__setattr__(
            self,
            "provider_request_id",
            _normalize_optional_text(self.provider_request_id, "provider_request_id"),
        )


def _normalize_required_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    normalized = " ".join(unicodedata.normalize("NFKC", value).split())
    if not normalized:
        raise ValueError(f"{name} must not be blank")
    return normalized


def _normalize_optional_text(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string when provided")
    normalized = " ".join(unicodedata.normalize("NFKC", value).split())
    return normalized or None


def _preserve_optional_text(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string when provided")
    return value if value.strip() else None


def _preserve_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _normalize_text_tuple(values: object, name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an iterable of strings")
    try:
        items = tuple(values)
    except TypeError:
        raise TypeError(f"{name} must be an iterable of strings") from None
    return tuple(_normalize_required_text(value, name) for value in items)


def _typed_tuple(values: object, expected_type: type[object], name: str) -> tuple:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an iterable")
    try:
        items = tuple(values)
    except TypeError:
        raise TypeError(f"{name} must be an iterable") from None
    if not all(isinstance(item, expected_type) for item in items):
        raise ValueError(f"{name} must contain only {expected_type.__name__} values")
    return items
