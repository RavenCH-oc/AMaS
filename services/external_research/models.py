"""Immutable provider-independent external research evidence contracts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

_PRESENTATION_ID = re.compile(r"R[1-9][0-9]*\Z")


@dataclass(frozen=True, slots=True)
class ExternalResearchSource:
    """One normalized source plus its deterministic request-local label."""

    presentation_id: str
    source_id: str | None = None
    title: str | None = None
    uri: str | None = None
    domain: str | None = None
    publisher: str | None = None
    published_at: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.presentation_id, str) or not _PRESENTATION_ID.fullmatch(
            self.presentation_id
        ):
            raise ValueError("presentation_id must be a request-local R<number> label")
        for name in ("source_id", "title", "uri", "domain", "publisher", "published_at"):
            object.__setattr__(self, name, _optional_text(getattr(self, name), name))


@dataclass(frozen=True, slots=True)
class ExternalResearchCitation:
    """Structured citation metadata; indexes remain UTF-8 byte offsets."""

    source_id: str | None = None
    source_presentation_id: str | None = None
    text: str | None = None
    start_index: int | None = None
    end_index: int | None = None
    offset_unit: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_id", _optional_text(self.source_id, "source_id"))
        object.__setattr__(
            self,
            "source_presentation_id",
            _optional_text(self.source_presentation_id, "source_presentation_id"),
        )
        if self.source_presentation_id is not None and not _PRESENTATION_ID.fullmatch(
            self.source_presentation_id
        ):
            raise ValueError("source_presentation_id must be an R<number> label")
        object.__setattr__(self, "text", _optional_text(self.text, "text"))
        object.__setattr__(
            self, "offset_unit", _optional_text(self.offset_unit, "offset_unit")
        )
        if (self.start_index is None) != (self.end_index is None):
            raise ValueError("citation indexes must be provided together")
        for name in ("start_index", "end_index"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a non-negative integer or None")
        if (
            self.start_index is not None
            and self.end_index is not None
            and self.end_index < self.start_index
        ):
            raise ValueError("end_index must not precede start_index")
        if self.offset_unit not in (None, "utf8_byte"):
            raise ValueError("offset_unit must be utf8_byte when provided")
        if self.offset_unit is not None and self.start_index is None:
            raise ValueError("offset_unit requires citation indexes")


@dataclass(frozen=True, slots=True)
class ExternalResearchEvidence:
    """Normalized evidence with no provider SDK object or instruction authority."""

    grounded_text: str
    sources: tuple[ExternalResearchSource, ...]
    citations: tuple[ExternalResearchCitation, ...]
    research_provider: str
    research_model: str
    research_queries: tuple[str, ...]
    searched_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    search_used: bool = False
    grounded: bool = False
    warnings: tuple[str, ...] = ()
    provider_request_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.grounded_text, str):
            raise TypeError("grounded_text must be a string")
        object.__setattr__(
            self, "sources", _typed_tuple(self.sources, ExternalResearchSource, "sources")
        )
        object.__setattr__(
            self,
            "citations",
            _typed_tuple(self.citations, ExternalResearchCitation, "citations"),
        )
        labels = tuple(source.presentation_id for source in self.sources)
        if len(labels) != len(set(labels)):
            raise ValueError("source presentation IDs must be unique within a request")
        known_labels = set(labels)
        if any(
            citation.source_presentation_id is not None
            and citation.source_presentation_id not in known_labels
            for citation in self.citations
        ):
            raise ValueError("citation source_presentation_id must identify a source")
        object.__setattr__(
            self,
            "research_provider",
            _required_text(self.research_provider, "research_provider"),
        )
        object.__setattr__(
            self, "research_model", _required_text(self.research_model, "research_model")
        )
        object.__setattr__(
            self,
            "research_queries",
            _text_tuple(self.research_queries, "research_queries"),
        )
        object.__setattr__(self, "warnings", _text_tuple(self.warnings, "warnings"))
        if not isinstance(self.searched_at, datetime):
            raise TypeError("searched_at must be a datetime")
        if self.searched_at.tzinfo is None or self.searched_at.utcoffset() is None:
            raise ValueError("searched_at must be timezone-aware")
        if type(self.search_used) is not bool or type(self.grounded) is not bool:
            raise TypeError("search_used and grounded must be booleans")
        object.__setattr__(
            self,
            "provider_request_id",
            _optional_text(self.provider_request_id, "provider_request_id"),
        )

    @property
    def usable_grounded(self) -> bool:
        """Whether future answer generation may treat this evidence as grounded."""

        return self.search_used and self.grounded and bool(self.grounded_text.strip())


def _required_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if not value.strip():
        raise ValueError(f"{name} must not be blank")
    return value


def _optional_text(value: object, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string when provided")
    return value if value.strip() else None


def _text_tuple(values: object, name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an iterable of strings")
    try:
        items = tuple(values)
    except TypeError:
        raise TypeError(f"{name} must be an iterable of strings") from None
    for value in items:
        _required_text(value, name)
    return items


def _typed_tuple(values: object, expected_type: type[object], name: str) -> tuple:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an iterable")
    try:
        items = tuple(values)
    except TypeError:
        raise TypeError(f"{name} must be an iterable") from None
    if not all(isinstance(item, expected_type) for item in items):
        raise TypeError(f"{name} must contain only {expected_type.__name__} values")
    return items
