"""Immutable request-local models for safely fetched web-page evidence.

None of these values are conversation messages or persistence models.  A page
body, extracted text, passages, DNS decisions, and redirect state are retained
only for the active search request.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from urllib.parse import urlsplit

from .temporal_types import DateConfidence, TemporalStatus


class PageFetchStatus(str, Enum):
    SUCCESS = "success"
    UNSUPPORTED_CONTENT_TYPE = "unsupported_content_type"
    BLOCKED_URL = "blocked_url"
    REDIRECT_BLOCKED = "redirect_blocked"
    TOO_LARGE = "too_large"
    TIMEOUT = "timeout"
    CONNECTION_ERROR = "connection_error"
    HTTP_ERROR = "http_error"
    INVALID_RESPONSE = "invalid_response"
    EMPTY_CONTENT = "empty_content"


class QualityLevel(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class RiskLevel(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class PageEvidenceLevel(str, Enum):
    NONE = "none"
    WEAK = "weak"
    MODERATE = "moderate"
    STRONG = "strong"


def _aware(value: datetime, name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware.")


def _safe_http_url(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-blank URL.")
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"{name} must be an absolute HTTP(S) URL.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{name} must not contain credentials.")


@dataclass(frozen=True, slots=True)
class FetchedPage:
    page_id: str
    source_result_id: str
    original_url: str
    final_url: str
    source_domain: str
    status: PageFetchStatus
    http_status: int | None
    content_type: str | None
    charset: str | None
    title: str | None
    raw_byte_count: int
    decoded_character_count: int
    redirect_count: int
    fetched_at_utc: datetime
    duration_ms: int
    content: str | None
    error_code: str | None
    decode_warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("page_id", "source_result_id", "source_domain"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-blank.")
        _safe_http_url(self.original_url, "original_url")
        _safe_http_url(self.final_url, "final_url")
        if not isinstance(self.status, PageFetchStatus):
            raise TypeError("status must be PageFetchStatus.")
        if self.http_status is not None and (
            type(self.http_status) is not int or self.http_status < 100
        ):
            raise ValueError("http_status must be a valid status or None.")
        for name in ("raw_byte_count", "decoded_character_count", "redirect_count", "duration_ms"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        _aware(self.fetched_at_utc, "fetched_at_utc")
        if self.content_type is not None and not isinstance(self.content_type, str):
            raise TypeError("content_type must be a string or None.")
        if self.charset is not None and not isinstance(self.charset, str):
            raise TypeError("charset must be a string or None.")
        if self.title is not None and not isinstance(self.title, str):
            raise TypeError("title must be a string or None.")
        if self.error_code is not None and not isinstance(self.error_code, str):
            raise TypeError("error_code must be a string or None.")
        if not isinstance(self.decode_warnings, tuple) or not all(
            isinstance(item, str) for item in self.decode_warnings
        ):
            raise TypeError("decode_warnings must be a tuple of strings.")
        if self.status is PageFetchStatus.SUCCESS:
            if not isinstance(self.content, str) or not self.content.strip():
                raise ValueError("A successful fetched page must contain decoded content.")
        elif self.content is not None:
            raise ValueError("A failed fetched page must not retain content.")


@dataclass(frozen=True, slots=True)
class ExtractedTextBlock:
    """A source-faithful text region plus the nearest structural heading."""

    text: str
    heading_path: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("Extracted text block text must be non-blank.")
        if not isinstance(self.heading_path, tuple) or not all(
            isinstance(item, str) and item.strip() for item in self.heading_path
        ):
            raise TypeError("heading_path must be a tuple of non-blank strings.")


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    page_id: str
    source_result_id: str
    title: str
    final_url: str
    source_domain: str
    language: str | None
    published_at: datetime | None
    author: str | None
    extracted_text: str
    headings: tuple[str, ...]
    extraction_method: str
    original_character_count: int
    extracted_character_count: int
    injection_risk: str
    extraction_warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("page_id", "source_result_id", "title", "source_domain", "extracted_text"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be non-blank.")
        _safe_http_url(self.final_url, "final_url")
        if self.language is not None and not isinstance(self.language, str):
            raise TypeError("language must be a string or None.")
        if self.published_at is not None:
            _aware(self.published_at, "published_at")
        if self.author is not None and not isinstance(self.author, str):
            raise TypeError("author must be a string or None.")
        if self.extraction_method not in {"article", "main", "body_fallback", "plain_text"}:
            raise ValueError("extraction_method is invalid.")
        for name in ("original_character_count", "extracted_character_count"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.extracted_character_count != len(self.extracted_text):
            raise ValueError("extracted_character_count must match extracted_text.")
        if not isinstance(self.headings, tuple) or not all(isinstance(item, str) for item in self.headings):
            raise TypeError("headings must be a tuple of strings.")
        if not isinstance(self.injection_risk, str):
            raise TypeError("injection_risk must be a string.")
        if not isinstance(self.extraction_warnings, tuple) or not all(
            isinstance(item, str) for item in self.extraction_warnings
        ):
            raise TypeError("extraction_warnings must be a tuple of strings.")


@dataclass(frozen=True, slots=True)
class PageQualityAssessment:
    usable: bool
    quality_level: QualityLevel
    reason_codes: tuple[str, ...]
    content_character_count: int
    paragraph_count: int
    navigation_ratio: float
    duplicate_ratio: float
    language_match: bool
    title_match: bool
    entity_match: bool

    def __post_init__(self) -> None:
        if type(self.usable) is not bool or not isinstance(self.quality_level, QualityLevel):
            raise TypeError("Page quality flags are invalid.")
        if not isinstance(self.reason_codes, tuple) or not all(isinstance(item, str) for item in self.reason_codes):
            raise TypeError("reason_codes must be a tuple of strings.")
        for name in ("content_character_count", "paragraph_count"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative.")
        for name in ("navigation_ratio", "duplicate_ratio"):
            value = getattr(self, name)
            if not isinstance(value, float) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be within 0 through 1.")
        if any(type(getattr(self, name)) is not bool for name in ("language_match", "title_match", "entity_match")):
            raise TypeError("Page quality match flags must be booleans.")


@dataclass(frozen=True, slots=True)
class InjectionAssessment:
    risk_level: RiskLevel
    matched_categories: tuple[str, ...]
    suspicious_character_count: int
    suspicious_ratio: float

    def __post_init__(self) -> None:
        if not isinstance(self.risk_level, RiskLevel):
            raise TypeError("risk_level must be RiskLevel.")
        if not isinstance(self.matched_categories, tuple) or not all(
            isinstance(item, str) for item in self.matched_categories
        ):
            raise TypeError("matched_categories must be a tuple of strings.")
        if type(self.suspicious_character_count) is not int or self.suspicious_character_count < 0:
            raise ValueError("suspicious_character_count must be non-negative.")
        if not isinstance(self.suspicious_ratio, float) or not 0 <= self.suspicious_ratio <= 1:
            raise ValueError("suspicious_ratio must be within 0 through 1.")


@dataclass(frozen=True, slots=True)
class EvidencePassage:
    passage_id: str
    page_id: str
    citation_source_id: int
    sequence_number: int
    heading_path: tuple[str, ...]
    text: str
    relevance_score: float
    directly_extracted: bool
    injection_risk: RiskLevel
    character_count: int

    def __post_init__(self) -> None:
        for name in ("passage_id", "page_id", "text"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be non-blank.")
        if type(self.citation_source_id) is not int or self.citation_source_id <= 0:
            raise ValueError("citation_source_id must be positive.")
        if type(self.sequence_number) is not int or self.sequence_number <= 0:
            raise ValueError("sequence_number must be positive.")
        if self.passage_id != f"{self.citation_source_id}:p{self.sequence_number}":
            raise ValueError("passage_id must be deterministically derived from source and sequence.")
        if not isinstance(self.heading_path, tuple) or not all(isinstance(item, str) for item in self.heading_path):
            raise TypeError("heading_path must be a tuple of strings.")
        if not isinstance(self.relevance_score, float) or self.relevance_score < 0:
            raise ValueError("relevance_score must be non-negative.")
        if type(self.directly_extracted) is not bool or not isinstance(self.injection_risk, RiskLevel):
            raise TypeError("Evidence passage flags are invalid.")
        if type(self.character_count) is not int or self.character_count != len(self.text):
            raise ValueError("character_count must match passage text.")


@dataclass(frozen=True, slots=True)
class PageEvidenceSource:
    citation_source_id: int
    source_result_id: str
    title: str
    source_domain: str
    final_url: str
    page_id: str
    quality_level: QualityLevel
    published_at: datetime | None
    source_type: str = "unknown"
    updated_at: datetime | None = None
    date_confidence: DateConfidence = DateConfidence.UNAVAILABLE
    age_days: int | None = None
    temporal_status: TemporalStatus = TemporalStatus.UNDATED

    def __post_init__(self) -> None:
        if type(self.citation_source_id) is not int or self.citation_source_id <= 0:
            raise ValueError("citation_source_id must be positive.")
        for name in ("source_result_id", "title", "source_domain", "page_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be non-blank.")
        _safe_http_url(self.final_url, "final_url")
        if not isinstance(self.quality_level, QualityLevel):
            raise TypeError("quality_level must be QualityLevel.")
        if not isinstance(self.source_type, str) or not self.source_type:
            raise TypeError("source_type must be a non-blank string.")
        if self.published_at is not None:
            _aware(self.published_at, "published_at")
        if self.updated_at is not None:
            _aware(self.updated_at, "updated_at")
        if not isinstance(self.date_confidence, DateConfidence):
            raise TypeError("date_confidence must be DateConfidence.")
        if self.age_days is not None and (
            type(self.age_days) is not int or self.age_days < 0
        ):
            raise ValueError("age_days must be a non-negative integer or None.")
        if not isinstance(self.temporal_status, TemporalStatus):
            raise TypeError("temporal_status must be TemporalStatus.")


@dataclass(frozen=True, slots=True)
class PageEvidenceBundle:
    evidence_level: PageEvidenceLevel
    sources: tuple[PageEvidenceSource, ...]
    passages: tuple[EvidencePassage, ...]
    limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.evidence_level, PageEvidenceLevel):
            raise TypeError("evidence_level must be PageEvidenceLevel.")
        if not isinstance(self.sources, tuple) or not all(isinstance(item, PageEvidenceSource) for item in self.sources):
            raise TypeError("sources must contain PageEvidenceSource values.")
        if not isinstance(self.passages, tuple) or not all(isinstance(item, EvidencePassage) for item in self.passages):
            raise TypeError("passages must contain EvidencePassage values.")
        source_ids = {item.citation_source_id for item in self.sources}
        if any(item.citation_source_id not in source_ids for item in self.passages):
            raise ValueError("Every passage must belong to a bundled source.")
        if not isinstance(self.limitations, tuple) or not all(isinstance(item, str) for item in self.limitations):
            raise TypeError("limitations must be a tuple of strings.")
