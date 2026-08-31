"""Provider-neutral, request-local reverse image search contract.

This module deliberately contains no HTTP client or vendor integration.  It
defines the contract implemented by optional provider adapters; the safe
default never transmits image bytes anywhere.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

from .external_http_attempt import ExternalHttpAttempt


class ReverseImageSearchAvailability(str, Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


def _nonblank(value: str, field_name: str, *, maximum: int) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{field_name} must be a bounded non-blank string.")


@dataclass(frozen=True, slots=True)
class VisuallySimilarResult:
    """A provider-normalized similar-page result, never evidence by itself."""

    result_id: str
    title: str
    page_url: str
    source_domain: str
    similarity_score: float

    def __post_init__(self) -> None:
        _nonblank(self.result_id, "result_id", maximum=128)
        _nonblank(self.title, "title", maximum=500)
        _nonblank(self.page_url, "page_url", maximum=2_048)
        _nonblank(self.source_domain, "source_domain", maximum=255)
        if type(self.similarity_score) not in (int, float) or not 0 <= float(self.similarity_score) <= 1:
            raise ValueError("similarity_score must be from 0 through 1.")


@dataclass(frozen=True, slots=True)
class ReverseImageEntityHint:
    """A candidate hint extracted from reverse search, never a final claim."""

    name: str
    score: float
    source_kind: str

    def __post_init__(self) -> None:
        _nonblank(self.name, "name", maximum=500)
        if type(self.score) not in (int, float) or not 0 <= float(self.score) <= 1:
            raise ValueError("score must be from 0 through 1.")
        if self.source_kind not in {"best_guess_label", "web_entity", "matching_page_title"}:
            raise ValueError("source_kind is invalid.")


@dataclass(frozen=True, slots=True)
class ReverseImageMatchingPage:
    """A page candidate kept for later URL-safe verification only."""

    url: str
    page_title: str | None
    source_domain: str

    def __post_init__(self) -> None:
        _nonblank(self.url, "url", maximum=2_048)
        _nonblank(self.source_domain, "source_domain", maximum=255)
        if self.page_title is not None and (
            not isinstance(self.page_title, str) or len(self.page_title) > 500
        ):
            raise ValueError("page_title must be a bounded string or None.")


@dataclass(frozen=True, slots=True)
class ReverseImageSearchResponse:
    availability: ReverseImageSearchAvailability
    provider_name: str
    results: tuple[VisuallySimilarResult, ...] = ()
    entity_hints: tuple[ReverseImageEntityHint, ...] = ()
    matching_pages: tuple[ReverseImageMatchingPage, ...] = ()
    full_matching_images: tuple[str, ...] = ()
    partial_matching_images: tuple[str, ...] = ()
    visually_similar_images: tuple[str, ...] = ()
    best_guess_labels: tuple[str, ...] = ()
    retry_count: int = 0
    error_category: str | None = None
    duration_ms: int | None = None
    unavailable_reason: str | None = None
    http_attempted: bool = False
    http_attempts: tuple[ExternalHttpAttempt, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.availability, ReverseImageSearchAvailability):
            raise TypeError("availability must be ReverseImageSearchAvailability.")
        _nonblank(self.provider_name, "provider_name", maximum=80)
        if not isinstance(self.results, tuple) or not all(
            isinstance(item, VisuallySimilarResult) for item in self.results
        ):
            raise TypeError("results must contain VisuallySimilarResult values.")
        if not isinstance(self.entity_hints, tuple) or not all(
            isinstance(item, ReverseImageEntityHint) for item in self.entity_hints
        ):
            raise TypeError("entity_hints must contain ReverseImageEntityHint values.")
        if not isinstance(self.matching_pages, tuple) or not all(
            isinstance(item, ReverseImageMatchingPage) for item in self.matching_pages
        ):
            raise TypeError("matching_pages must contain ReverseImageMatchingPage values.")
        for name in (
            "full_matching_images", "partial_matching_images",
            "visually_similar_images", "best_guess_labels",
        ):
            value = getattr(self, name)
            if not isinstance(value, tuple) or not all(
                isinstance(item, str) and item.strip() for item in value
            ):
                raise TypeError(f"{name} must contain non-blank strings.")
        if type(self.retry_count) is not int or not 0 <= self.retry_count <= 1:
            raise ValueError("retry_count must be 0 or 1.")
        if self.error_category is not None:
            _nonblank(self.error_category, "error_category", maximum=80)
        if self.duration_ms is not None and (
            type(self.duration_ms) is not int or self.duration_ms < 0
        ):
            raise ValueError("duration_ms must be non-negative or None.")
        if self.unavailable_reason is not None:
            _nonblank(self.unavailable_reason, "unavailable_reason", maximum=120)
        if type(self.http_attempted) is not bool:
            raise TypeError("http_attempted must be a boolean.")
        if not isinstance(self.http_attempts, tuple) or not all(
            isinstance(item, ExternalHttpAttempt) for item in self.http_attempts
        ):
            raise TypeError("http_attempts must contain ExternalHttpAttempt values.")
        if self.http_attempts and not self.http_attempted:
            raise ValueError("http_attempted must be true when HTTP attempts are present.")
        if self.availability is ReverseImageSearchAvailability.UNAVAILABLE and any((
            self.results, self.entity_hints, self.matching_pages,
            self.full_matching_images, self.partial_matching_images,
            self.visually_similar_images, self.best_guess_labels,
        )):
            raise ValueError("An unavailable reverse image search response cannot include results.")

    @classmethod
    def unavailable(
        cls, *, provider_name: str = "unavailable", reason: str = "not_configured",
        error_category: str | None = None, retry_count: int = 0,
        duration_ms: int | None = None, http_attempted: bool = False,
        http_attempts: tuple[ExternalHttpAttempt, ...] = (),
    ) -> "ReverseImageSearchResponse":
        return cls(
            availability=ReverseImageSearchAvailability.UNAVAILABLE,
            provider_name=provider_name,
            results=(),
            unavailable_reason=reason,
            error_category=error_category,
            retry_count=retry_count,
            duration_ms=duration_ms,
            http_attempted=http_attempted,
            http_attempts=http_attempts,
        )


class ReverseImageSearchProvider(ABC):
    """One bounded reverse-image request; implementations must not retry forever."""

    provider_name: str

    @property
    @abstractmethod
    def available(self) -> bool:
        """Whether this process may submit a reverse-image request now."""

    @abstractmethod
    async def search(
        self, image_bytes: bytes, media_type: str, max_results: int
    ) -> ReverseImageSearchResponse:
        """Return normalized visually similar pages for one validated image."""


class UnavailableReverseImageSearchProvider(ReverseImageSearchProvider):
    """Safe default used when reverse image search is not configured."""

    provider_name = "unavailable"

    @property
    def available(self) -> bool:
        return False

    async def search(
        self, image_bytes: bytes, media_type: str, max_results: int
    ) -> ReverseImageSearchResponse:
        del image_bytes, media_type, max_results
        return ReverseImageSearchResponse.unavailable(
            provider_name=self.provider_name,
            reason="not_configured",
        )
