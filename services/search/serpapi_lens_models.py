"""Bounded, provider-neutral SerpApi Google Lens result values.

The values intentionally keep no thumbnails, image blobs, API redirects, or raw
payload. They are request-local normalised search hints for a later phase, not
entity-resolution evidence or final-answer claims.
"""

from __future__ import annotations

from dataclasses import dataclass

from .external_http_attempt import ExternalHttpAttempt


def _bounded_nonblank(value: object, field_name: str, *, maximum: int) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")
    normalized = " ".join(value.split())
    if not normalized or len(normalized) > maximum:
        raise ValueError(f"{field_name} must be a bounded non-blank string.")
    return normalized


@dataclass(frozen=True, slots=True)
class NormalizedLensVisualMatch:
    """One safe, bounded visual-match reference in original provider order."""

    position: int
    title: str
    source: str
    source_domain: str
    target_url: str
    exact_match: bool
    result_type: str

    def __post_init__(self) -> None:
        if type(self.position) is not int or self.position < 0:
            raise ValueError("position must be a non-negative integer.")
        for name, maximum in (
            ("title", 500),
            ("source", 300),
            ("source_domain", 255),
            ("target_url", 2_048),
            ("result_type", 80),
        ):
            _bounded_nonblank(getattr(self, name), name, maximum=maximum)
        if type(self.exact_match) is not bool:
            raise TypeError("exact_match must be a boolean.")


@dataclass(frozen=True, slots=True)
class SerpApiLensRelatedContent:
    """Small related-content pointer; its query is not emitted to logs or storage."""

    query: str
    target_domain: str | None

    def __post_init__(self) -> None:
        _bounded_nonblank(self.query, "query", maximum=500)
        if self.target_domain is not None:
            _bounded_nonblank(self.target_domain, "target_domain", maximum=255)


@dataclass(frozen=True, slots=True)
class SerpApiLensResult:
    """Normalized output of exactly one SerpApi Lens transport request."""

    search_status: str
    search_id: str | None
    duration_ms: int
    visual_matches: tuple[NormalizedLensVisualMatch, ...] = ()
    related_content: tuple[SerpApiLensRelatedContent, ...] = ()
    knowledge_graph_present: bool = False
    ai_overview_available: bool = False
    raw_visual_match_count: int = 0
    provider_available: bool = True
    search_invoked: bool = False
    http_attempted: bool = False
    http_attempts: tuple[ExternalHttpAttempt, ...] = ()
    retry_count: int = 0
    error_category: str | None = None
    unavailable_reason: str | None = None

    def __post_init__(self) -> None:
        _bounded_nonblank(self.search_status, "search_status", maximum=80)
        if self.search_id is not None:
            _bounded_nonblank(self.search_id, "search_id", maximum=160)
        if type(self.duration_ms) is not int or self.duration_ms < 0:
            raise ValueError("duration_ms must be a non-negative integer.")
        if not isinstance(self.visual_matches, tuple) or not all(
            isinstance(item, NormalizedLensVisualMatch) for item in self.visual_matches
        ):
            raise TypeError("visual_matches must contain NormalizedLensVisualMatch values.")
        if not isinstance(self.related_content, tuple) or not all(
            isinstance(item, SerpApiLensRelatedContent) for item in self.related_content
        ):
            raise TypeError("related_content must contain SerpApiLensRelatedContent values.")
        for name in (
            "knowledge_graph_present",
            "ai_overview_available",
            "provider_available",
            "search_invoked",
            "http_attempted",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a boolean.")
        if type(self.raw_visual_match_count) is not int or self.raw_visual_match_count < 0:
            raise ValueError("raw_visual_match_count must be a non-negative integer.")
        if not isinstance(self.http_attempts, tuple) or not all(
            isinstance(item, ExternalHttpAttempt) for item in self.http_attempts
        ):
            raise TypeError("http_attempts must contain ExternalHttpAttempt values.")
        if self.http_attempts and not self.http_attempted:
            raise ValueError("http_attempted must be true when HTTP attempts are present.")
        if type(self.retry_count) is not int or not 0 <= self.retry_count <= 1:
            raise ValueError("retry_count must be 0 or 1.")
        for name in ("error_category", "unavailable_reason"):
            value = getattr(self, name)
            if value is not None:
                _bounded_nonblank(value, name, maximum=120)
        if not self.provider_available and self.search_invoked:
            raise ValueError("An unavailable provider cannot report an invoked search.")

    @property
    def is_successful_response(self) -> bool:
        """True only after SerpApi returned a valid non-error JSON response."""
        return (
            self.provider_available
            and self.search_invoked
            and self.error_category in {None, "empty_result"}
        )

    @classmethod
    def unavailable(
        cls,
        *,
        reason: str,
        error_category: str | None = None,
        duration_ms: int = 0,
        retry_count: int = 0,
        http_attempted: bool = False,
        http_attempts: tuple[ExternalHttpAttempt, ...] = (),
    ) -> "SerpApiLensResult":
        return cls(
            search_status="unavailable",
            search_id=None,
            duration_ms=duration_ms,
            provider_available=False,
            search_invoked=False,
            retry_count=retry_count,
            http_attempted=http_attempted,
            http_attempts=http_attempts,
            error_category=error_category or reason,
            unavailable_reason=reason,
        )
