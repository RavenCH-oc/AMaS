"""Content-free accounting contract for one external HTTP transport attempt.

This module deliberately carries no request, response, URL, query, image, or
credential data.  It lets providers preserve the billable transport boundary
even when response parsing or normalisation later fails.
"""

from __future__ import annotations

from dataclasses import dataclass


_OUTCOMES = frozenset({"success", "provider_error", "timeout"})


@dataclass(frozen=True, slots=True)
class ExternalHttpAttempt:
    """One completed outbound HTTP attempt, suitable for usage accounting."""

    attempt_index: int
    outcome: str
    error_category: str | None
    duration_ms: int | None
    result_count: int
    usable_result_count: int

    def __post_init__(self) -> None:
        if type(self.attempt_index) is not int or self.attempt_index < 1:
            raise ValueError("attempt_index must be a positive integer.")
        if self.outcome not in _OUTCOMES:
            raise ValueError("outcome must be success, provider_error, or timeout.")
        if self.error_category is not None and (
            not isinstance(self.error_category, str)
            or not self.error_category.strip()
            or len(self.error_category) > 120
        ):
            raise ValueError("error_category must be a bounded non-blank string or None.")
        if self.duration_ms is not None and (
            type(self.duration_ms) is not int or self.duration_ms < 0
        ):
            raise ValueError("duration_ms must be non-negative or None.")
        for name in ("result_count", "usable_result_count"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")


class ExternalProviderCallAttemptedError(RuntimeError):
    """Explicit provider-to-coordinator contract for post-HTTP failures."""

    http_attempted = True

    def __init__(
        self,
        *,
        http_attempts: tuple[ExternalHttpAttempt, ...],
        error_category: str = "internal_response_processing_error",
    ) -> None:
        if not http_attempts:
            raise ValueError("Attempted provider errors require at least one HTTP attempt.")
        if not isinstance(http_attempts, tuple) or not all(
            isinstance(item, ExternalHttpAttempt) for item in http_attempts
        ):
            raise TypeError("http_attempts must be ExternalHttpAttempt values.")
        self.http_attempts = http_attempts
        self.error_category = error_category
        super().__init__("External provider response processing failed after HTTP attempt.")
