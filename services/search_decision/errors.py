"""Content-free failures for the isolated search-decision boundary."""

from __future__ import annotations

from enum import StrEnum


class SearchDecisionClassifierFailure(StrEnum):
    CONFIGURATION = "configuration"
    AUTHENTICATION = "authentication"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    PROVIDER_ERROR = "provider_error"
    EMPTY_RESPONSE = "empty_response"
    INVALID_OUTPUT = "invalid_output"


class SearchDecisionClassifierError(RuntimeError):
    """Safe classifier failure that never retains provider or request content."""

    def __init__(self, failure: SearchDecisionClassifierFailure) -> None:
        if not isinstance(failure, SearchDecisionClassifierFailure):
            raise TypeError("failure must be a SearchDecisionClassifierFailure")
        self.failure = failure
        super().__init__(f"Search-decision classifier failed ({failure.value}).")


class RequiredSearchQueryResolutionError(RuntimeError):
    """A required search query could not be safely resolved from bounded context."""

    def __init__(self, reason: str = "unresolved_required_query") -> None:
        if reason not in {
            "missing_context",
            "classifier_failure",
            "classifier_downgrade",
            "classifier_unresolved",
        }:
            raise ValueError("unknown required-query resolution reason")
        self.reason = reason
        super().__init__(f"Required search query resolution failed ({reason}).")
