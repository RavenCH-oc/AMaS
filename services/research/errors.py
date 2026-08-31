"""Provider-independent failures for the AMaS research boundary."""

from __future__ import annotations

from enum import StrEnum


class ResearchFailureClass(StrEnum):
    """Stable failure categories exposed to application policy."""

    CONFIGURATION = "configuration"
    AUTHENTICATION = "authentication"
    INVALID_REQUEST = "invalid_request"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    TRANSIENT = "transient"
    MALFORMED_RESPONSE = "malformed_response"


class ResearchError(RuntimeError):
    """Safe application-facing research failure."""

    failure_class = ResearchFailureClass.TRANSIENT


class ResearchConfigurationError(ResearchError):
    failure_class = ResearchFailureClass.CONFIGURATION


class ResearchAuthenticationError(ResearchError):
    failure_class = ResearchFailureClass.AUTHENTICATION


class ResearchInvalidRequestError(ResearchError):
    failure_class = ResearchFailureClass.INVALID_REQUEST


class ResearchRateLimitError(ResearchError):
    failure_class = ResearchFailureClass.RATE_LIMIT


class ResearchTimeoutError(ResearchError):
    failure_class = ResearchFailureClass.TIMEOUT


class ResearchTransientError(ResearchError):
    failure_class = ResearchFailureClass.TRANSIENT


class ResearchMalformedResponseError(ResearchError):
    failure_class = ResearchFailureClass.MALFORMED_RESPONSE
