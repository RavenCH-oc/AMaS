"""Safe, provider-neutral categories for user-facing provider failures."""

from enum import Enum

from services.llm.deepseek import (
    DeepSeekAuthenticationError,
    DeepSeekConnectionError,
    DeepSeekInsufficientBalanceError,
    DeepSeekRateLimitError,
    DeepSeekTimeoutError,
)
from services.llm.provider_errors import (
    ProviderAuthenticationError,
    ProviderBadRequestError,
    ProviderConnectionError,
    ProviderPermissionError,
    ProviderRateLimitError,
    ProviderServerError,
    ProviderTimeoutError,
)


class ProviderFailureCode(str, Enum):
    RATE_LIMITED = "rate_limited"
    QUOTA_EXHAUSTED = "quota_exhausted"
    BILLING_DISABLED = "billing_disabled"
    AUTHENTICATION_FAILED = "authentication_failed"
    INVALID_REQUEST = "invalid_request"
    TIMEOUT = "timeout"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    NETWORK_ERROR = "network_error"
    CONTENT_REJECTED = "content_rejected"
    UNKNOWN_PROVIDER_ERROR = "unknown_provider_error"


def classify_provider_failure(error: BaseException) -> ProviderFailureCode:
    """Classify trusted exception types only; never inspect a provider body."""
    if isinstance(error, DeepSeekInsufficientBalanceError):
        return ProviderFailureCode.QUOTA_EXHAUSTED
    if isinstance(error, (DeepSeekAuthenticationError, ProviderAuthenticationError, ProviderPermissionError)):
        return ProviderFailureCode.AUTHENTICATION_FAILED
    if isinstance(error, (DeepSeekRateLimitError, ProviderRateLimitError)):
        return ProviderFailureCode.RATE_LIMITED
    if isinstance(error, (DeepSeekTimeoutError, ProviderTimeoutError)):
        return ProviderFailureCode.TIMEOUT
    if isinstance(error, (DeepSeekConnectionError, ProviderConnectionError)):
        return ProviderFailureCode.NETWORK_ERROR
    if isinstance(error, ProviderBadRequestError):
        return ProviderFailureCode.INVALID_REQUEST
    if isinstance(error, ProviderServerError):
        return ProviderFailureCode.PROVIDER_UNAVAILABLE
    return ProviderFailureCode.UNKNOWN_PROVIDER_ERROR
