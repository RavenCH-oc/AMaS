"""Sanitized provider errors that are safe for upper-layer error handling."""

from .base import LLMProviderError


class ProviderAuthenticationError(LLMProviderError):
    """Provider credentials were rejected without exposing credential values."""


class ProviderPermissionError(LLMProviderError):
    """Provider access was denied without exposing request details."""


class ProviderRateLimitError(LLMProviderError):
    """Provider rate limit was reached; this phase performs no retry."""


class ProviderTimeoutError(LLMProviderError):
    """Provider request exceeded its configured timeout."""


class ProviderConnectionError(LLMProviderError):
    """Provider endpoint could not be reached."""


class ProviderBadRequestError(LLMProviderError):
    """Provider rejected a request without surfacing its body."""


class ProviderServerError(LLMProviderError):
    """Provider encountered a server-side failure without retry."""


class EmptyProviderResponseError(LLMProviderError):
    """Provider returned no usable final response text."""


class ProviderResponseSchemaError(LLMProviderError):
    """Provider response did not contain the expected final text shape."""


class ProviderCallNotAttemptedError(LLMProviderError):
    """A local admission guard prevented an outbound provider call.

    This type is intentionally separate from a provider transport failure so
    usage accounting does not consume an operation identity for a circuit-open
    or otherwise locally rejected request.
    """
