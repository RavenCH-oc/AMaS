"""Qwen vision input and configuration errors without request payload data."""

from .base import LLMProviderError


class QwenConfigurationError(LLMProviderError):
    """Qwen environment or non-secret configuration is invalid."""


class QwenImageTooLargeError(LLMProviderError):
    """One raw image exceeds the configured Qwen limit."""


class QwenTotalImageSizeExceededError(LLMProviderError):
    """The raw image total exceeds the configured Qwen limit."""


class QwenDataUriTooLargeError(LLMProviderError):
    """One in-memory Qwen data URI exceeds the safe limit."""
