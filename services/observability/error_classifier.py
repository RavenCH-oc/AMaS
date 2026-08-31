"""Content-free, provider-neutral error categorization for metrics and health."""

import asyncio
import sqlite3
from enum import Enum

from services.llm.deepseek import (
    DeepSeekAPIError,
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
from services.llm.provider_error_classification import ProviderFailureCode, classify_provider_failure
from services.usage.provider_concurrency import ProviderQueueTimeoutError
from services.usage.sqlite_usage_repository import UsageRepositoryError
from services.search.brave_errors import (
    SearchAuthenticationError, SearchBadRequestError, SearchConnectionError,
    SearchPermissionError, SearchRateLimitError, SearchServerError, SearchTimeoutError,
)


class ErrorCategory(str, Enum):
    DISCORD_TRANSIENT = "DISCORD_TRANSIENT"
    DISCORD_PERMISSION = "DISCORD_PERMISSION"
    PROVIDER_AUTH = "PROVIDER_AUTH"
    PROVIDER_PERMISSION = "PROVIDER_PERMISSION"
    PROVIDER_RATE_LIMIT = "PROVIDER_RATE_LIMIT"
    PROVIDER_TIMEOUT = "PROVIDER_TIMEOUT"
    PROVIDER_CONNECTION = "PROVIDER_CONNECTION"
    PROVIDER_SERVER = "PROVIDER_SERVER"
    PROVIDER_BAD_REQUEST = "PROVIDER_BAD_REQUEST"
    DATABASE = "DATABASE"
    VALIDATION = "VALIDATION"
    RATE_LIMITED = "RATE_LIMITED"
    QUOTA_DENIED = "QUOTA_DENIED"
    QUEUE_TIMEOUT = "QUEUE_TIMEOUT"
    INTERNAL = "INTERNAL"


class ErrorClassifier:
    """Map trusted exception types and status metadata; never inspect user text."""

    @staticmethod
    def classify(error: BaseException) -> ErrorCategory:
        provider_code = classify_provider_failure(error)
        if provider_code is ProviderFailureCode.QUOTA_EXHAUSTED:
            return ErrorCategory.QUOTA_DENIED
        name = type(error).__name__
        status = getattr(error, "status", getattr(error, "status_code", None))
        if status == 503:
            return ErrorCategory.DISCORD_TRANSIENT
        if name in {"Forbidden", "MissingPermissions"}:
            return ErrorCategory.DISCORD_PERMISSION
        if isinstance(error, (UsageRepositoryError, sqlite3.Error)):
            return ErrorCategory.DATABASE
        if isinstance(error, (DeepSeekAuthenticationError, ProviderAuthenticationError, SearchAuthenticationError)):
            return ErrorCategory.PROVIDER_AUTH
        if isinstance(error, (ProviderPermissionError, SearchPermissionError)):
            return ErrorCategory.PROVIDER_PERMISSION
        if isinstance(error, (DeepSeekRateLimitError, ProviderRateLimitError, SearchRateLimitError)):
            return ErrorCategory.PROVIDER_RATE_LIMIT
        if isinstance(error, (DeepSeekTimeoutError, ProviderTimeoutError, SearchTimeoutError, asyncio.TimeoutError)):
            return ErrorCategory.PROVIDER_TIMEOUT
        if isinstance(error, (DeepSeekConnectionError, ProviderConnectionError, SearchConnectionError)):
            return ErrorCategory.PROVIDER_CONNECTION
        if isinstance(error, (DeepSeekAPIError, DeepSeekInsufficientBalanceError, ProviderServerError, SearchServerError)):
            return ErrorCategory.PROVIDER_SERVER
        if isinstance(error, (ProviderBadRequestError, SearchBadRequestError)):
            return ErrorCategory.PROVIDER_BAD_REQUEST
        if isinstance(error, ProviderQueueTimeoutError) or name in {
            "ProviderQueueTimeoutChatError",
        }:
            return ErrorCategory.QUEUE_TIMEOUT
        if name == "RateLimitedChatError":
            return ErrorCategory.RATE_LIMITED
        if name in {"DailyImageQuotaExceededError", "CostLimitExceededError"}:
            return ErrorCategory.QUOTA_DENIED
        if name.endswith("ValidationError") or name in {
            "UserInputTooLargeError",
            "PromptTooLargeError",
        }:
            return ErrorCategory.VALIDATION
        return ErrorCategory.INTERNAL
