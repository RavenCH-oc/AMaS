"""Provider-independent AMaS research foundation."""

from .errors import (
    ResearchAuthenticationError,
    ResearchConfigurationError,
    ResearchError,
    ResearchFailureClass,
    ResearchInvalidRequestError,
    ResearchMalformedResponseError,
    ResearchRateLimitError,
    ResearchTimeoutError,
    ResearchTransientError,
)
from .models import ResearchCitation, ResearchRequest, ResearchResult, ResearchSource
from .provider import ResearchProvider
from .service import ResearchService

__all__ = [
    "ResearchAuthenticationError",
    "ResearchCitation",
    "ResearchConfigurationError",
    "ResearchError",
    "ResearchFailureClass",
    "ResearchInvalidRequestError",
    "ResearchMalformedResponseError",
    "ResearchProvider",
    "ResearchRateLimitError",
    "ResearchRequest",
    "ResearchResult",
    "ResearchService",
    "ResearchSource",
    "ResearchTimeoutError",
    "ResearchTransientError",
]
