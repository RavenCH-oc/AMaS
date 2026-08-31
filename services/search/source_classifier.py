"""Small deterministic metadata classifier; it never asserts a source is true."""

from urllib.parse import urlsplit

from services.config_loader import SearchSourcePreferences

from .models import SourceType


class SourceClassifier:
    """Classify explicit domain/path signals without a subjective site ranking."""

    def __init__(self, preferences: SearchSourcePreferences) -> None:
        if not isinstance(preferences, SearchSourcePreferences):
            raise TypeError("preferences must be SearchSourcePreferences.")
        self._preferences = preferences

    def is_blocked(self, domain: str) -> bool:
        return any(_matches_domain(domain, candidate) for candidate in self._preferences.blocked_domains)

    def is_low_quality(self, domain: str) -> bool:
        return any(_matches_domain(domain, candidate) for candidate in self._preferences.low_quality_domains)

    def classify(self, domain: str, url: str) -> SourceType:
        normalized = domain.casefold().rstrip(".")
        if any(
            _matches_domain(normalized, candidate)
            for candidate in self._preferences.official_domains
        ):
            return SourceType.OFFICIAL
        if normalized.endswith(".gov") or ".gov." in normalized:
            return SourceType.GOVERNMENT
        path = urlsplit(url).path.casefold()
        if "/docs/" in path or path.startswith("/docs") or "/documentation/" in path:
            return SourceType.DOCUMENTATION
        if normalized.endswith(".edu") or ".edu." in normalized:
            return SourceType.ACADEMIC
        if any(token in normalized for token in ("forum.", "community.", "reddit.com", "stackoverflow.com")):
            return SourceType.COMMUNITY
        if any(token in normalized for token in ("news", "times", "post", "reuters", "bbc")):
            return SourceType.NEWS
        return SourceType.UNKNOWN


def _matches_domain(domain: str, configured: str) -> bool:
    """Exact-domain or dot-boundary subdomain matching; wildcards are rejected in config."""
    return domain == configured or domain.endswith(f".{configured}")
