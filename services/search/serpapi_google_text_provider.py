"""Optional, bounded SerpApi Google fallback for lyric-source lookup only."""

from __future__ import annotations

import asyncio
import html
import logging
import os
import re
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from urllib.parse import urlsplit

import httpx

from services.config_loader import LyricsSecondaryProviderSettings

from .models import SearchExecutionContext, SearchQuery, SearchResponse, SearchResultItem


logger = logging.getLogger(__name__)
_ENDPOINT = "https://serpapi.com/search.json"
_TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})
_HTML_TAG = re.compile(r"<[^>]*>")


class SerpApiGoogleTextSearchError(RuntimeError):
    """Safe provider error; its category contains no request or response content."""

    def __init__(self, category: str) -> None:
        super().__init__("SerpApi Google text search failed.")
        self.error_category = category


class SerpApiGoogleTextProvider:
    """One literal lyric query at a time, using the existing SerpApi key."""

    provider_name = "serpapi_google"

    def __init__(
        self,
        settings: LyricsSecondaryProviderSettings,
        *,
        api_key: str | None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not isinstance(settings, LyricsSecondaryProviderSettings):
            raise TypeError("settings must be LyricsSecondaryProviderSettings.")
        self._settings = settings
        self._api_key = api_key.strip() if isinstance(api_key, str) else ""
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(settings.timeout_seconds), trust_env=False
        )
        self._owns_client = client is None
        self._closed = False

    @classmethod
    def from_environment(
        cls,
        settings: LyricsSecondaryProviderSettings,
        *,
        environment: Mapping[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> "SerpApiGoogleTextProvider":
        source = os.environ if environment is None else environment
        return cls(settings, api_key=source.get("SERPAPI_API_KEY"), client=client)

    @property
    def available(self) -> bool:
        return bool(self._settings.enabled and self._api_key and not self._closed)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_client:
            await self._client.aclose()

    async def search(
        self, query: SearchQuery, context: SearchExecutionContext
    ) -> SearchResponse:
        """Issue one normal (not pre-encoded) Google query with one retry bound."""
        del context
        if not self._settings.enabled or not self._api_key:
            raise SerpApiGoogleTextSearchError("missing_api_key")
        if self._closed:
            raise SerpApiGoogleTextSearchError("transport_error")
        started = time.monotonic()
        retries = 0
        while True:
            try:
                response = await self._client.get(
                    _ENDPOINT,
                    params={
                        "engine": "google",
                        "q": query.text,
                        "safe": self._settings.safe,
                        "gl": self._settings.country.casefold(),
                        "hl": self._settings.language,
                        "api_key": self._api_key,
                    },
                    timeout=self._settings.timeout_seconds,
                )
            except httpx.TimeoutException:
                category = "timeout"
                response = None
            except httpx.RequestError:
                category = "transport_error"
                response = None
            else:
                category = None
            if response is None:
                if retries < self._retry_limit:
                    retries += 1
                    continue
                raise SerpApiGoogleTextSearchError(category or "transport_error")
            if response.status_code in _TRANSIENT_STATUSES:
                if retries < self._retry_limit:
                    retries += 1
                    continue
                raise SerpApiGoogleTextSearchError(
                    "rate_limited" if response.status_code == 429 else "provider_5xx"
                )
            if not 200 <= response.status_code <= 299:
                raise SerpApiGoogleTextSearchError(_http_error_category(response.status_code))
            try:
                payload = response.json()
            except (ValueError, TypeError) as error:
                raise SerpApiGoogleTextSearchError("invalid_json") from error
            if not isinstance(payload, Mapping):
                raise SerpApiGoogleTextSearchError("malformed_response")
            if payload.get("error") is not None:
                raise SerpApiGoogleTextSearchError(_payload_error_category(payload))
            metadata = payload.get("search_metadata")
            if not isinstance(metadata, Mapping):
                raise SerpApiGoogleTextSearchError("malformed_response")
            status = metadata.get("status")
            if not isinstance(status, str) or status.casefold() in {"error", "failed"}:
                raise SerpApiGoogleTextSearchError("search_failed")
            items = _normalize_organic_results(payload.get("organic_results"), query)
            return SearchResponse(
                query=query,
                items=items,
                provider_name=self.provider_name,
                request_duration_ms=max(0, round((time.monotonic() - started) * 1000)),
                success=True,
                error_code="empty_result" if not items else None,
            )

    @property
    def _retry_limit(self) -> int:
        return min(self._settings.max_retries, 1)


def _normalize_organic_results(
    raw: object, query: SearchQuery,
) -> tuple[SearchResultItem, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise SerpApiGoogleTextSearchError("malformed_response")
    items: list[SearchResultItem] = []
    for index, result in enumerate(raw, start=1):
        if not isinstance(result, Mapping):
            continue
        position = result.get("position")
        rank = position if type(position) is int and position >= 1 else index
        title = _clean_text(result.get("title"), 500)
        url = _safe_url(result.get("link"))
        if title is None or url is None:
            continue
        domain = _domain(url)
        if domain is None:
            continue
        snippet = _clean_text(result.get("snippet"), 2_000) or ""
        result_id = _clean_text(result.get("result_id"), 256) or f"serpapi-google-{rank}"
        items.append(SearchResultItem(
            result_id=result_id,
            title=title,
            url=url,
            snippet=snippet,
            source_domain=domain,
            published_at=None,
            retrieved_at_utc=datetime.now(timezone.utc),
            rank=rank,
            source_type="unknown",
            provider_name=SerpApiGoogleTextProvider.provider_name,
            originating_query_index=query.priority,
            result_type="organic",
        ))
    return tuple(items)


def _clean_text(value: object, maximum: int) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = html.unescape(_HTML_TAG.sub(" ", value))
    normalized = " ".join(normalized.split())
    return normalized if normalized and len(normalized) <= maximum else None


def _safe_url(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip() or len(value) > 2_048:
        return None
    try:
        parsed = urlsplit(value.strip())
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    if parsed.username or parsed.password:
        return None
    return value.strip()


def _domain(value: str) -> str | None:
    try:
        host = urlsplit(value).hostname
    except ValueError:
        return None
    return host.casefold().rstrip(".") if host else None


def _http_error_category(status: int) -> str:
    if status in {401, 403}:
        return "authentication_error"
    if status == 402:
        return "quota_exceeded"
    if status == 429:
        return "rate_limited"
    if 500 <= status <= 599:
        return "provider_5xx"
    return "provider_4xx"


def _payload_error_category(payload: Mapping[str, object]) -> str:
    error = payload.get("error")
    if isinstance(error, str):
        lowered = error.casefold()
        if "quota" in lowered or "credit" in lowered:
            return "quota_exceeded"
        if "api key" in lowered or "auth" in lowered:
            return "authentication_error"
    return "search_failed"
