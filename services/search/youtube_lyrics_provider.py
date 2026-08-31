"""Small, bounded YouTube Data API v3 adapter for lyric metadata fallback.

The adapter intentionally exposes only ``search.list`` and ``videos.list``.
It never fetches YouTube HTML, captions, media, thumbnails, or redirects.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final

import httpx

from services.config_loader import LyricsYouTubeDescriptionFallbackSettings


logger = logging.getLogger(__name__)
_SEARCH_ENDPOINT: Final = "https://www.googleapis.com/youtube/v3/search"
_VIDEOS_ENDPOINT: Final = "https://www.googleapis.com/youtube/v3/videos"
_TRANSIENT_STATUSES: Final = frozenset({429, 500, 502, 503, 504})


class YouTubeLyricsProviderError(RuntimeError):
    """Safe category-only error; provider response content is never retained."""

    def __init__(self, category: str) -> None:
        super().__init__("YouTube lyric metadata lookup failed.")
        self.error_category = category


@dataclass(frozen=True, slots=True)
class YouTubeVideoCandidate:
    video_id: str
    channel_id: str | None
    channel_title: str | None
    title: str | None
    official_channel: bool = False


@dataclass(frozen=True, slots=True)
class YouTubeVideoMetadata:
    video_id: str
    title: str
    description: str
    channel_id: str | None
    channel_title: str | None
    published_at: str | None
    tags: tuple[str, ...]
    default_language: str | None
    official_channel: bool = False


class YouTubeDataApiProvider:
    """Asynchronous REST client with finite retry and bounded in-memory metadata cache."""

    provider_name = "youtube_data_api"

    def __init__(
        self,
        settings: LyricsYouTubeDescriptionFallbackSettings,
        *,
        api_key: str | None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not isinstance(settings, LyricsYouTubeDescriptionFallbackSettings):
            raise TypeError("settings must be LyricsYouTubeDescriptionFallbackSettings.")
        self._settings = settings
        self._api_key = api_key.strip() if isinstance(api_key, str) else ""
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(settings.timeout_seconds), trust_env=False
        )
        self._owns_client = client is None
        self._closed = False
        self._search_cache: dict[tuple[str, str | None], tuple[float, tuple[YouTubeVideoCandidate, ...]]] = {}
        self._metadata_cache: dict[tuple[str, ...], tuple[float, tuple[YouTubeVideoMetadata, ...]]] = {}

    @classmethod
    def from_environment(
        cls,
        settings: LyricsYouTubeDescriptionFallbackSettings,
        *,
        environment: Mapping[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> "YouTubeDataApiProvider":
        source = os.environ if environment is None else environment
        return cls(settings, api_key=source.get("YOUTUBE_DATA_API_KEY"), client=client)

    @property
    def available(self) -> bool:
        return bool(self._settings.enabled and self._api_key and not self._closed)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_client:
            await self._client.aclose()

    async def search_videos(
        self,
        query: str,
        *,
        max_results: int = 10,
        channel_id: str | None = None,
        relevance_language: str | None = None,
        region_code: str = "TW",
    ) -> tuple[YouTubeVideoCandidate, ...]:
        """Run one literal video search without logging the query or request URL."""
        self._ensure_available()
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be non-blank.")
        if type(max_results) is not int or not 1 <= max_results <= 10:
            raise ValueError("max_results must be from 1 through 10.")
        if not isinstance(region_code, str) or len(region_code) != 2:
            raise ValueError("region_code must be a two-letter code.")
        normalized_channel = channel_id.strip() if isinstance(channel_id, str) and channel_id.strip() else None
        cache_key = (query, normalized_channel)
        cached = self._search_cache.get(cache_key)
        if cached is not None and not self._cache_expired(cached[0]):
            return cached[1]

        parameters: dict[str, str | int] = {
            "part": "snippet",
            "q": query,
            "type": "video",
            "order": "relevance",
            "maxResults": max_results,
            "regionCode": region_code.upper(),
            "key": self._api_key,
        }
        if normalized_channel is not None:
            parameters["channelId"] = normalized_channel
        if isinstance(relevance_language, str) and len(relevance_language) == 2 and relevance_language.isalpha():
            parameters["relevanceLanguage"] = relevance_language.casefold()
        payload = await self._request_json(_SEARCH_ENDPOINT, parameters)
        raw_items = payload.get("items")
        if not isinstance(raw_items, list):
            raise YouTubeLyricsProviderError("malformed_response")
        values: list[YouTubeVideoCandidate] = []
        for item in raw_items:
            if not isinstance(item, Mapping):
                continue
            identifier = item.get("id")
            snippet = item.get("snippet")
            if not isinstance(identifier, Mapping) or not isinstance(snippet, Mapping):
                continue
            video_id = _bounded_string(identifier.get("videoId"), 128)
            if video_id is None:
                continue
            values.append(YouTubeVideoCandidate(
                video_id=video_id,
                channel_id=_bounded_string(snippet.get("channelId"), 128),
                channel_title=_bounded_string(snippet.get("channelTitle"), 256),
                title=_bounded_string(snippet.get("title"), 500),
            ))
        result = _unique_candidates(values, maximum=self._settings.max_candidate_videos)
        self._search_cache[cache_key] = (time.monotonic(), result)
        return result

    async def get_video_metadata(
        self, video_ids: Sequence[str],
    ) -> tuple[YouTubeVideoMetadata, ...]:
        """Fetch a de-duplicated candidate batch using ``videos.list`` only."""
        self._ensure_available()
        ids = tuple(dict.fromkeys(
            item.strip() for item in video_ids
            if isinstance(item, str) and item.strip()
        ))[:self._settings.max_candidate_videos]
        if not ids:
            return ()
        cached = self._metadata_cache.get(ids)
        if cached is not None and not self._cache_expired(cached[0]):
            return cached[1]
        payload = await self._request_json(
            _VIDEOS_ENDPOINT,
            {"part": "snippet", "id": ",".join(ids), "key": self._api_key},
        )
        raw_items = payload.get("items")
        if not isinstance(raw_items, list):
            raise YouTubeLyricsProviderError("malformed_response")
        values: list[YouTubeVideoMetadata] = []
        for item in raw_items:
            if not isinstance(item, Mapping):
                continue
            video_id = _bounded_string(item.get("id"), 128)
            snippet = item.get("snippet")
            if video_id is None or not isinstance(snippet, Mapping):
                continue
            title = _bounded_string(snippet.get("title"), 500)
            description = _bounded_string(snippet.get("description"), 10_000)
            if title is None or description is None:
                continue
            tags_value = snippet.get("tags")
            tags = tuple(
                value for value in tags_value[:20]
                if isinstance(value, str) and value.strip() and len(value) <= 160
            ) if isinstance(tags_value, list) else ()
            values.append(YouTubeVideoMetadata(
                video_id=video_id,
                title=title,
                description=description,
                channel_id=_bounded_string(snippet.get("channelId"), 128),
                channel_title=_bounded_string(snippet.get("channelTitle"), 256),
                published_at=_bounded_string(snippet.get("publishedAt"), 64),
                tags=tags,
                default_language=_bounded_string(snippet.get("defaultLanguage"), 32),
            ))
        result = tuple(values)
        self._metadata_cache[ids] = (time.monotonic(), result)
        return result

    async def _request_json(
        self, endpoint: str, parameters: Mapping[str, str | int],
    ) -> Mapping[str, object]:
        retries = 0
        while True:
            try:
                response = await self._client.get(
                    endpoint, params=parameters, timeout=self._settings.timeout_seconds,
                )
            except httpx.TimeoutException as error:
                category = "timeout"
                response = None
            except httpx.RequestError as error:
                category = "transport_error"
                response = None
            else:
                category = None
            if response is None:
                if retries < 1:
                    retries += 1
                    continue
                raise YouTubeLyricsProviderError(category or "transport_error") from error
            if response.status_code in _TRANSIENT_STATUSES:
                if retries < 1:
                    retries += 1
                    continue
                raise YouTubeLyricsProviderError(
                    "rate_limited" if response.status_code == 429 else "provider_5xx"
                )
            if not 200 <= response.status_code <= 299:
                try:
                    error_payload = response.json()
                except (TypeError, ValueError):
                    error_payload = None
                if isinstance(error_payload, Mapping) and error_payload.get("error") is not None:
                    raise YouTubeLyricsProviderError(_payload_error_category(error_payload))
                raise YouTubeLyricsProviderError(_http_error_category(response.status_code))
            try:
                payload = response.json()
            except (TypeError, ValueError) as error:
                raise YouTubeLyricsProviderError("invalid_json") from error
            if not isinstance(payload, Mapping):
                raise YouTubeLyricsProviderError("malformed_response")
            if payload.get("error") is not None:
                raise YouTubeLyricsProviderError(_payload_error_category(payload))
            return payload

    def _ensure_available(self) -> None:
        if not self._settings.enabled or not self._api_key:
            raise YouTubeLyricsProviderError("missing_api_key")
        if self._closed:
            raise YouTubeLyricsProviderError("transport_error")

    def _cache_expired(self, created_monotonic: float) -> bool:
        return time.monotonic() - created_monotonic >= self._settings.cache_ttl_minutes * 60


def _bounded_string(value: object, maximum: int) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = " ".join(value.split())
    return normalized if normalized and len(normalized) <= maximum else None


def _unique_candidates(
    values: Sequence[YouTubeVideoCandidate], *, maximum: int,
) -> tuple[YouTubeVideoCandidate, ...]:
    output: list[YouTubeVideoCandidate] = []
    seen: set[str] = set()
    for value in values:
        if value.video_id in seen:
            continue
        seen.add(value.video_id)
        output.append(value)
        if len(output) >= maximum:
            break
    return tuple(output)


def _http_error_category(status: int) -> str:
    if status in {401, 403}:
        return "authentication_error"
    if status == 400:
        return "provider_4xx"
    if status == 429:
        return "rate_limited"
    if 500 <= status <= 599:
        return "provider_5xx"
    return "provider_4xx"


def _payload_error_category(payload: Mapping[str, object]) -> str:
    error = payload.get("error")
    text = str(error).casefold()
    if "quota" in text or "daily limit" in text:
        return "quota_exceeded"
    if "key" in text or "permission" in text or "auth" in text:
        return "authentication_error"
    return "malformed_response"
