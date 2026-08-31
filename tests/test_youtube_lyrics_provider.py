"""Offline transport tests for the limited YouTube Data API adapter."""

from __future__ import annotations

import unittest

import httpx

from services.config_loader import LyricsYouTubeDescriptionFallbackSettings
from services.search.youtube_lyrics_provider import (
    YouTubeDataApiProvider,
    YouTubeLyricsProviderError,
)


def _settings() -> LyricsYouTubeDescriptionFallbackSettings:
    return LyricsYouTubeDescriptionFallbackSettings(
        enabled=True,
        max_search_queries=3,
        max_candidate_videos=20,
        max_official_channel_videos=50,
        timeout_seconds=10.0,
        cache_ttl_minutes=1_440,
    )


class YouTubeLyricsProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_key_is_unavailable_without_http(self) -> None:
        provider = YouTubeDataApiProvider(_settings(), api_key=None)
        self.assertFalse(provider.available)
        with self.assertRaisesRegex(YouTubeLyricsProviderError, "YouTube lyric") as raised:
            await provider.search_videos('"literal lyric phrase"')
        self.assertEqual("missing_api_key", raised.exception.error_category)
        await provider.aclose()

    async def test_uses_only_search_and_video_metadata_endpoints(self) -> None:
        requests: list[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if request.url.path.endswith("/search"):
                return httpx.Response(200, json={"items": [{
                    "id": {"videoId": "safe-video-01"},
                    "snippet": {
                        "channelId": "channel-1", "channelTitle": "Channel",
                        "title": "Song title",
                    },
                }]})
            return httpx.Response(200, json={"items": [{
                "id": "safe-video-01",
                "snippet": {
                    "title": "Song title", "description": "bounded description",
                    "channelId": "channel-1", "channelTitle": "Channel",
                    "publishedAt": "2026-01-01T00:00:00Z", "tags": ["music"],
                    "defaultLanguage": "en",
                },
            }]})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = YouTubeDataApiProvider(_settings(), api_key="test-key", client=client)
        candidates = await provider.search_videos('"literal lyric phrase"')
        metadata = await provider.get_video_metadata([candidates[0].video_id])

        self.assertEqual(["/youtube/v3/search", "/youtube/v3/videos"], [request.url.path for request in requests])
        self.assertEqual("video", requests[0].url.params["type"])
        self.assertEqual("snippet", requests[1].url.params["part"])
        self.assertEqual("safe-video-01", metadata[0].video_id)
        await client.aclose()

    async def test_rate_limit_retries_once_with_safe_category(self) -> None:
        attempts = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(429, json={"error": {"message": "quota"}})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = YouTubeDataApiProvider(_settings(), api_key="test-key", client=client)
        with self.assertRaises(YouTubeLyricsProviderError) as raised:
            await provider.search_videos('"literal lyric phrase"')
        self.assertEqual("rate_limited", raised.exception.error_category)
        self.assertEqual(2, attempts)
        await client.aclose()

    async def test_quota_payload_is_classified_without_affecting_other_providers(self) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(403, json={"error": {"message": "quotaExceeded"}})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = YouTubeDataApiProvider(_settings(), api_key="test-key", client=client)
        with self.assertRaises(YouTubeLyricsProviderError) as raised:
            await provider.search_videos('"literal lyric phrase"')
        self.assertEqual("quota_exceeded", raised.exception.error_category)
        await client.aclose()


if __name__ == "__main__":
    unittest.main()
