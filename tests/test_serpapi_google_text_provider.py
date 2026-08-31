"""Offline transport tests for the lyric-only SerpApi Google provider."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

import httpx

from services.config_loader import LyricsSecondaryProviderSettings
from services.search.models import SearchExecutionContext, SearchQuery
from services.search.serpapi_google_text_provider import (
    SerpApiGoogleTextProvider,
    SerpApiGoogleTextSearchError,
)


def _settings(*, retries: int = 1) -> LyricsSecondaryProviderSettings:
    return LyricsSecondaryProviderSettings(
        enabled=True,
        provider="serpapi_google",
        max_queries=3,
        daily_user_limit=20,
        daily_global_limit=200,
        country="US",
        language="en",
        safe="active",
        timeout_seconds=5.0,
        max_retries=retries,
    )


def _context() -> SearchExecutionContext:
    return SearchExecutionContext(
        "request-1", 1, 2, 3, datetime.now(timezone.utc)
    )


def _query() -> SearchQuery:
    return SearchQuery(
        "lyric-exact",
        '"are the words spoken on their last breaths"',
        "lyric_exact",
        1,
    )


def _payload() -> dict[str, object]:
    return {
        "search_metadata": {"status": "Success"},
        "organic_results": [
            {
                "position": 1,
                "title": "<b>Guided by Echoes</b> | Arknights: Endfield OST",
                "link": "https://music.example.test/guided-by-echoes",
                "snippet": "are the words spoken on their last breaths",
            }
        ],
    }


class SerpApiGoogleTextProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_uses_a_raw_literal_query_and_normalizes_organic_results(self) -> None:
        observed: list[dict[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            observed.append(dict(request.url.params))
            return httpx.Response(200, json=_payload())

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = SerpApiGoogleTextProvider(
            _settings(), api_key="test-secret", client=client
        )
        response = await provider.search(_query(), _context())
        await client.aclose()

        self.assertEqual(observed[0]["engine"], "google")
        self.assertEqual(observed[0]["q"], _query().text)
        self.assertEqual(observed[0]["safe"], "active")
        self.assertEqual(observed[0]["gl"], "us")
        self.assertEqual(observed[0]["hl"], "en")
        self.assertEqual(response.provider_name, "serpapi_google")
        self.assertEqual(len(response.items), 1)
        self.assertEqual(response.items[0].title, "Guided by Echoes | Arknights: Endfield OST")
        self.assertEqual(response.items[0].result_type, "organic")
        self.assertEqual(response.items[0].originating_query_index, 1)

    async def test_missing_api_key_is_unavailable_without_an_http_request(self) -> None:
        calls = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(200, json=_payload())

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = SerpApiGoogleTextProvider(_settings(), api_key=None, client=client)
        with self.assertRaises(SerpApiGoogleTextSearchError) as raised:
            await provider.search(_query(), _context())
        await client.aclose()

        self.assertFalse(provider.available)
        self.assertEqual(raised.exception.error_category, "missing_api_key")
        self.assertEqual(calls, 0)

    async def test_rate_limit_retries_once_and_never_exposes_the_key(self) -> None:
        calls = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(429, json={"error": "rate limited"})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = SerpApiGoogleTextProvider(
            _settings(retries=1), api_key="never-log-this-key", client=client
        )
        with self.assertRaises(SerpApiGoogleTextSearchError) as raised:
            await provider.search(_query(), _context())
        await client.aclose()

        self.assertEqual(calls, 2)
        self.assertEqual(raised.exception.error_category, "rate_limited")
        self.assertNotIn("never-log-this-key", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
