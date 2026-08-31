"""Offline tests for the bounded Brave Web Search HTTP adapter."""

import unittest
from datetime import datetime, timezone

import httpx

from services.config_loader import BraveSearchProviderSettings, SearchExecutionSettings
from services.search.brave_errors import (
    SearchAuthenticationError, SearchInvalidResponseError, SearchServerError,
)
from services.search.brave_search_provider import BraveSearchProvider
from services.search.models import (
    SearchExecutionContext, SearchFreshness, SearchQuery,
)


def settings(*, retries: int = 1) -> BraveSearchProviderSettings:
    return BraveSearchProviderSettings(
        provider_type="brave", enabled=True, base_url="https://api.search.brave.com",
        timeout_seconds=5, max_retries=retries, result_count=8, max_total_results=20,
        country="TW", search_lang="zh-hant", ui_lang="zh-TW", safe_search="moderate",
        extra_snippets=True,
    )


def execution() -> SearchExecutionSettings:
    return SearchExecutionSettings(2, 1, 4, True, 1, 12_000, 1200, 6)


def context() -> SearchExecutionContext:
    return SearchExecutionContext("request", 10, 20, 30, datetime.now(timezone.utc))


class BraveSearchProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_uses_header_only_and_parses_safe_results(self) -> None:
        recorded: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            recorded.append(request)
            return httpx.Response(200, json={"web": {"results": [{
                "title": "Example title", "url": "https://example.com/a?utm_source=x&mode=full#frag",
                "description": "first", "extra_snippets": ["second"],
                "page_age": "2026-07-01T00:00:00Z",
                "updated_at": "2026-07-02T00:00:00Z",
            }]}})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = BraveSearchProvider(settings(), execution(), api_key="test-secret", client=client)
        response = await provider.search(
            SearchQuery("q1", "hello & world", "user_explicit", 1, freshness=SearchFreshness.WEEK),
            context(),
        )
        await client.aclose()
        self.assertEqual(response.provider_name, "brave")
        self.assertEqual(response.items[0].url, "https://example.com/a?mode=full")
        self.assertIn("first", response.items[0].snippet)
        self.assertIn("second", response.items[0].snippet)
        self.assertEqual(response.items[0].updated_at, datetime(2026, 7, 2, tzinfo=timezone.utc))
        request = recorded[0]
        self.assertEqual(request.url.path, "/res/v1/web/search")
        self.assertEqual(request.headers["X-Subscription-Token"], "test-secret")
        self.assertEqual(request.headers["Accept"], "application/json")
        self.assertNotIn("test-secret", str(request.url))
        self.assertEqual(request.url.params["q"], "hello & world")
        self.assertEqual(request.url.params["freshness"], "pw")
        self.assertEqual(request.url.params["country"], "TW")
        self.assertEqual(request.url.params["search_lang"], "zh-hant")
        self.assertEqual(request.url.params["ui_lang"], "zh-TW")
        self.assertNotIn("guild", request.url.params)
        self.assertNotIn("channel", request.url.params)

    async def test_authentication_does_not_retry_or_leak_key(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(401, json={"error": "ignored"})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = BraveSearchProvider(settings(), execution(), api_key="never-print", client=client)
        with self.assertRaises(SearchAuthenticationError) as raised:
            await provider.search(SearchQuery("q1", "safe", "user_explicit", 1), context())
        await client.aclose()
        self.assertEqual(calls, 1)
        self.assertNotIn("never-print", str(raised.exception))
        self.assertNotIn("never-print", repr(provider))

    async def test_server_error_retries_only_to_configured_bound(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(503, json={"error": "temporary"})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = BraveSearchProvider(settings(retries=1), execution(), api_key="secret", client=client)
        with self.assertRaises(SearchServerError):
            await provider.search(SearchQuery("q1", "safe", "user_explicit", 1), context())
        await client.aclose()
        self.assertEqual(calls, 2)

    async def test_invalid_json_is_safely_classified_without_query_or_body_logs(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=b"not-json-response",
                headers={"content-type": "application/json; charset=utf-8"},
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = BraveSearchProvider(
            settings(), execution(), api_key="secret", client=client
        )
        with self.assertLogs("services.search.brave_search_provider", level="INFO") as logs:
            with self.assertRaises(SearchInvalidResponseError) as caught:
                await provider.search(
                    SearchQuery("q1", "private query text", "user_explicit", 1),
                    context(),
                )
        await client.aclose()

        self.assertEqual(caught.exception.error_category, "invalid_json")
        metadata = "\n".join(logs.output)
        self.assertIn("query_index=1", metadata)
        self.assertIn("query_count_total=1", metadata)
        self.assertIn("http_status=200", metadata)
        self.assertIn("response_content_type=application/json", metadata)
        self.assertIn("response_body_present=True", metadata)
        self.assertIn("json_parse_success=False", metadata)
        self.assertIn("error_category=invalid_json", metadata)
        self.assertNotIn("private query text", metadata)
        self.assertNotIn("not-json-response", metadata)
        self.assertNotIn("secret", metadata)

    async def test_provider_error_payload_is_safely_classified(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "error": {
                        "code": "provider_busy",
                        "message": "untrusted provider response text",
                    }
                },
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = BraveSearchProvider(
            settings(), execution(), api_key="secret", client=client
        )
        with self.assertLogs("services.search.brave_search_provider", level="INFO") as logs:
            with self.assertRaises(SearchInvalidResponseError) as caught:
                await provider.search(
                    SearchQuery("q1", "private query text", "user_explicit", 1),
                    context(),
                )
        await client.aclose()

        self.assertEqual(caught.exception.error_category, "provider_error_payload")
        metadata = "\n".join(logs.output)
        self.assertIn("json_parse_success=True", metadata)
        self.assertIn("provider_error_code=provider_busy", metadata)
        self.assertIn("expected_web_results_present=False", metadata)
        self.assertNotIn("untrusted provider response text", metadata)
        self.assertNotIn("private query text", metadata)

    async def test_empty_response_retries_once_then_keeps_a_valid_result(self) -> None:
        calls = 0

        def handler(_request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(200, content=b"")
            return httpx.Response(200, json={"web": {"results": [{
                "title": "Safe result",
                "url": "https://example.com/result",
                "description": "Safe snippet",
            }]}})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = BraveSearchProvider(
            settings(retries=3), execution(), api_key="secret", client=client
        )
        response = await provider.search(
            SearchQuery("q1", "safe query", "user_explicit", 1), context()
        )
        await client.aclose()

        self.assertEqual(calls, 2)
        self.assertEqual(len(response.items), 1)

    async def test_http_200_without_web_results_is_an_empty_query_result(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"type": "search"})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = BraveSearchProvider(
            settings(), execution(), api_key="secret", client=client
        )
        with self.assertLogs("services.search.brave_search_provider", level="INFO") as logs:
            response = await provider.search(
                SearchQuery("q1", "private query text", "user_explicit", 1),
                context(),
            )
        await client.aclose()

        self.assertTrue(response.success)
        self.assertEqual((), response.items)
        metadata = "\n".join(logs.output)
        self.assertIn("http_status=200", metadata)
        self.assertIn("expected_web_results_present=False", metadata)
        self.assertIn("error_category=empty_query_result", metadata)
        self.assertNotIn("private query text", metadata)
