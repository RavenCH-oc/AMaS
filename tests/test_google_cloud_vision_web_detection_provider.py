"""Offline transport tests for the Google Cloud Vision WEB_DETECTION adapter."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import httpx

from services.config_loader import ReverseImageSearchSettings
from services.search.google_cloud_vision_web_detection_provider import (
    GoogleCloudVisionWebDetectionProvider,
)
from services.search.reverse_image_search_provider import ReverseImageSearchAvailability


def _settings(*, retries: int = 1) -> ReverseImageSearchSettings:
    return ReverseImageSearchSettings(
        enabled=True,
        provider="google_cloud_vision",
        api_key_env="GOOGLE_CLOUD_VISION_API_KEY",
        max_results=5,
        daily_user_limit=10,
        daily_global_limit=100,
        fallback_on_insufficient_text_search=True,
        timeout_seconds=15.0,
        max_retries=retries,
        privacy_notice_enabled=True,
    )


def _success_payload() -> dict[str, object]:
    return {
        "responses": [{
            "webDetection": {
                "bestGuessLabels": [{"label": "Fixture Work"}],
                "webEntities": [
                    {"description": "Fixture Entity", "score": 0.91},
                    {"description": "Fixture Entity", "score": 0.70},
                ],
                "pagesWithMatchingImages": [{
                    "url": "https://example.test/page",
                    "pageTitle": "<b>Fixture Work</b> &amp; details",
                }],
                "fullMatchingImages": [{"url": "https://images.example.test/full.png"}],
                "partialMatchingImages": [{"url": "https://images.example.test/partial.png"}],
                "visuallySimilarImages": [{"url": "https://images.example.test/similar.png"}],
            },
        }],
    }


class GoogleCloudVisionWebDetectionProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_posts_base64_web_detection_with_api_key_header_and_normalizes_response(self) -> None:
        observed: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            observed["url"] = str(request.url)
            observed["headers"] = dict(request.headers)
            observed["body"] = json.loads(request.content)
            return httpx.Response(200, json=_success_payload())

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = GoogleCloudVisionWebDetectionProvider(
            _settings(), api_key="secret-key", client=client
        )
        response = await provider.search(b"image-bytes", "image/png", 5)
        await client.aclose()

        self.assertEqual(observed["url"], "https://vision.googleapis.com/v1/images:annotate")
        headers = observed["headers"]
        assert isinstance(headers, dict)
        self.assertEqual(headers["x-goog-api-key"], "secret-key")
        body = observed["body"]
        assert isinstance(body, dict)
        requests = body["requests"]
        assert isinstance(requests, list)
        self.assertEqual(requests[0]["features"][0], {"type": "WEB_DETECTION", "maxResults": 5})
        self.assertIs(response.availability, ReverseImageSearchAvailability.AVAILABLE)
        self.assertEqual(response.best_guess_labels, ("Fixture Work",))
        self.assertEqual(response.entity_hints[0].source_kind, "best_guess_label")
        self.assertEqual(response.matching_pages[0].page_title, "Fixture Work & details")
        self.assertEqual(len(response.full_matching_images), 1)
        self.assertEqual(len(response.partial_matching_images), 1)
        self.assertEqual(len(response.visually_similar_images), 1)
        self.assertNotIn(response.full_matching_images[0], tuple(item.name for item in response.entity_hints))
        self.assertTrue(response.http_attempted)
        self.assertEqual(len(response.http_attempts), 1)
        self.assertEqual(response.http_attempts[0].outcome, "success")

    async def test_missing_key_is_unavailable_without_http(self) -> None:
        provider = GoogleCloudVisionWebDetectionProvider(_settings(), api_key=None)
        response = await provider.search(b"image", "image/png", 5)
        await provider.aclose()

        self.assertFalse(provider.available)
        self.assertIs(response.availability, ReverseImageSearchAvailability.UNAVAILABLE)
        self.assertEqual(response.error_category, "missing_api_key")
        self.assertFalse(response.http_attempted)

    async def test_billing_disabled_is_not_retried_and_is_safely_classified(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            del request
            calls += 1
            return httpx.Response(403, json={"error": {"status": "BILLING_DISABLED"}})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = GoogleCloudVisionWebDetectionProvider(_settings(), api_key="secret", client=client)
        response = await provider.search(b"image", "image/jpeg", 5)
        await client.aclose()

        self.assertEqual(calls, 1)
        self.assertIs(response.availability, ReverseImageSearchAvailability.UNAVAILABLE)
        self.assertEqual(response.error_category, "billing_disabled")
        self.assertTrue(response.http_attempted)

    async def test_rate_limit_and_server_error_retry_at_most_once(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            del request
            calls += 1
            return httpx.Response(500 if calls == 1 else 200, json=_success_payload())

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = GoogleCloudVisionWebDetectionProvider(_settings(), api_key="secret", client=client)
        response = await provider.search(b"image", "image/jpeg", 5)
        await client.aclose()

        self.assertEqual(calls, 2)
        self.assertIs(response.availability, ReverseImageSearchAvailability.AVAILABLE)
        self.assertEqual(response.retry_count, 1)
        self.assertEqual(
            [(item.attempt_index, item.outcome, item.error_category) for item in response.http_attempts],
            [(1, "provider_error", "provider_5xx"), (2, "success", None)],
        )

    async def test_server_error_retries_once_then_is_safely_classified(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            del request
            calls += 1
            return httpx.Response(503, json={"error": {"status": "UNAVAILABLE"}})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = GoogleCloudVisionWebDetectionProvider(_settings(), api_key="secret", client=client)
        response = await provider.search(b"image", "image/jpeg", 5)
        await client.aclose()

        self.assertEqual(calls, 2)
        self.assertIs(response.availability, ReverseImageSearchAvailability.UNAVAILABLE)
        self.assertEqual(response.error_category, "provider_5xx")
        self.assertEqual(response.retry_count, 1)
        self.assertTrue(response.http_attempted)
        self.assertEqual(len(response.http_attempts), 2)
        self.assertTrue(all(item.outcome == "provider_error" for item in response.http_attempts))

    async def test_api_key_restriction_is_not_retried_and_does_not_expose_the_key(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            del request
            calls += 1
            return httpx.Response(403, json={"error": {"status": "API_KEY_RESTRICTED"}})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = GoogleCloudVisionWebDetectionProvider(
            _settings(), api_key="never-log-this", client=client
        )
        response = await provider.search(b"image", "image/jpeg", 5)
        await client.aclose()

        self.assertEqual(calls, 1)
        self.assertEqual(response.error_category, "api_key_restricted")
        self.assertNotIn("never-log-this", repr(response))

    async def test_timeout_retries_once_then_returns_unavailable(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            raise httpx.ReadTimeout("timeout", request=request)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = GoogleCloudVisionWebDetectionProvider(_settings(), api_key="secret", client=client)
        response = await provider.search(b"image", "image/jpeg", 5)
        await client.aclose()

        self.assertEqual(calls, 2)
        self.assertIs(response.availability, ReverseImageSearchAvailability.UNAVAILABLE)
        self.assertEqual(response.error_category, "timeout")
        self.assertEqual(response.retry_count, 1)
        self.assertTrue(response.http_attempted)
        self.assertEqual(len(response.http_attempts), 2)
        self.assertTrue(all(item.outcome == "timeout" for item in response.http_attempts))

    async def test_empty_web_detection_is_a_safe_empty_result(self) -> None:
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"responses": [{}]}))
        )
        provider = GoogleCloudVisionWebDetectionProvider(_settings(), api_key="secret", client=client)
        response = await provider.search(b"image", "image/jpeg", 5)
        await client.aclose()

        self.assertIs(response.availability, ReverseImageSearchAvailability.AVAILABLE)
        self.assertEqual(response.error_category, "empty_result")
        self.assertEqual(response.entity_hints, ())

    async def test_invalid_json_and_malformed_response_are_classified_without_response_content(self) -> None:
        invalid_client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, content=b"not-json")
            )
        )
        invalid_provider = GoogleCloudVisionWebDetectionProvider(
            _settings(), api_key="secret", client=invalid_client
        )
        invalid = await invalid_provider.search(b"image", "image/jpeg", 5)
        await invalid_client.aclose()

        malformed_client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={"responses": []})
            )
        )
        malformed_provider = GoogleCloudVisionWebDetectionProvider(
            _settings(), api_key="secret", client=malformed_client
        )
        malformed = await malformed_provider.search(b"image", "image/jpeg", 5)
        await malformed_client.aclose()

        self.assertEqual(invalid.error_category, "invalid_json")
        self.assertEqual(malformed.error_category, "malformed_response")

    async def test_post_http_parser_exception_preserves_one_attempt(self) -> None:
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=_success_payload()))
        )
        provider = GoogleCloudVisionWebDetectionProvider(_settings(), api_key="secret", client=client)
        with patch(
            "services.search.google_cloud_vision_web_detection_provider._parse_web_detection_response",
            side_effect=RuntimeError("fixture parser failure"),
        ):
            response = await provider.search(b"image", "image/jpeg", 5)
        await client.aclose()

        self.assertTrue(response.http_attempted)
        self.assertEqual(response.error_category, "internal_response_processing_error")
        self.assertEqual(len(response.http_attempts), 1)
        self.assertEqual(response.http_attempts[0].error_category, "internal_response_processing_error")


if __name__ == "__main__":
    unittest.main()
