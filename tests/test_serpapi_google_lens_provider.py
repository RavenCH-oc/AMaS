"""Offline Phase 19A SerpApi Google Lens transport and normalization tests."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import httpx

from services.config_loader import (
    CostLimitSettings,
    SerpApiLensSettings,
    UsagePricingSettings,
    UsageSettings,
    load_bot_settings,
)
from services.image_input import ImageInput
from services.search.models import SearchExecutionContext
from services.search.search_usage import SearchUsageAccountingService
from services.search.serpapi_google_lens_provider import SerpApiGoogleLensProvider
from services.search.serpapi_lens_request_coordinator import (
    SerpApiLensAttempt,
    SerpApiLensRequestCoordinator,
)
from services.search.url_safety_validator import UrlSafetyValidator
from services.usage.cost_calculator import ProviderPricing
from services.usage.sqlite_usage_repository import SQLiteUsageRepository
from services.usage.usage_query_service import UsageQueryService


async def _public_resolver(host: str, port: int) -> tuple[str, ...]:
    del host, port
    return ("93.184.216.34",)


def _settings(
    *, enabled: bool = True, user_limit: int = 5, global_limit: int = 100,
) -> SerpApiLensSettings:
    return SerpApiLensSettings(
        enabled=enabled,
        api_key_env="SERPAPI_API_KEY",
        search_type="all",
        country="TW",
        auto_crop=True,
        safe="active",
        max_visual_matches=15,
        max_related_content=3,
        max_results_per_domain=2,
        timeout_seconds=20.0,
        max_retries=1,
        daily_user_limit=user_limit,
        daily_global_limit=global_limit,
    )


def _image(*, source_url: str | None = "https://cdn.discordapp.com/attachments/1/image.png") -> ImageInput:
    return ImageInput(
        filename="fixture.png",
        media_type="image/png",
        data=b"fixture-bytes",
        source_message_id=1,
        source_author_id=2,
        source_attachment_id=3,
        source_url=source_url,
    )


def _payload(
    visual_matches: list[dict[str, object]] | None = None,
    *,
    related_content: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    return {
        "search_metadata": {"status": "Success", "id": "search-id"},
        "visual_matches": visual_matches if visual_matches is not None else [{
            "position": 1,
            "title": "Fixture Match",
            "source": "Fixture Source",
            "link": "https://example.test/match",
            "type": "visual_match",
            "thumbnail": "https://images.example.test/thumb.png",
            "image": "https://images.example.test/image.png",
        }],
        "related_content": related_content or [{
            "query": "fixture query",
            "link": "https://example.test/related",
        }],
        "knowledge_graph": {"title": "fixture"},
        "ai_overview": {"page_token": "must-not-survive"},
    }


def _provider(
    handler, *, api_key: str | None = "test-serpapi-key", settings: SerpApiLensSettings | None = None,
) -> tuple[SerpApiGoogleLensProvider, httpx.AsyncClient]:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = SerpApiGoogleLensProvider(
        settings or _settings(),
        api_key=api_key,
        client=client,
        url_safety_validator=UrlSafetyValidator(
            allow_http=False, resolver=_public_resolver
        ),
    )
    return provider, client


class _ReleaseFailingLensUsage:
    """Minimal ledger seam for a pre-HTTP release failure regression test."""

    def __init__(self) -> None:
        self.reservation = object()

    async def reserve_serpapi_lens_search(self, context, settings, *, ttl_seconds):  # type: ignore[no-untyped-def]
        del context, settings, ttl_seconds
        return self.reservation

    async def release_serpapi_lens_search(self, reservation: object) -> None:
        del reservation
        raise RuntimeError("fixture ledger release failure")


class SerpApiGoogleLensProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_normalizes_59_results_to_first_15_without_large_image_fields(self) -> None:
        raw_matches = [{
            "position": position,
            "title": f"Fixture title {position}",
            "source": f"Fixture source {position}",
            "link": f"https://source{position}.example/match",
            "thumbnail": "discard-me",
            "image": "discard-me-too",
            "source_icon": "discard-me-three",
            "thumbnail_width": 100,
            "thumbnail_height": 100,
            "image_width": 1_000,
            "image_height": 1_000,
            "raw_html_file": "discard-me-four",
            "google_lens_url": "discard-me-five",
        } for position in range(1, 60)]
        provider, client = _provider(lambda request: httpx.Response(200, json=_payload(raw_matches)))

        with self.assertLogs("services.search.serpapi_google_lens_provider", level="INFO") as captured:
            result = await provider.search(_image().source_url, "TW", "zh-TW", True, 15)
        await client.aclose()

        self.assertEqual(result.raw_visual_match_count, 59)
        self.assertEqual(len(result.visual_matches), 15)
        self.assertEqual(tuple(item.position for item in result.visual_matches), tuple(range(1, 16)))
        self.assertFalse(hasattr(result.visual_matches[0], "thumbnail"))
        self.assertFalse(hasattr(result.visual_matches[0], "image"))
        self.assertFalse(hasattr(result, "ai_overview_page_token"))
        self.assertTrue(result.ai_overview_available)
        output = "\n".join(captured.output)
        self.assertNotIn("Fixture title 1", output)
        self.assertNotIn("Fixture source 1", output)
        self.assertNotIn("source1.example", output)
        self.assertNotIn("cdn.discordapp.com", output)

    async def test_domain_cap_and_title_dedup_preserve_original_position_order(self) -> None:
        matches = [
            {"position": 1, "title": "A", "source": "one", "link": "https://same.example/a"},
            {"position": 2, "title": "B", "source": "two", "link": "https://same.example/b"},
            {"position": 3, "title": "C", "source": "three", "link": "https://same.example/c"},
            {"position": 4, "title": "A", "source": "other", "link": "https://other.example/a"},
            {"position": 5, "title": "D", "source": "other", "link": "https://other.example/d"},
        ]
        provider, client = _provider(lambda request: httpx.Response(200, json=_payload(matches)))
        result = await provider.search(_image().source_url, "TW", None, True, 15)
        await client.aclose()

        self.assertEqual(tuple(item.position for item in result.visual_matches), (1, 2, 5))
        self.assertLessEqual(sum(item.source_domain == "same.example" for item in result.visual_matches), 2)

    async def test_request_uses_documented_parameters_and_only_two_letter_hl(self) -> None:
        observed: list[dict[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            observed.append(dict(request.url.params))
            return httpx.Response(200, json=_payload())

        provider, client = _provider(handler)
        await provider.search(_image().source_url, "TW", "zh-TW", True, 15)
        await provider.search(_image().source_url, "TW", "en", True, 15)
        await client.aclose()

        self.assertEqual(observed[0]["engine"], "google_lens")
        self.assertEqual(observed[0]["type"], "all")
        self.assertEqual(observed[0]["country"], "TW")
        self.assertEqual(observed[0]["auto_crop"], "true")
        self.assertEqual(observed[0]["safe"], "active")
        # Omission preserves SerpApi's normal cache behavior; this project
        # must not opt into ``no_cache=true`` for production image routing.
        self.assertNotIn("no_cache", observed[0])
        self.assertNotIn("hl", observed[0])
        self.assertEqual(observed[1]["hl"], "en")

    async def test_missing_key_is_unavailable_without_http(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            del request
            calls += 1
            return httpx.Response(200, json=_payload())

        provider, client = _provider(handler, api_key=None)
        result = await provider.search(_image().source_url, "TW", None, True, 15)
        await client.aclose()

        self.assertFalse(provider.available)
        self.assertEqual(calls, 0)
        self.assertEqual(result.error_category, "missing_api_key")
        self.assertFalse(result.http_attempted)

    async def test_missing_or_unsafe_public_url_never_calls_provider(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            del request
            calls += 1
            return httpx.Response(200, json=_payload())

        provider, client = _provider(handler)
        missing = await provider.search(None, "TW", None, True, 15)
        localhost = await provider.search("https://localhost/image.png", "TW", None, True, 15)
        private = await provider.search("https://127.0.0.1/image.png", "TW", None, True, 15)
        await client.aclose()

        self.assertEqual(calls, 0)
        self.assertEqual(missing.error_category, "missing_public_image_url")
        self.assertEqual(localhost.error_category, "unsafe_image_url")
        self.assertEqual(private.error_category, "unsafe_image_url")
        self.assertFalse(missing.http_attempted)
        self.assertFalse(localhost.http_attempted)
        self.assertFalse(private.http_attempted)

    async def test_transient_errors_retry_at_most_once(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            del request
            calls += 1
            return httpx.Response(429 if calls == 1 else 200, json=_payload())

        provider, client = _provider(handler)
        result = await provider.search(_image().source_url, "TW", None, True, 15)
        await client.aclose()

        self.assertEqual(calls, 2)
        self.assertEqual(result.retry_count, 1)
        self.assertTrue(result.is_successful_response)
        self.assertEqual(
            [(item.attempt_index, item.outcome, item.error_category) for item in result.http_attempts],
            [(1, "provider_error", "rate_limited"), (2, "success", None)],
        )

    async def test_provider_5xx_retries_once_then_reports_a_safe_category(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            del request
            calls += 1
            return httpx.Response(503, json={"error": "temporarily unavailable"})

        provider, client = _provider(handler)
        result = await provider.search(_image().source_url, "TW", None, True, 15)
        await client.aclose()

        self.assertEqual(calls, 2)
        self.assertEqual(result.error_category, "provider_5xx")
        self.assertEqual(result.retry_count, 1)
        self.assertTrue(result.http_attempted)

    async def test_authentication_error_is_not_retried(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            del request
            calls += 1
            return httpx.Response(403, json={"error": "invalid key"})

        provider, client = _provider(handler)
        result = await provider.search(_image().source_url, "TW", None, True, 15)
        await client.aclose()

        self.assertEqual(calls, 1)
        self.assertEqual(result.error_category, "authentication_error")
        self.assertTrue(result.http_attempted)

    async def test_timeout_retries_once_and_secret_urls_titles_stay_out_of_logs(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timeout", request=request)

        provider, client = _provider(handler, api_key="never-log-this-key")
        with self.assertLogs("services.search.serpapi_google_lens_provider", level="INFO") as captured:
            result = await provider.search(
                "https://cdn.discordapp.com/attachments/secret-image.png",
                "TW",
                None,
                True,
                15,
            )
        await client.aclose()

        output = "\n".join(captured.output)
        self.assertEqual(result.error_category, "timeout")
        self.assertEqual(result.retry_count, 1)
        self.assertTrue(result.http_attempted)
        self.assertNotIn("never-log-this-key", output)
        self.assertNotIn("secret-image.png", output)
        self.assertNotIn("Fixture", output)

    async def test_post_http_normalizer_exception_preserves_one_attempt(self) -> None:
        provider, client = _provider(lambda request: httpx.Response(200, json=_payload()))
        with patch(
            "services.search.serpapi_google_lens_provider._normalize_response",
            side_effect=RuntimeError("fixture normalizer failure"),
        ):
            result = await provider.search(_image().source_url, "TW", None, True, 15)
        await client.aclose()

        self.assertTrue(result.http_attempted)
        self.assertEqual(result.error_category, "internal_response_processing_error")
        self.assertEqual(len(result.http_attempts), 1)
        self.assertEqual(result.http_attempts[0].error_category, "internal_response_processing_error")

    async def test_related_content_is_bounded_and_provider_payload_errors_are_safe(self) -> None:
        related = [{
            "query": f"related {index}",
            "link": f"https://related{index}.example/path",
        } for index in range(1, 6)]
        provider, client = _provider(
            lambda request: httpx.Response(200, json=_payload(related_content=related))
        )
        result = await provider.search(_image().source_url, "TW", None, True, 15)
        await client.aclose()
        self.assertEqual(len(result.related_content), 3)

        error_provider, error_client = _provider(
            lambda request: httpx.Response(
                200,
                json={"search_metadata": {"status": "Error"}, "error": "quota exceeded"},
            )
        )
        error = await error_provider.search(_image().source_url, "TW", None, True, 15)
        await error_client.aclose()
        self.assertEqual(error.error_category, "quota_exceeded")


class SerpApiLensCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        repository = SQLiteUsageRepository(Path(self._temporary.name) / "usage.sqlite3")
        await repository.initialize()
        pricing = UsagePricingSettings(
            currency="USD",
            deepseek=ProviderPricing(Decimal("0"), Decimal("0"), None),
            qwen_vision=ProviderPricing(Decimal("0"), Decimal("0"), None),
        )
        settings = UsageSettings(
            database_path=repository.database_path,
            timezone=ZoneInfo("UTC"),
            retention_days=30,
            rate_limits=None,  # type: ignore[arg-type]
            pricing=pricing,
            cost_limits=CostLimitSettings(False, None, None, None),
        )
        self.repository = repository
        self.accounting = SearchUsageAccountingService(
            repository,
            settings,
            UsageQueryService(
                repository,
                timezone=ZoneInfo("UTC"),
                retention_days=30,
                pricing=pricing,
                cost_limits=settings.cost_limits,
            ),
            limits=None,  # type: ignore[arg-type]
        )

    async def asyncTearDown(self) -> None:
        await self.repository.aclose()
        self._temporary.cleanup()

    async def test_request_is_once_only_and_no_source_url_means_safe_fallback(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            del request
            calls += 1
            return httpx.Response(200, json=_payload())

        provider, client = _provider(handler)
        coordinator = SerpApiLensRequestCoordinator(_settings(), provider)
        attempt = SerpApiLensAttempt()
        first = await coordinator.search_once(
            image=_image(source_url=None), attempt=attempt, context=None,
            route_reason="future_fallback",
        )
        second = await coordinator.search_once(
            image=_image(), attempt=attempt, context=None,
            route_reason="future_fallback",
        )
        await client.aclose()

        self.assertEqual(calls, 0)
        self.assertFalse(first.invoked)
        self.assertEqual(first.result.unavailable_reason, "unavailable_for_request")
        self.assertEqual(first.result.error_category, "missing_public_image_url")
        self.assertEqual(second.quota_decision, "already_invoked")

    async def test_successful_response_commits_existing_user_and_global_quota(self) -> None:
        provider, client = _provider(lambda request: httpx.Response(200, json=_payload()))
        coordinator = SerpApiLensRequestCoordinator(
            _settings(user_limit=1, global_limit=2), provider, self.accounting
        )
        first = await coordinator.search_once(
            image=_image(), attempt=SerpApiLensAttempt(),
            context=SearchExecutionContext("first", 1, 2, 3, datetime.now(timezone.utc)),
            route_reason="future_fallback",
        )
        same_user = await coordinator.search_once(
            image=_image(), attempt=SerpApiLensAttempt(),
            context=SearchExecutionContext("second", 1, 2, 3, datetime.now(timezone.utc)),
            route_reason="future_fallback",
        )
        other_user = await coordinator.search_once(
            image=_image(), attempt=SerpApiLensAttempt(),
            context=SearchExecutionContext("third", 1, 2, 4, datetime.now(timezone.utc)),
            route_reason="future_fallback",
        )
        global_denied = await coordinator.search_once(
            image=_image(), attempt=SerpApiLensAttempt(),
            context=SearchExecutionContext("fourth", 1, 2, 5, datetime.now(timezone.utc)),
            route_reason="future_fallback",
        )
        await client.aclose()

        self.assertTrue(first.invoked)
        self.assertEqual(first.quota_decision, "committed")
        self.assertEqual(same_user.quota_decision, "user_daily_limit_exceeded")
        self.assertTrue(same_user.result.provider_available)
        self.assertFalse(same_user.result.search_invoked)
        self.assertEqual(same_user.result.error_category, "quota_exceeded")
        self.assertTrue(other_user.invoked)
        self.assertEqual(global_denied.quota_decision, "global_daily_limit_exceeded")

    async def test_provider_http_failure_commits_its_reservation_and_records_failure(self) -> None:
        responses = iter((
            httpx.Response(400, json={"error": "bad request"}),
            httpx.Response(200, json=_payload()),
        ))
        provider, client = _provider(lambda request: next(responses))
        coordinator = SerpApiLensRequestCoordinator(
            _settings(user_limit=1, global_limit=1), provider, self.accounting
        )
        now = datetime.now(timezone.utc)
        failure = await coordinator.search_once(
            image=_image(), attempt=SerpApiLensAttempt(),
            context=SearchExecutionContext("failure", 1, 2, 3, now),
            route_reason="future_fallback",
        )
        denied = await coordinator.search_once(
            image=_image(), attempt=SerpApiLensAttempt(),
            context=SearchExecutionContext("success", 1, 2, 3, datetime.now(timezone.utc)),
            route_reason="future_fallback",
        )
        await client.aclose()

        self.assertTrue(failure.invoked)
        self.assertEqual(failure.quota_decision, "committed")
        self.assertFalse(denied.invoked)
        self.assertEqual(denied.quota_decision, "user_daily_limit_exceeded")
        events = await self.repository.get_search_events_for_day(now.date())
        self.assertEqual(len(events), 1)
        self.assertEqual(
            (events[0].provider_name, events[0].operation_type, events[0].outcome),
            ("serpapi_lens", "serpapi_lens_search", "provider_error"),
        )

    async def test_retry_records_each_http_attempt_but_commits_one_hold(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            del request
            calls += 1
            return httpx.Response(500 if calls == 1 else 200, json=_payload())

        provider, client = _provider(handler)
        coordinator = SerpApiLensRequestCoordinator(_settings(), provider, self.accounting)
        now = datetime.now(timezone.utc)
        execution = await coordinator.search_once(
            image=_image(),
            attempt=SerpApiLensAttempt(),
            context=SearchExecutionContext("retry", 1, 2, 3, now),
            route_reason="future_fallback",
        )
        await client.aclose()

        events = await self.repository.get_search_events_for_day(now.date())
        self.assertTrue(execution.invoked)
        self.assertEqual(execution.quota_decision, "committed")
        self.assertEqual(calls, 2)
        self.assertEqual(
            [(event.query_index, event.outcome, event.error_category) for event in events],
            [(1, "provider_error", "provider_5xx"), (2, "success", None)],
        )
        connection = sqlite3.connect(self.repository.database_path)
        try:
            states = connection.execute(
                "SELECT state FROM reverse_image_search_reservations"
            ).fetchall()
        finally:
            connection.close()
        self.assertEqual(states, [("committed",)])

    async def test_post_http_normalizer_failure_records_attempt_and_commits_hold(self) -> None:
        provider, client = _provider(lambda request: httpx.Response(200, json=_payload()))
        coordinator = SerpApiLensRequestCoordinator(_settings(), provider, self.accounting)
        now = datetime.now(timezone.utc)
        with patch(
            "services.search.serpapi_google_lens_provider._normalize_response",
            side_effect=RuntimeError("fixture normalizer failure"),
        ):
            execution = await coordinator.search_once(
                image=_image(),
                attempt=SerpApiLensAttempt(),
                context=SearchExecutionContext("normalizer", 1, 2, 3, now),
                route_reason="future_fallback",
            )
        await client.aclose()

        events = await self.repository.get_search_events_for_day(now.date())
        self.assertTrue(execution.invoked)
        self.assertEqual(execution.quota_decision, "committed")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].error_category, "internal_response_processing_error")
        connection = sqlite3.connect(self.repository.database_path)
        try:
            states = connection.execute(
                "SELECT state FROM reverse_image_search_reservations"
            ).fetchall()
        finally:
            connection.close()
        self.assertEqual(states, [("committed",)])

    async def test_local_url_rejection_releases_hold_without_event(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            del request
            calls += 1
            return httpx.Response(200, json=_payload())

        provider, client = _provider(handler)
        coordinator = SerpApiLensRequestCoordinator(_settings(), provider, self.accounting)
        now = datetime.now(timezone.utc)
        execution = await coordinator.search_once(
            image=_image(source_url="https://localhost/fixture.png"),
            attempt=SerpApiLensAttempt(),
            context=SearchExecutionContext("local-rejected", 1, 2, 3, now),
            route_reason="future_fallback",
        )
        await client.aclose()

        self.assertEqual(calls, 0)
        self.assertFalse(execution.invoked)
        self.assertEqual(execution.quota_decision, "released")
        self.assertEqual(await self.repository.get_search_events_for_day(now.date()), ())
        connection = sqlite3.connect(self.repository.database_path)
        try:
            states = connection.execute(
                "SELECT state FROM reverse_image_search_reservations"
            ).fetchall()
        finally:
            connection.close()
        self.assertEqual(states, [("released",)])

    async def test_pre_http_release_failure_does_not_mask_lens_route_result(self) -> None:
        provider, client = _provider(lambda request: httpx.Response(200, json=_payload()))
        coordinator = SerpApiLensRequestCoordinator(
            _settings(), provider, _ReleaseFailingLensUsage()  # type: ignore[arg-type]
        )
        with self.assertLogs("services.search.serpapi_lens_request_coordinator", level="CRITICAL") as captured:
            execution = await coordinator.search_once(
                image=_image(source_url="https://localhost/fixture.png"),
                attempt=SerpApiLensAttempt(),
                context=SearchExecutionContext(
                    "release-failure", 1, 2, 3, datetime.now(timezone.utc)
                ),
                route_reason="future_fallback",
            )
        await client.aclose()

        self.assertFalse(execution.invoked)
        self.assertEqual(execution.result.error_category, "unsafe_image_url")
        self.assertIn("action=release", "\n".join(captured.output))

    async def test_unavailable_provider_has_no_call_hold_or_event(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            del request
            calls += 1
            return httpx.Response(200, json=_payload())

        provider, client = _provider(handler, api_key=None)
        coordinator = SerpApiLensRequestCoordinator(_settings(), provider, self.accounting)
        now = datetime.now(timezone.utc)
        execution = await coordinator.search_once(
            image=_image(),
            attempt=SerpApiLensAttempt(),
            context=SearchExecutionContext("unavailable", 1, 2, 3, now),
            route_reason="future_fallback",
        )
        await client.aclose()

        self.assertEqual(calls, 0)
        self.assertFalse(execution.invoked)
        self.assertEqual(execution.quota_decision, "provider_unavailable")
        self.assertEqual(await self.repository.get_search_events_for_day(now.date()), ())

    async def test_timeout_retries_commit_one_hold_and_two_attempt_events(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("fixture_timeout", request=request)

        provider, client = _provider(handler)
        coordinator = SerpApiLensRequestCoordinator(_settings(), provider, self.accounting)
        now = datetime.now(timezone.utc)
        execution = await coordinator.search_once(
            image=_image(),
            attempt=SerpApiLensAttempt(),
            context=SearchExecutionContext("timeout", 1, 2, 3, now),
            route_reason="future_fallback",
        )
        await client.aclose()

        self.assertTrue(execution.invoked)
        self.assertEqual(execution.quota_decision, "committed")
        events = await self.repository.get_search_events_for_day(now.date())
        self.assertEqual(len(events), 2)
        self.assertEqual(
            [(event.query_index, event.outcome, event.error_category) for event in events],
            [(1, "timeout", "timeout"), (2, "timeout", "timeout")],
        )

    async def test_default_config_enables_optional_serpapi_without_startup_secret_requirement(self) -> None:
        root = Path(__file__).resolve().parents[1]
        settings = load_bot_settings(root / "config" / "bot_config.json")
        image_research = settings.search.image_research
        assert image_research is not None
        self.assertTrue(image_research.serpapi_lens.enabled)
        self.assertEqual(image_research.serpapi_lens.api_key_env, "SERPAPI_API_KEY")


if __name__ == "__main__":
    unittest.main()
