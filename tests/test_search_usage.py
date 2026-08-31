"""Offline content-free search usage and one-event quota tests."""

import asyncio
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from services.config_loader import (
    CostLimitSettings, ReverseImageSearchSettings, SearchLimitSettings,
    SerpApiLensSettings, LyricsSecondaryProviderSettings, UsagePricingSettings,
    UsageSettings,
)
from services.usage.cost_calculator import ProviderPricing
from services.usage.models import SearchUsageEvent
from services.usage.sqlite_usage_repository import (
    SCHEMA_VERSION, SQLiteUsageRepository, UsageRepositoryError,
)
from services.usage.usage_query_service import UsageQueryService
from services.search.models import SearchExecutionContext, SearchQuery, SearchResponse
from services.search.search_usage import SearchUsageAccountingService


def _reverse_settings(*, user_limit: int = 10, global_limit: int = 100) -> ReverseImageSearchSettings:
    return ReverseImageSearchSettings(
        enabled=True,
        provider="google_cloud_vision",
        api_key_env="GOOGLE_CLOUD_VISION_API_KEY",
        max_results=5,
        daily_user_limit=user_limit,
        daily_global_limit=global_limit,
        fallback_on_insufficient_text_search=True,
        timeout_seconds=15.0,
        max_retries=1,
        privacy_notice_enabled=True,
    )


def _serpapi_lens_settings(
    *, user_limit: int = 10, global_limit: int = 100,
) -> SerpApiLensSettings:
    return SerpApiLensSettings(
        enabled=True,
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


def _lyrics_secondary_settings(
    *, user_limit: int = 20, global_limit: int = 200,
) -> LyricsSecondaryProviderSettings:
    return LyricsSecondaryProviderSettings(
        enabled=True,
        provider="serpapi_google",
        max_queries=3,
        daily_user_limit=user_limit,
        daily_global_limit=global_limit,
        country="US",
        language="en",
        safe="active",
        timeout_seconds=20.0,
        max_retries=1,
    )


class SearchUsageTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        repository = SQLiteUsageRepository(Path(self._temporary.name) / "usage.sqlite3")
        await repository.initialize()
        pricing = UsagePricingSettings(
            currency="USD",
            deepseek=ProviderPricing(Decimal("0"), Decimal("0"), None),
            qwen_vision=ProviderPricing(Decimal("0"), Decimal("0"), None),
            brave_search_per_1000_requests=Decimal("5.00"),
        )
        settings = UsageSettings(
            database_path=repository.database_path, timezone=ZoneInfo("UTC"), retention_days=30,
            rate_limits=None,  # type: ignore[arg-type]
            pricing=pricing,
            cost_limits=CostLimitSettings(False, None, None, None),
        )
        self._settings = settings
        query = UsageQueryService(repository, timezone=ZoneInfo("UTC"), retention_days=30, pricing=pricing, cost_limits=settings.cost_limits)
        self.repository = repository
        self.service = SearchUsageAccountingService(
            repository, settings, query, SearchLimitSettings(3, 1, 2)
        )
        self.context = SearchExecutionContext(
            "parent", 10, 20, 30, datetime.now(timezone.utc)
        )

    async def asyncTearDown(self) -> None:
        await self.repository.aclose()
        self._temporary.cleanup()

    async def test_one_event_reservation_and_each_query_usage_are_separate(self) -> None:
        reservation = await self.service.reserve_event(self.context, ttl_seconds=60)
        response = SearchResponse(
            SearchQuery("q1", "safe", "user_explicit", 1), (), "brave", 12, True
        )
        await self.service.record_success(response, self.context, query_index=1)
        await self.service.commit(reservation)
        events = await self.repository.get_search_events_for_day(self.context.started_at_utc.date())
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].estimated_cost, Decimal("0.005"))
        self.assertNotIn("safe", repr(events[0]))

    async def test_one_shared_search_hold_records_multiple_external_provider_operations(self) -> None:
        reservation = await self.service.reserve_event(self.context, ttl_seconds=60)
        await self.service.record_external_result(
            context=self.context, provider_name="brave", operation_type="web_search",
            query_index=1, result_count=4, usable_result_count=3, duration_ms=12,
        )
        await self.service.record_external_result(
            context=self.context, provider_name="serpapi_google_text",
            operation_type="lyrics_secondary_search", query_index=1,
            result_count=2, usable_result_count=2, duration_ms=18,
        )
        await self.service.record_external_result(
            context=self.context, provider_name="youtube_data_api",
            operation_type="youtube_video_metadata", query_index=1,
            result_count=2, usable_result_count=1, duration_ms=22,
        )
        await self.service.commit(reservation)

        events = await self.repository.get_search_events_for_day(
            self.context.started_at_utc.date()
        )
        self.assertEqual(
            [("brave", "web_search"), ("serpapi_google_text", "lyrics_secondary_search"),
             ("youtube_data_api", "youtube_video_metadata")],
            [(item.provider_name, item.operation_type) for item in events],
        )
        self.assertEqual(Decimal("0.005"), events[0].estimated_cost)
        self.assertIsNone(events[1].estimated_cost)
        self.assertIsNone(events[2].estimated_cost)

    async def test_external_operations_reuse_one_original_context_across_taipei_midnight(self) -> None:
        started_at_utc = datetime(2026, 8, 4, 15, 59, 59, tzinfo=timezone.utc)
        context = SearchExecutionContext(
            "cross-midnight-parent", 10, 20, 30, started_at_utc
        )
        taipei_query = UsageQueryService(
            self.repository,
            timezone=ZoneInfo("Asia/Taipei"),
            retention_days=30,
            pricing=self._settings.pricing,
            cost_limits=self._settings.cost_limits,
        )
        service = SearchUsageAccountingService(
            self.repository,
            self._settings,
            taipei_query,
            SearchLimitSettings(3, 10, 20),
        )
        for provider_name, operation_type in (
            ("brave", "web_search"),
            ("serpapi_google_text", "lyrics_secondary_search"),
            ("youtube_data_api", "youtube_video_metadata"),
        ):
            await service.record_external_result(
                context=context,
                provider_name=provider_name,
                operation_type=operation_type,
                query_index=1,
                result_count=1,
                usable_result_count=1,
                duration_ms=1,
            )
        # Exact replay is idempotent and does not create another provider row.
        self.assertFalse(await service.record_external_result(
            context=context,
            provider_name="youtube_data_api",
            operation_type="youtube_video_metadata",
            query_index=1,
            result_count=1,
            usable_result_count=1,
            duration_ms=1,
        ))

        events = await self.repository.get_search_events_for_day(
            datetime(2026, 8, 4).date()
        )
        matching = [
            event for event in events
            if event.parent_request_id == context.request_id
        ]
        self.assertEqual(3, len(matching))
        self.assertTrue(all(event.occurred_at_utc == started_at_utc for event in matching))
        self.assertTrue(all(event.local_usage_date.isoformat() == "2026-08-04" for event in matching))

    async def test_search_event_replay_is_idempotent_but_mismatched_identity_fails_closed(self) -> None:
        event = SearchUsageEvent(
            event_id="stable-operation", parent_request_id=self.context.request_id,
            occurred_at_utc=self.context.started_at_utc,
            local_usage_date=self.context.started_at_utc.date(), guild_id=self.context.guild_id,
            user_id=self.context.user_id, provider_name="brave", operation_type="web_search",
            query_index=1, freshness=None, result_count=1, usable_result_count=1,
            outcome="success", duration_ms=1, estimated_cost=Decimal("0.005"),
            currency="USD", error_category=None,
        )
        self.assertTrue(await self.repository.insert_search_event(event))
        self.assertFalse(await self.repository.insert_search_event(event))
        with self.assertRaises(UsageRepositoryError):
            await self.repository.insert_search_event(replace(event, result_count=2))

    async def test_ledger_identity_mismatch_is_critical_but_does_not_raise_to_provider_flow(self) -> None:
        event = SearchUsageEvent(
            event_id="identity-log", parent_request_id=self.context.request_id,
            occurred_at_utc=self.context.started_at_utc,
            local_usage_date=self.context.started_at_utc.date(), guild_id=self.context.guild_id,
            user_id=self.context.user_id, provider_name="brave", operation_type="web_search",
            query_index=1, freshness=None, result_count=1, usable_result_count=1,
            outcome="success", duration_ms=1, estimated_cost=Decimal("0.005"),
            currency="USD", error_category=None,
        )

        async def reject(_event: SearchUsageEvent) -> bool:
            raise UsageRepositoryError("Search usage event identity mismatch.")

        self.repository.insert_search_event = reject  # type: ignore[method-assign]
        with self.assertLogs("services.search.search_usage", level="CRITICAL") as logs:
            recorded = await self.service._record_event(event)  # type: ignore[attr-defined]

        self.assertFalse(recorded)
        output = "\n".join(logs.output)
        self.assertIn("event_identity_mismatch=True", output)
        self.assertIn("provider_name=brave", output)
        self.assertIn("operation_type=web_search", output)
        self.assertIn("query_index=1", output)

    async def test_search_usage_ledger_has_no_content_columns(self) -> None:
        connection = sqlite3.connect(self.repository.database_path)
        try:
            columns = {
                row[1] for row in connection.execute(
                    "PRAGMA table_info(search_usage_events)"
                ).fetchall()
            }
        finally:
            connection.close()
        self.assertTrue({"event_id", "parent_request_id", "provider_name", "operation_type"} <= columns)
        self.assertFalse({"query", "title", "snippet", "url", "description", "video_id"} & columns)

    async def test_schema_v3_legacy_brave_search_query_row_remains_readable(self) -> None:
        connection = sqlite3.connect(self.repository.database_path)
        try:
            connection.execute(
                """INSERT INTO search_usage_events (
                    event_id, parent_request_id, occurred_at_utc, local_usage_date,
                    guild_id, user_id, provider_name, operation_type, query_index,
                    freshness, result_count, usable_result_count, outcome, duration_ms,
                    estimated_cost, currency, error_category
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    "legacy-brave-query", self.context.request_id,
                    self.context.started_at_utc.isoformat(),
                    self.context.started_at_utc.date().isoformat(), self.context.guild_id,
                    self.context.user_id, "brave", "search_query", 1, None, 1, 1,
                    "success", 1, "0.005", "USD", None,
                ),
            )
            connection.commit()
        finally:
            connection.close()
        events = await self.repository.get_search_events_for_day(
            self.context.started_at_utc.date()
        )
        self.assertEqual("search_query", events[0].operation_type)

    def test_provider_operation_matrix_rejects_invalid_combinations(self) -> None:
        common = dict(
            event_id="matrix", parent_request_id="parent",
            occurred_at_utc=datetime.now(timezone.utc),
            local_usage_date=datetime.now(timezone.utc).date(), guild_id=10, user_id=30,
            query_index=1, freshness=None, result_count=0, usable_result_count=0,
            outcome="success", duration_ms=1, estimated_cost=None, currency="USD",
            error_category=None,
        )
        for provider_name, operation_type in (
            ("brave", "youtube_search"),
            ("youtube_data_api", "web_search"),
            ("serpapi_google_text", "youtube_video_metadata"),
            ("google_cloud_vision", "serpapi_lens_search"),
            ("serpapi_lens", "google_cloud_vision_web_detection"),
        ):
            with self.assertRaises(ValueError):
                SearchUsageEvent(
                    **common, provider_name=provider_name,
                    operation_type=operation_type,
                )

    async def test_concurrent_daily_reservations_do_not_oversell(self) -> None:
        async def reserve(index: int):
            context = SearchExecutionContext(
                f"parent-{index}", 10, 20, 30, datetime.now(timezone.utc)
            )
            try:
                return await self.service.reserve_event(context, ttl_seconds=60)
            except Exception:
                return None

        first, second = await asyncio.gather(reserve(1), reserve(2))
        self.assertEqual(sum(item is not None for item in (first, second)), 1)

    async def test_reverse_image_search_user_and_global_daily_limits(self) -> None:
        first = await self.service.reserve_reverse_image_search(
            self.context, _reverse_settings(user_limit=1, global_limit=2), ttl_seconds=60
        )
        await self.service.commit_reverse_image_search(first)
        with self.assertRaisesRegex(Exception, "daily quota"):
            await self.service.reserve_reverse_image_search(
                self.context, _reverse_settings(user_limit=1, global_limit=2), ttl_seconds=60
            )

        other_user = SearchExecutionContext(
            "reverse-other", 10, 20, 31, datetime.now(timezone.utc)
        )
        second = await self.service.reserve_reverse_image_search(
            other_user, _reverse_settings(user_limit=1, global_limit=2), ttl_seconds=60
        )
        await self.service.commit_reverse_image_search(second)
        third_user = SearchExecutionContext(
            "reverse-third", 10, 20, 32, datetime.now(timezone.utc)
        )
        with self.assertRaisesRegex(Exception, "daily quota"):
            await self.service.reserve_reverse_image_search(
                third_user, _reverse_settings(user_limit=1, global_limit=2), ttl_seconds=60
            )

    async def test_google_vision_and_serpapi_lens_quota_operations_are_isolated(self) -> None:
        google = await self.service.reserve_reverse_image_search(
            self.context, _reverse_settings(user_limit=1, global_limit=1), ttl_seconds=60
        )
        await self.service.commit_reverse_image_search(google)

        serpapi = await self.service.reserve_serpapi_lens_search(
            self.context, _serpapi_lens_settings(user_limit=1, global_limit=1), ttl_seconds=60
        )
        self.assertEqual(serpapi.operation_type, "serpapi_lens_search")
        await self.service.commit_serpapi_lens_search(serpapi)

        with self.assertRaisesRegex(Exception, "daily quota"):
            await self.service.reserve_serpapi_lens_search(
                SearchExecutionContext(
                    "serpapi-second", 10, 20, 30, datetime.now(timezone.utc)
                ),
                _serpapi_lens_settings(user_limit=1, global_limit=1),
                ttl_seconds=60,
            )

    async def test_reverse_image_provider_operations_use_stable_distinct_child_reservations(self) -> None:
        google = await self.service.reserve_reverse_image_search(
            self.context, _reverse_settings(), ttl_seconds=60
        )
        lens = await self.service.reserve_serpapi_lens_search(
            self.context, _serpapi_lens_settings(), ttl_seconds=60
        )
        self.assertNotEqual(google.request_id, lens.request_id)
        self.assertEqual(
            google.request_id,
            self.service.reverse_image_reservation_request_id(
                self.context.request_id, "google_cloud_vision_web_detection"
            ),
        )
        self.assertEqual(
            lens.request_id,
            self.service.reverse_image_reservation_request_id(
                self.context.request_id, "serpapi_lens_search"
            ),
        )
        await self.service.record_external_result(
            context=self.context,
            provider_name="google_cloud_vision",
            operation_type="google_cloud_vision_web_detection",
            query_index=1,
            result_count=5,
            usable_result_count=3,
            duration_ms=7,
        )
        await self.service.record_external_result(
            context=self.context,
            provider_name="serpapi_lens",
            operation_type="serpapi_lens_search",
            query_index=1,
            result_count=15,
            usable_result_count=10,
            duration_ms=8,
        )
        await self.service.commit_reverse_image_search(google)
        await self.service.commit_serpapi_lens_search(lens)
        events = await self.repository.get_search_events_for_day(
            self.context.started_at_utc.date()
        )
        self.assertEqual(
            {
                ("google_cloud_vision", "google_cloud_vision_web_detection"),
                ("serpapi_lens", "serpapi_lens_search"),
            },
            {(event.provider_name, event.operation_type) for event in events},
        )

    async def test_lyric_serpapi_google_quota_is_separate_from_image_operations(self) -> None:
        lens = await self.service.reserve_serpapi_lens_search(
            self.context, _serpapi_lens_settings(user_limit=1, global_limit=1), ttl_seconds=60
        )
        await self.service.commit_serpapi_lens_search(lens)
        google_vision = await self.service.reserve_reverse_image_search(
            self.context, _reverse_settings(user_limit=1, global_limit=1), ttl_seconds=60
        )
        await self.service.commit_reverse_image_search(google_vision)

        lyric = await self.service.reserve_serpapi_google_text_search(
            self.context,
            _lyrics_secondary_settings(user_limit=1, global_limit=1),
            ttl_seconds=60,
        )
        self.assertEqual(lyric.operation_type, "serpapi_google_text_search")
        await self.service.commit_serpapi_google_text_search(lyric)
        with self.assertRaisesRegex(Exception, "daily quota"):
            await self.service.reserve_serpapi_google_text_search(
                SearchExecutionContext(
                    "lyric-second", 10, 20, 30, datetime.now(timezone.utc)
                ),
                _lyrics_secondary_settings(user_limit=1, global_limit=1),
                ttl_seconds=60,
            )

    async def test_local_reset_only_removes_one_users_serpapi_lens_reservations(self) -> None:
        google = await self.service.reserve_reverse_image_search(
            self.context, _reverse_settings(user_limit=1, global_limit=1), ttl_seconds=60
        )
        await self.service.commit_reverse_image_search(google)
        serpapi = await self.service.reserve_serpapi_lens_search(
            self.context, _serpapi_lens_settings(user_limit=1, global_limit=1), ttl_seconds=60
        )
        await self.service.commit_serpapi_lens_search(serpapi)

        deleted = await self.repository.clear_reverse_image_search_quota(
            local_usage_date=self.context.started_at_utc.date(),
            user_id=self.context.user_id,
            operation_type="serpapi_lens_search",
        )
        self.assertEqual(deleted, 1)
        restored_serpapi = await self.service.reserve_serpapi_lens_search(
            SearchExecutionContext(
                "serpapi-after-reset", 10, 20, 30, datetime.now(timezone.utc)
            ),
            _serpapi_lens_settings(user_limit=1, global_limit=1),
            ttl_seconds=60,
        )
        self.assertEqual(restored_serpapi.operation_type, "serpapi_lens_search")
        with self.assertRaisesRegex(Exception, "daily quota"):
            await self.service.reserve_reverse_image_search(
                SearchExecutionContext(
                    "google-still-limited", 10, 20, 30, datetime.now(timezone.utc)
                ),
                _reverse_settings(user_limit=1, global_limit=1),
                ttl_seconds=60,
            )

    async def test_existing_v1_usage_database_migrates_reverse_quota_operation(self) -> None:
        with tempfile.TemporaryDirectory() as directory_name:
            database_path = Path(directory_name) / "usage-v1.sqlite3"
            connection = sqlite3.connect(database_path)
            try:
                connection.execute("CREATE TABLE schema_version (version INTEGER NOT NULL)")
                connection.execute("INSERT INTO schema_version(version) VALUES (1)")
                connection.execute(
                    "CREATE TABLE reverse_image_search_reservations ("
                    "reservation_id TEXT PRIMARY KEY, request_id TEXT NOT NULL UNIQUE, "
                    "created_at_utc TEXT NOT NULL, expires_at_utc TEXT NOT NULL, "
                    "local_usage_date TEXT NOT NULL, guild_id INTEGER NULL, "
                    "user_id INTEGER NOT NULL, state TEXT NOT NULL)"
                )
                connection.commit()
            finally:
                connection.close()
            repository = SQLiteUsageRepository(database_path)
            await repository.initialize()
            self.assertEqual(await repository.schema_version(), SCHEMA_VERSION)
            connection = sqlite3.connect(database_path)
            try:
                columns = {
                    row[1]
                    for row in connection.execute(
                        "PRAGMA table_info(reverse_image_search_reservations)"
                    ).fetchall()
                }
            finally:
                connection.close()
            self.assertIn("operation_type", columns)
            await repository.aclose()
