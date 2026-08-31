"""Tests for Decimal-safe usage aggregates and soft cost ceilings."""

import tempfile
import unittest
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from services.config_loader import CostLimitSettings, UsagePricingSettings
from services.usage.cost_calculator import ProviderPricing
from services.usage.models import UsageEvent
from services.usage.sqlite_usage_repository import SQLiteUsageRepository
from services.usage.usage_query_service import UsageQueryService


def event(
    *,
    user_id: int,
    guild_id: int | None,
    cost: Decimal | None,
    modality: str,
    provider_name: str | None = None,
) -> UsageEvent:
    return UsageEvent(
        request_id=str(uuid4()),
        occurred_at_utc=datetime(2026, 7, 31, tzinfo=timezone.utc),
        local_usage_date=date(2026, 7, 31),
        guild_id=guild_id,
        channel_id=1,
        user_id=user_id,
        provider_name=provider_name
        or ("qwen_vision" if modality == "image" else "deepseek"),
        model_name="model",
        modality=modality,
        image_count=2 if modality == "image" else 0,
        input_tokens=10,
        output_tokens=2,
        total_tokens=12,
        cached_input_tokens=1,
        estimated_cost=cost,
        currency="USD",
        outcome="success",
        error_category=None,
        duration_ms=1,
    )


class UsageQueryServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.repository = SQLiteUsageRepository(
            Path(self._temporary_directory.name) / "usage.sqlite3"
        )
        await self.repository.initialize()
        pricing = UsagePricingSettings(
            "USD",
            ProviderPricing(Decimal("1"), Decimal("1"), None),
            ProviderPricing(Decimal("1"), Decimal("1"), None),
        )
        self.service = UsageQueryService(
            self.repository,
            timezone=ZoneInfo("Asia/Taipei"),
            retention_days=180,
            pricing=pricing,
            cost_limits=CostLimitSettings(
                True, Decimal("1.0"), Decimal("0.8"), Decimal("0.5")
            ),
        )

    async def asyncTearDown(self) -> None:
        await self.repository.aclose()
        self._temporary_directory.cleanup()

    async def test_aggregates_tokens_costs_and_unknown_cost_without_float_sum(self) -> None:
        await self.repository.insert_event(
            event(user_id=1, guild_id=10, cost=Decimal("0.1"), modality="text")
        )
        await self.repository.insert_event(
            event(user_id=1, guild_id=10, cost=Decimal("0.2"), modality="image")
        )
        unknown = event(user_id=2, guild_id=10, cost=None, modality="text")
        await self.repository.insert_event(unknown)
        report = await self.service.get_daily_summary(date(2026, 7, 31))
        self.assertEqual(report.estimated_cost, Decimal("0.3"))
        self.assertEqual(report.unknown_cost_request_count, 1)
        self.assertEqual(report.qwen_image_requests, 1)
        user = await self.service.get_user_summary(1, date(2026, 7, 31), date(2026, 7, 31))
        self.assertEqual(user.successful_image_requests, 1)
        self.assertEqual(user.image_count, 2)

    async def test_quota_and_cost_limits_use_local_settled_events_only(self) -> None:
        await self.repository.insert_event(
            event(user_id=1, guild_id=10, cost=Decimal("0.5"), modality="image")
        )
        quota = await self.service.get_quota_status(1, 10, date(2026, 7, 31))
        self.assertEqual(quota.user_successful_images, 2)
        self.assertEqual(quota.guild_successful_images, 2)
        decision = await self.service.check_cost_limits(
            user_id=1, guild_id=10, local_usage_date=date(2026, 7, 31)
        )
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.reason, "user_daily_cost")

    async def test_self_service_daily_quota_never_includes_another_user(self) -> None:
        await self.repository.insert_event(
            event(user_id=1, guild_id=10, cost=Decimal("0.1"), modality="text")
        )
        await self.repository.insert_event(
            event(user_id=2, guild_id=10, cost=Decimal("0.1"), modality="image")
        )
        quota = await self.service.get_user_daily_quota_summary(
            1, date(2026, 7, 31)
        )
        self.assertEqual(quota.successful_chat_requests, 1)
        self.assertEqual(quota.input_tokens, 10)
        self.assertEqual(quota.successful_images, 0)
        self.assertEqual(quota.search_requests, 0)

    async def test_character_requests_are_included_in_the_qwen_text_summary(self) -> None:
        await self.repository.insert_event(
            event(
                user_id=1,
                guild_id=10,
                cost=Decimal("0.1"),
                modality="text",
                provider_name="qwen_character",
            )
        )

        report = await self.service.get_daily_summary(date(2026, 7, 31))

        self.assertEqual(report.qwen_text_requests, 1)


if __name__ == "__main__":
    unittest.main()
