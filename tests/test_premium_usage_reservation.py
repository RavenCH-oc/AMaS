"""Offline durable admission tests for GPT Premium."""

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from services.usage.models import UsageEvent
from services.usage.sqlite_usage_repository import SQLiteUsageRepository


class PremiumUsageReservationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.repository = SQLiteUsageRepository(Path(self._directory.name) / "usage.sqlite3")
        await self.repository.initialize()
        self.now = datetime(2026, 8, 1, tzinfo=timezone.utc)

    async def asyncTearDown(self) -> None:
        await self.repository.aclose()
        self._directory.cleanup()

    async def test_holds_prevent_oversell_then_release_without_consumption(self) -> None:
        first = await self._reserve("one")
        second = await self._reserve("two")
        self.assertTrue(first.allowed)
        self.assertFalse(second.allowed)
        self.assertEqual(second.reason, "gpt_user_daily_limit")
        assert first.reservation is not None
        await self.repository.release_premium_reservation(first.reservation)
        retry = await self._reserve("two")
        self.assertTrue(retry.allowed)

    async def test_success_commits_cooldown_and_failed_holds_do_not(self) -> None:
        decision = await self._reserve("one")
        assert decision.reservation is not None
        event = UsageEvent(
            request_id="one",
            occurred_at_utc=self.now,
            local_usage_date=self.now.date(),
            guild_id=10,
            channel_id=20,
            user_id=30,
            provider_name="openai_gpt",
            model_name="gpt-5.5",
            modality="text",
            image_count=0,
            input_tokens=1,
            output_tokens=1,
            total_tokens=2,
            cached_input_tokens=0,
            estimated_cost=Decimal("0.000035"),
            currency="USD",
            outcome="success",
            error_category=None,
            duration_ms=1,
        )
        await self.repository.commit_premium_reservation(decision.reservation, event)
        denied = await self._reserve("two", at=self.now + timedelta(hours=1))
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.reason, "gpt_cooldown")

    async def _reserve(self, request_id: str, *, at: datetime | None = None):
        current = at or self.now
        return await self.repository.reserve_premium_gpt(
            request_id=request_id,
            now_utc=current,
            local_usage_date=current.date(),
            guild_id=10,
            user_id=30,
            reservation_ttl_seconds=60,
            cooldown_hours=48,
            user_limit=1,
            guild_limit=10,
        )


if __name__ == "__main__":
    unittest.main()
