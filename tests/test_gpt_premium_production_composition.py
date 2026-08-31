"""Guard the real BotSettings-to-premium-admission composition path."""

import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from services.config_loader import load_bot_settings
from services.usage.usage_accounting import UsageAccountingService
from services.usage.usage_query_service import UsageQueryService
from services.usage.sqlite_usage_repository import SQLiteUsageRepository


class GPTPremiumProductionCompositionTests(unittest.IsolatedAsyncioTestCase):
    async def test_bot_settings_injects_premium_settings_separately_from_usage(self) -> None:
        settings = load_bot_settings()
        with tempfile.TemporaryDirectory() as directory:
            repository = SQLiteUsageRepository(Path(directory) / "usage.sqlite3")
            await repository.initialize()
            query = UsageQueryService(
                repository, timezone=settings.usage.timezone,
                retention_days=settings.usage.retention_days,
                pricing=settings.usage.pricing, cost_limits=settings.usage.cost_limits,
            )
            accounting = UsageAccountingService(
                repository, settings.usage, query, settings.gpt_premium
            )
            decision = await accounting.reserve_premium_gpt(
                request_id="production-composition", user_id=10, guild_id=20,
                reservation_ttl_seconds=60, now_utc=datetime.now(UTC),
            )
            self.assertTrue(decision.allowed)
            await repository.aclose()

