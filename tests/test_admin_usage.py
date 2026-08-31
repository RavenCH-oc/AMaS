"""Tests for safe admin usage query operations without Discord interactions."""

import tempfile
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from handlers.admin_usage import AdminUsageHandler, InvalidUsageDaysError
from services.config_loader import (
    CostLimitSettings,
    RateLimitSettings,
    UsagePricingSettings,
)
from services.usage.cost_calculator import ProviderPricing
from services.usage.sqlite_usage_repository import SQLiteUsageRepository
from services.usage.usage_query_service import UsageQueryService


class AdminUsageHandlerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        repository = SQLiteUsageRepository(
            Path(self._temporary_directory.name) / "usage.sqlite3"
        )
        await repository.initialize()
        query = UsageQueryService(
            repository,
            timezone=ZoneInfo("Asia/Taipei"),
            retention_days=180,
            pricing=UsagePricingSettings(
                "USD", ProviderPricing(Decimal("0"), Decimal("0"), None),
                ProviderPricing(Decimal("0"), Decimal("0"), None),
            ),
            cost_limits=CostLimitSettings(False, None, None, None),
        )
        self.handler = AdminUsageHandler(
            query,
            RateLimitSettings(True, 8, 3, 30, 150, 4, 2),
            cost_limits_enabled=False,
            retention_days=180,
        )
        self.repository = repository

    async def asyncTearDown(self) -> None:
        await self.repository.aclose()
        self._temporary_directory.cleanup()

    async def test_configuration_and_days_boundary_are_safe(self) -> None:
        status = self.handler.configuration_status()
        self.assertEqual(status.user_requests_per_minute, 8)
        self.assertFalse(status.cost_limits_enabled)
        with self.assertRaises(InvalidUsageDaysError):
            await self.handler.user(user_id=1, days=31, local_date=date.today())
        report = await self.handler.user(user_id=1, days=1, local_date=date.today())
        self.assertEqual(report.user_id, 1)

    async def test_cleanup_preview_does_not_delete(self) -> None:
        count, deleted = await self.handler.cleanup(confirm=False)
        self.assertEqual(count, 0)
        self.assertFalse(deleted)


if __name__ == "__main__":
    unittest.main()
