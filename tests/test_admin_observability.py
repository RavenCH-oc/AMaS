"""Read-only admin observability adapter tests without Discord or provider calls."""

import unittest

from handlers.admin_observability import (
    AdminObservabilityHandler,
    InvalidRecentErrorHoursError,
)
from services.application.lifecycle import ApplicationLifecycle
from services.observability.error_classifier import ErrorCategory
from services.observability.health_registry import HealthRegistry
from services.version_info import VersionInfoService


class _FakeRepository:
    def __init__(self) -> None:
        self.calls = 0

    async def schema_version(self) -> int:
        self.calls += 1
        return 1


class AdminObservabilityHandlerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        lifecycle = ApplicationLifecycle()
        await lifecycle.mark_ready()
        registry = HealthRegistry(
            lifecycle, recent_error_capacity=10, rate_limits_enabled=True
        )
        await registry.mark_database_initialized()
        await registry.mark_provider_initialized("deepseek", "deepseek-v4-flash")
        await registry.mark_provider_initialized("qwen_vision", "qwen3.7-plus")
        await registry.mark_discord_ready()
        self.repository = _FakeRepository()
        self.handler = AdminObservabilityHandler(
            registry,
            lifecycle,
            self.repository,  # type: ignore[arg-type]
            VersionInfoService(),
            config_schema_version=1,
            text_model="deepseek-v4-flash",
            vision_model="qwen3.7-plus",
        )
        self.registry = registry

    async def test_health_is_read_only_and_has_no_provider_side_effect(self) -> None:
        snapshot = await self.handler.health()
        self.assertTrue(snapshot.ready)
        self.assertEqual(self.repository.calls, 0)

    async def test_version_and_recent_errors_are_bounded_content_free_metadata(self) -> None:
        info = await self.handler.version()
        self.assertEqual(info.text_model, "deepseek-v4-flash")
        self.assertEqual(info.vision_model, "qwen3.7-plus")
        self.assertEqual(info.config_schema_version, 1)
        self.assertEqual(self.repository.calls, 1)

        await self.registry.record_error(ErrorCategory.DISCORD_TRANSIENT)
        summaries = await self.handler.recent_errors(hours=1)
        self.assertEqual(summaries[0].category, ErrorCategory.DISCORD_TRANSIENT)
        with self.assertRaises(InvalidRecentErrorHoursError):
            await self.handler.recent_errors(hours=25)
