"""Offline contracts for the narrow public-status projection and renderer."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
import tempfile
import unittest

from services.application.lifecycle import ApplicationLifecycle
from services.maintenance.file_repository import FileMaintenanceStateRepository
from services.maintenance.service import MaintenanceModeService
from services.observability.health_registry import HealthRegistry
from services.public_status.models import Availability, PublicStatusSnapshot
from services.public_status.projection import (
    PublicStatusCapabilities,
    PublicStatusProjectionService,
)
from services.public_status.renderer import PublicStatusRenderer


class PublicStatusProjectionTests(unittest.IsolatedAsyncioTestCase):
    async def _projector(
        self,
        *,
        memory_enabled: bool = True,
        search_enabled: bool = True,
        search_ready: bool = True,
        image_ready: bool = True,
        text_ready: bool = True,
        image_intake_enabled: bool = True,
    ) -> tuple[PublicStatusProjectionService, MaintenanceModeService]:
        lifecycle = ApplicationLifecycle()
        await lifecycle.mark_ready()
        registry = HealthRegistry(
            lifecycle,
            recent_error_capacity=8,
            rate_limits_enabled=True,
            memory_enabled=memory_enabled,
            search_enabled=search_enabled,
            search_explicit_command_enabled=search_enabled,
        )
        await registry.mark_discord_ready()
        await registry.mark_database_initialized()
        if memory_enabled:
            await registry.mark_memory_initialized(1)
        if text_ready:
            await registry.mark_provider_initialized("deepseek", "private-text-model")
        if image_ready:
            await registry.mark_provider_initialized("qwen_vision", "private-image-model")
        if search_ready and search_enabled:
            await registry.mark_search_initialized(
                provider_configured=True,
                fake_provider_active=False,
                provider_name="private-search-provider",
            )
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        maintenance = MaintenanceModeService(
            FileMaintenanceStateRepository(Path(temporary_directory.name) / "maintenance.json")
        )
        return (
            PublicStatusProjectionService(
                registry,
                maintenance,
                PublicStatusCapabilities(
                    natural_invocation_enabled=True,
                    reply_to_bot_enabled=True,
                    image_intake_enabled=image_intake_enabled,
                    quota_command_enabled=True,
                ),
            ),
            maintenance,
        )

    async def test_normal_projection_has_only_allowlisted_public_fields(self) -> None:
        projector, _maintenance = await self._projector()

        snapshot = await projector.project()
        rendered = PublicStatusRenderer().render(snapshot)

        self.assertEqual(
            tuple(snapshot.__dataclass_fields__),
            (
                "service",
                "maintenance_active",
                "conversation",
                "natural_invocation",
                "reply_to_bot",
                "image_understanding",
                "web_search",
                "sourced_answers",
                "durable_memory_enabled",
                "quota_command",
                "notes",
            ),
        )
        self.assertEqual(snapshot.service, Availability.AVAILABLE)
        self.assertTrue(snapshot.durable_memory_enabled)
        self.assertTrue(all(value is Availability.AVAILABLE for value in (
            snapshot.conversation,
            snapshot.natural_invocation,
            snapshot.reply_to_bot,
            snapshot.image_understanding,
            snapshot.web_search,
            snapshot.sourced_answers,
            snapshot.quota_command,
        )))
        for forbidden in (
            "private-text-model",
            "private-image-model",
            "private-search-provider",
            "123456789",
            "C:\\",
            "API_KEY",
            "192.168.",
            "trace",
            "updater",
            "exception",
        ):
            self.assertNotIn(forbidden.casefold(), repr(snapshot).casefold())
            self.assertNotIn(forbidden.casefold(), rendered.casefold())

    async def test_maintenance_overrides_service_and_request_capabilities(self) -> None:
        projector, maintenance = await self._projector()
        maintenance.enable(actor_user_id="1", changed_at_utc=datetime.now(UTC))

        snapshot = await projector.project()

        self.assertTrue(snapshot.maintenance_active)
        self.assertEqual(snapshot.service, Availability.MAINTENANCE)
        self.assertEqual(snapshot.conversation, Availability.MAINTENANCE)
        self.assertEqual(snapshot.natural_invocation, Availability.MAINTENANCE)
        self.assertEqual(snapshot.reply_to_bot, Availability.MAINTENANCE)

    async def test_search_can_be_unavailable_without_marking_conversation_down(self) -> None:
        disabled, _ = await self._projector(search_enabled=False)
        unavailable, _ = await self._projector(search_ready=False)

        disabled_snapshot = await disabled.project()
        unavailable_snapshot = await unavailable.project()

        self.assertEqual(disabled_snapshot.conversation, Availability.AVAILABLE)
        self.assertEqual(disabled_snapshot.web_search, Availability.DISABLED)
        self.assertEqual(unavailable_snapshot.conversation, Availability.AVAILABLE)
        self.assertEqual(unavailable_snapshot.web_search, Availability.DEGRADED)

    async def test_image_can_be_disabled_or_unavailable_without_marking_text_down(self) -> None:
        disabled, _ = await self._projector(image_intake_enabled=False)
        unavailable, _ = await self._projector(image_ready=False)

        disabled_snapshot = await disabled.project()
        unavailable_snapshot = await unavailable.project()

        self.assertEqual(disabled_snapshot.conversation, Availability.AVAILABLE)
        self.assertEqual(disabled_snapshot.image_understanding, Availability.DISABLED)
        self.assertEqual(unavailable_snapshot.conversation, Availability.AVAILABLE)
        self.assertEqual(unavailable_snapshot.image_understanding, Availability.DEGRADED)

    async def test_memory_is_only_publicly_enabled_or_disabled(self) -> None:
        enabled, _ = await self._projector(memory_enabled=True)
        disabled, _ = await self._projector(memory_enabled=False)

        self.assertTrue((await enabled.project()).durable_memory_enabled)
        self.assertFalse((await disabled.project()).durable_memory_enabled)

    async def test_uninitialized_text_provider_is_never_reported_available(self) -> None:
        projector, _ = await self._projector(text_ready=False)

        snapshot = await projector.project()

        self.assertEqual(snapshot.service, Availability.DEGRADED)
        self.assertEqual(snapshot.conversation, Availability.DEGRADED)
        self.assertNotEqual(snapshot.conversation, Availability.AVAILABLE)


class PublicStatusRendererTests(unittest.TestCase):
    def test_renderer_is_deterministic_concise_and_free_of_internal_terminology(self) -> None:
        snapshot = PublicStatusSnapshot(
            service=Availability.AVAILABLE,
            maintenance_active=False,
            conversation=Availability.AVAILABLE,
            natural_invocation=Availability.AVAILABLE,
            reply_to_bot=Availability.AVAILABLE,
            image_understanding=Availability.DEGRADED,
            web_search=Availability.DEGRADED,
            sourced_answers=Availability.DEGRADED,
            durable_memory_enabled=True,
            quota_command=Availability.AVAILABLE,
            notes=(),
        )
        renderer = PublicStatusRenderer()

        first = renderer.render(snapshot)
        second = renderer.render(snapshot)

        self.assertEqual(first, second)
        self.assertLess(len(first), 1_800)
        self.assertIn("AMaS Current Status", first)
        self.assertIn("/quota", first)
        for forbidden in ("provider", "model", "api", "internal", "phase", "a/b", "123456789"):
            self.assertNotIn(forbidden, first.casefold())
