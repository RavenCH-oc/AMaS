"""Focused contracts for B4's allowlisted admin-status surface."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

from handlers.admin_guard import ACCESS_DENIED_MESSAGE, AdminCommandGuard
from services.admin_access import AdminAccessControl
from services.admin_status.models import (
    AdminAvailability,
    AdminLifecycle,
    AdminStatusSnapshot,
    MaintenanceState,
)
from services.admin_status.projection import AdminStatusProjectionService
from services.admin_status.renderer import AdminStatusRenderer
from services.application.lifecycle import ApplicationLifecycle
from services.config_loader import AdminSettings
from services.observability.error_classifier import ErrorCategory
from services.observability.health_registry import HealthRegistry
from services.public_status.models import Availability, PublicStatusSnapshot
from services.public_status.projection import (
    PublicStatusCapabilities,
    PublicStatusProjectionService,
)


class _StaticPublicProjection:
    def __init__(self, snapshot: PublicStatusSnapshot | Exception) -> None:
        self.snapshot = snapshot
        self.calls = 0

    async def project(self) -> PublicStatusSnapshot:
        self.calls += 1
        if isinstance(self.snapshot, Exception):
            raise self.snapshot
        return self.snapshot


class _BrokenHealthRegistry:
    async def snapshot(self) -> object:
        raise RuntimeError("private health failure")


class _InactiveMaintenance:
    def is_active(self) -> bool:
        return False


def _public_snapshot(
    *,
    service: Availability = Availability.AVAILABLE,
    maintenance_active: bool = False,
    conversation: Availability = Availability.AVAILABLE,
    image_understanding: Availability = Availability.AVAILABLE,
    web_search: Availability = Availability.AVAILABLE,
    durable_memory_enabled: bool = True,
    quota_command: Availability = Availability.AVAILABLE,
) -> PublicStatusSnapshot:
    return PublicStatusSnapshot(
        service=service,
        maintenance_active=maintenance_active,
        conversation=conversation,
        natural_invocation=conversation,
        reply_to_bot=conversation,
        image_understanding=image_understanding,
        web_search=web_search,
        sourced_answers=web_search,
        durable_memory_enabled=durable_memory_enabled,
        quota_command=quota_command,
        notes=(),
    )


class AdminStatusProjectionTests(unittest.IsolatedAsyncioTestCase):
    async def _health_registry(
        self,
        *,
        memory_enabled: bool = True,
        memory_initialized: bool = True,
        page_enabled: bool = True,
        page_initialized: bool = True,
    ) -> HealthRegistry:
        lifecycle = ApplicationLifecycle()
        await lifecycle.mark_ready()
        registry = HealthRegistry(
            lifecycle,
            recent_error_capacity=8,
            rate_limits_enabled=True,
            memory_enabled=memory_enabled,
            page_fetch_enabled=page_enabled,
        )
        await registry.mark_discord_ready()
        await registry.mark_database_initialized()
        await registry.mark_provider_initialized("deepseek", "private-text-model")
        await registry.mark_provider_initialized("qwen_vision", "private-image-model")
        if memory_enabled and memory_initialized:
            await registry.mark_memory_initialized(1)
        if page_enabled and page_initialized:
            await registry.mark_page_fetch_initialized()
        return registry

    async def _projector(
        self,
        public: PublicStatusSnapshot | Exception,
        *,
        health: HealthRegistry | None = None,
        character_available: bool = True,
        user_help_available: bool = True,
    ) -> tuple[AdminStatusProjectionService, _StaticPublicProjection]:
        static_public = _StaticPublicProjection(public)
        if health is None:
            health = await self._health_registry()
        return (
            AdminStatusProjectionService(
                static_public,  # type: ignore[arg-type]
                health,
                character_experience_available=character_available,
                user_help_available=user_help_available,
            ),
            static_public,
        )

    async def test_healthy_projection_has_exact_allowlist_and_correct_counts(self) -> None:
        projector, public = await self._projector(_public_snapshot())

        snapshot = await projector.project()
        rendered = AdminStatusRenderer().render(snapshot)

        self.assertEqual(public.calls, 1)
        self.assertEqual(
            tuple(snapshot.__dataclass_fields__),
            (
                "lifecycle",
                "maintenance",
                "conversation",
                "character_experience_available",
                "image_understanding",
                "web_search",
                "sourced_answers",
                "memory_persistence_enabled",
                "quota_surface",
                "chat_runtime",
                "image_runtime",
                "search_runtime",
                "page_research",
                "durable_memory",
                "usage_quota",
                "public_status",
                "user_help",
                "public_command_count",
                "admin_command_count",
                "executable_command_count",
                "admin_help_visible_count",
                "user_help_visible_count",
                "internal_only_count",
                "legacy_retired_count",
            ),
        )
        self.assertEqual(snapshot.lifecycle, AdminLifecycle.READY)
        self.assertEqual(snapshot.maintenance, MaintenanceState.INACTIVE)
        self.assertTrue(snapshot.character_experience_available)
        self.assertTrue(snapshot.memory_persistence_enabled)
        self.assertTrue(all(
            value is AdminAvailability.HEALTHY
            for value in (
                snapshot.conversation,
                snapshot.image_understanding,
                snapshot.web_search,
                snapshot.sourced_answers,
                snapshot.quota_surface,
                snapshot.chat_runtime,
                snapshot.image_runtime,
                snapshot.search_runtime,
                snapshot.page_research,
                snapshot.durable_memory,
                snapshot.usage_quota,
                snapshot.public_status,
                snapshot.user_help,
            )
        ))
        self.assertEqual(snapshot.public_command_count, 5)
        self.assertEqual(snapshot.admin_command_count, 52)
        self.assertEqual(snapshot.executable_command_count, 57)
        self.assertEqual(snapshot.admin_help_visible_count, 45)
        self.assertEqual(snapshot.user_help_visible_count, 5)
        self.assertEqual(snapshot.internal_only_count, 7)
        self.assertEqual(snapshot.legacy_retired_count, 0)
        self.assertLess(len(rendered), 1_800)

    async def test_maintenance_and_b1_public_projection_are_reused(self) -> None:
        projector, public = await self._projector(
            _public_snapshot(
                service=Availability.MAINTENANCE,
                maintenance_active=True,
                conversation=Availability.MAINTENANCE,
                image_understanding=Availability.MAINTENANCE,
                web_search=Availability.MAINTENANCE,
                quota_command=Availability.MAINTENANCE,
            )
        )

        snapshot = await projector.project()

        self.assertEqual(public.calls, 1)
        self.assertEqual(snapshot.maintenance, MaintenanceState.ACTIVE)
        self.assertEqual(snapshot.conversation, AdminAvailability.DEGRADED)
        self.assertEqual(snapshot.chat_runtime, AdminAvailability.DEGRADED)
        self.assertEqual(snapshot.image_runtime, AdminAvailability.DEGRADED)
        self.assertEqual(snapshot.search_runtime, AdminAvailability.DEGRADED)
        self.assertEqual(snapshot.usage_quota, AdminAvailability.DEGRADED)
        self.assertEqual(snapshot.public_status, AdminAvailability.DEGRADED)

    async def test_chat_image_and_search_degrade_independently(self) -> None:
        chat, _ = await self._projector(
            _public_snapshot(conversation=Availability.DEGRADED)
        )
        image_disabled, _ = await self._projector(
            _public_snapshot(image_understanding=Availability.DISABLED)
        )
        image_unavailable, _ = await self._projector(
            _public_snapshot(image_understanding=Availability.DEGRADED)
        )
        search_disabled, _ = await self._projector(
            _public_snapshot(web_search=Availability.DISABLED)
        )
        search_unavailable, _ = await self._projector(
            _public_snapshot(web_search=Availability.DEGRADED)
        )
        quota_unavailable, _ = await self._projector(
            _public_snapshot(quota_command=Availability.DEGRADED)
        )

        self.assertEqual((await chat.project()).chat_runtime, AdminAvailability.DEGRADED)
        self.assertEqual((await image_disabled.project()).image_runtime, AdminAvailability.DISABLED)
        self.assertEqual((await image_unavailable.project()).image_runtime, AdminAvailability.DEGRADED)
        self.assertEqual((await search_disabled.project()).search_runtime, AdminAvailability.DISABLED)
        self.assertEqual((await search_unavailable.project()).search_runtime, AdminAvailability.DEGRADED)
        self.assertEqual((await quota_unavailable.project()).usage_quota, AdminAvailability.DEGRADED)
        self.assertEqual((await image_disabled.project()).conversation, AdminAvailability.HEALTHY)
        self.assertEqual((await search_unavailable.project()).conversation, AdminAvailability.HEALTHY)

    async def test_page_memory_and_optional_source_failure_degrade_safely(self) -> None:
        page_unavailable_health = await self._health_registry(page_initialized=False)
        page, _ = await self._projector(_public_snapshot(), health=page_unavailable_health)
        disabled_memory_health = await self._health_registry(memory_enabled=False)
        disabled_memory, _ = await self._projector(
            _public_snapshot(durable_memory_enabled=False), health=disabled_memory_health
        )
        degraded_memory_health = await self._health_registry()
        await degraded_memory_health.record_memory_error(ErrorCategory.DATABASE)
        degraded_memory, _ = await self._projector(
            _public_snapshot(), health=degraded_memory_health
        )
        unavailable, _ = await self._projector(
            RuntimeError("private provider model key path error"),
            health=_BrokenHealthRegistry(),  # type: ignore[arg-type]
            user_help_available=False,
        )

        self.assertEqual((await page.project()).page_research, AdminAvailability.UNAVAILABLE)
        self.assertEqual((await disabled_memory.project()).durable_memory, AdminAvailability.DISABLED)
        self.assertEqual((await degraded_memory.project()).durable_memory, AdminAvailability.DEGRADED)
        missing = await unavailable.project()
        self.assertEqual(missing.lifecycle, AdminLifecycle.UNKNOWN)
        self.assertEqual(missing.maintenance, MaintenanceState.UNKNOWN)
        self.assertEqual(missing.public_status, AdminAvailability.UNAVAILABLE)
        self.assertEqual(missing.page_research, AdminAvailability.UNAVAILABLE)
        self.assertEqual(missing.user_help, AdminAvailability.UNAVAILABLE)

    async def test_snapshot_and_renderer_never_admit_private_operational_data(self) -> None:
        projector, _ = await self._projector(_public_snapshot())
        snapshot = await projector.project()
        rendered = AdminStatusRenderer().render(snapshot)

        for forbidden in (
            "private-text-model",
            "private-image-model",
            "private-provider",
            "api_key",
            "secret",
            "C:\\\\",
            "192.168.",
            "raw error",
            "stack trace",
            "system prompt",
            "conversation contents",
            "announcement",
            "updater",
            "deployment",
            "7002bd50",
        ):
            self.assertNotIn(forbidden.casefold(), repr(snapshot).casefold())
            self.assertNotIn(forbidden.casefold(), rendered.casefold())

    def test_renderer_is_deterministic_and_accepts_only_snapshot(self) -> None:
        snapshot = AdminStatusSnapshot(
            lifecycle=AdminLifecycle.READY,
            maintenance=MaintenanceState.INACTIVE,
            conversation=AdminAvailability.HEALTHY,
            character_experience_available=True,
            image_understanding=AdminAvailability.HEALTHY,
            web_search=AdminAvailability.DEGRADED,
            sourced_answers=AdminAvailability.DEGRADED,
            memory_persistence_enabled=True,
            quota_surface=AdminAvailability.HEALTHY,
            chat_runtime=AdminAvailability.HEALTHY,
            image_runtime=AdminAvailability.HEALTHY,
            search_runtime=AdminAvailability.DEGRADED,
            page_research=AdminAvailability.UNAVAILABLE,
            durable_memory=AdminAvailability.HEALTHY,
            usage_quota=AdminAvailability.HEALTHY,
            public_status=AdminAvailability.HEALTHY,
            user_help=AdminAvailability.HEALTHY,
            public_command_count=5,
            admin_command_count=59,
            executable_command_count=64,
            admin_help_visible_count=45,
            user_help_visible_count=5,
            internal_only_count=7,
            legacy_retired_count=7,
        )
        renderer = AdminStatusRenderer()

        self.assertEqual(renderer.render(snapshot), renderer.render(snapshot))
        self.assertLess(len(renderer.render(snapshot)), 1_800)
        with self.assertRaises(TypeError):
            renderer.render(object())  # type: ignore[arg-type]


class _Response:
    def __init__(self) -> None:
        self.messages: list[tuple[str, bool]] = []

    def is_done(self) -> bool:
        return bool(self.messages)

    async def send_message(self, content: str, *, ephemeral: bool = False) -> None:
        self.messages.append((content, ephemeral))


class _Followup:
    async def send(self, *_args: object, **_kwargs: object) -> None:
        raise AssertionError("Admin status must not defer or use followups.")


class _Interaction:
    def __init__(self, *, user_id: int = 9, channel_id: int | None = 500) -> None:
        self.user = SimpleNamespace(id=user_id)
        self.guild_id = 100 if channel_id is not None else None
        self.channel_id = channel_id
        self.response = _Response()
        self.followup = _Followup()

    @property
    def channel(self) -> object:
        raise AssertionError("Admin status must not access or send to a channel.")


class _AdminStatusHandler:
    def __init__(self) -> None:
        self.render_calls = 0

    async def render(self) -> str:
        self.render_calls += 1
        return "AMaS Admin Status\n整體\n- 生命週期：就緒"


class AdminStatusCommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        import main

        self.main = main
        self.original_guard = main.bot.admin_guard
        self.original_handler = main.bot.admin_status_handler
        self.handler = _AdminStatusHandler()
        main.bot.admin_guard = AdminCommandGuard(
            AdminAccessControl(
                AdminSettings(
                    owner_user_ids=frozenset({9}),
                    admin_channel_ids=frozenset({500}),
                )
            )
        )
        main.bot.admin_status_handler = self.handler  # type: ignore[assignment]

    def tearDown(self) -> None:
        self.main.bot.admin_guard = self.original_guard
        self.main.bot.admin_status_handler = self.original_handler

    async def test_owner_in_admin_channel_gets_ephemeral_read_only_status(self) -> None:
        interaction = _Interaction()

        await self.main.status_admin.callback(interaction)

        self.assertEqual(self.handler.render_calls, 1)
        self.assertEqual(
            interaction.response.messages,
            [("AMaS Admin Status\n整體\n- 生命週期：就緒", True)],
        )

    async def test_unauthorized_and_wrong_channel_are_denied_before_projection(self) -> None:
        denied_owner = _Interaction(user_id=10)
        denied_channel = _Interaction(channel_id=501)

        await self.main.status_admin.callback(denied_owner)
        await self.main.status_admin.callback(denied_channel)

        self.assertEqual(self.handler.render_calls, 0)
        self.assertEqual(denied_owner.response.messages, [(ACCESS_DENIED_MESSAGE, True)])
        self.assertEqual(denied_channel.response.messages, [(ACCESS_DENIED_MESSAGE, True)])


class AdminStatusUsesB1ProjectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_b1_projection_is_safe_to_reuse(self) -> None:
        lifecycle = ApplicationLifecycle()
        await lifecycle.mark_ready()
        health = HealthRegistry(
            lifecycle,
            recent_error_capacity=8,
            rate_limits_enabled=True,
            memory_enabled=False,
            search_enabled=False,
        )
        await health.mark_discord_ready()
        await health.mark_database_initialized()
        await health.mark_provider_initialized("deepseek", "private-text-model")
        await health.mark_provider_initialized("qwen_vision", "private-image-model")
        b1_projection = PublicStatusProjectionService(
            health,
            _InactiveMaintenance(),  # type: ignore[arg-type]
            PublicStatusCapabilities(
                natural_invocation_enabled=True,
                reply_to_bot_enabled=True,
                image_intake_enabled=True,
                quota_command_enabled=True,
            ),
        )
        snapshot = await AdminStatusProjectionService(
            b1_projection,
            health,
            character_experience_available=False,
            user_help_available=True,
        ).project()

        self.assertEqual(snapshot.conversation, AdminAvailability.HEALTHY)
        self.assertEqual(snapshot.image_runtime, AdminAvailability.HEALTHY)
        self.assertEqual(snapshot.search_runtime, AdminAvailability.DISABLED)
        self.assertFalse(snapshot.memory_persistence_enabled)


if __name__ == "__main__":
    unittest.main()
