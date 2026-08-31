"""Discord command boundary tests for Creator-only resonance administration."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from inspect import signature
from unittest.mock import patch

from handlers.admin_guard import AdminCommandGuard
from handlers.admin_maintenance import AdminMaintenanceHandler
from handlers.admin_resonance import AdminResonanceHandler
from handlers.admin_resonance_freeze import AdminResonanceFreezeHandler
from services.admin_access import AdminAccessControl
from services.config_loader import (
    AdminSettings,
    PersonaSettings,
    ResonancePersistenceSettings,
    ResonancePolicySettings,
)
from services.persona.resonance_admin_service import ResonanceAdminService
from services.persona.file_resonance_freeze_repository import (
    FileResonanceFreezeStateRepository,
)
from services.persona.resonance_freeze_service import ResonanceFreezeService
from services.persona.resonance_policy_application import ResonancePolicyApplicationService
from services.persona.resonance_policy_engine import ResonancePolicyEngine
from services.persona.resonance_policy_models import (
    ResonancePolicySignal,
    ResonancePolicySignalSource,
    ResonancePolicySignalType,
)
from services.persona.sqlite_resonance_repository import SQLiteResonanceRepository
from services.maintenance.file_repository import FileMaintenanceStateRepository
from services.maintenance.guard import MaintenanceRequestGuard
from services.maintenance.service import MaintenanceModeService
from services.updater.file_application_repository import FileUpdateApplicationRepository
from services.updater.maintenance_interlock import UpdateMaintenanceInterlock
from services.updater.operation_coordinator import UpdateOperationCoordinator


class _Response:
    def __init__(self) -> None:
        self.messages: list[tuple[str, bool]] = []

    def is_done(self) -> bool:
        return False

    async def send_message(self, content: str, *, ephemeral: bool = False) -> None:
        self.messages.append((content, ephemeral))


class _Followup:
    async def send(self, content: str, *, ephemeral: bool = False) -> None:
        raise AssertionError("Interaction response should not be deferred in these tests.")


class _ForbiddenComponent:
    """Sentinel proving a resonance command does not enter application pipelines."""

    def __getattr__(self, name: str):
        raise AssertionError(f"Unexpected non-admin component access: {name}")


class _Guild:
    def __init__(
        self,
        members: tuple[SimpleNamespace, ...] = (),
        *,
        fetch_result: SimpleNamespace | None = None,
        fetch_error: BaseException | None = None,
    ) -> None:
        self._members = {member.id: member for member in members}
        self._fetch_result = fetch_result
        self._fetch_error = fetch_error
        self.get_member_calls = 0
        self.fetch_member_calls = 0

    def get_member(self, user_id: int):
        self.get_member_calls += 1
        return self._members.get(user_id)

    async def fetch_member(self, _user_id: int):
        self.fetch_member_calls += 1
        if self._fetch_error is not None:
            raise self._fetch_error
        return self._fetch_result


class _Interaction:
    def __init__(
        self,
        *,
        user_id: int = 999,
        guild_id: int | None = 100,
        channel_id: int | None = 500,
        guild: _Guild | None = None,
    ) -> None:
        self.user = SimpleNamespace(id=user_id)
        self.guild_id = guild_id
        self.channel_id = channel_id
        self.guild = guild if guild is not None else (_Guild() if guild_id is not None else None)
        self.response = _Response()
        self.followup = _Followup()


class ResonanceAdminCommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        import main

        self.main = main
        self._temporary_directory = tempfile.TemporaryDirectory()
        database_path = Path(self._temporary_directory.name) / "persona.sqlite3"
        self.repository = SQLiteResonanceRepository(database_path)
        self.repository.initialize()
        maintenance_repository = FileMaintenanceStateRepository(
            Path(self._temporary_directory.name) / "maintenance_state.json"
        )
        self.maintenance_service = MaintenanceModeService(maintenance_repository)
        self.main.bot.maintenance_service = self.maintenance_service
        self.main.bot.maintenance_guard = MaintenanceRequestGuard(
            self.maintenance_service,
            "AMaS 正在進行系統維護，暫時無法回應。",
        )
        persona = PersonaSettings(
            enabled=True,
            prompt_path=Path("unused.md"),
            prompt_version="amas-runtime-test",
            creator_user_id=999,
            default_human_resonance=50,
            resonance_persistence=ResonancePersistenceSettings(True, database_path),
        )
        self.main.bot.admin_guard = AdminCommandGuard(
            AdminAccessControl(
                AdminSettings(owner_user_ids=frozenset({999, 998}), admin_channel_ids=frozenset({500}))
            )
        )
        self.main.bot.admin_resonance_handler = AdminResonanceHandler(
            ResonanceAdminService(persona=persona, repository=self.repository)
        )
        self.freeze_service = ResonanceFreezeService(
            FileResonanceFreezeStateRepository(
                Path(self._temporary_directory.name) / "resonance_freeze_state.json"
            )
        )
        self.repository.set_automatic_mutation_freeze_service(self.freeze_service)
        self.main.bot.resonance_freeze_service = self.freeze_service
        self.main.bot.admin_resonance_freeze_handler = AdminResonanceFreezeHandler(
            self.freeze_service,
            creator_user_id=999,
        )

    def tearDown(self) -> None:
        self.main.bot.admin_guard = None
        self.main.bot.admin_resonance_handler = None
        self.main.bot.admin_resonance_freeze_handler = None
        self.main.bot.resonance_freeze_service = None
        self.main.bot.maintenance_service = None
        self.main.bot.maintenance_guard = None
        self.main.bot.admin_maintenance_handler = None
        self.repository.close()
        self._temporary_directory.cleanup()

    @staticmethod
    def _target(*, user_id: int = 1000, bot: bool = False):
        return SimpleNamespace(
            id=user_id,
            bot=bot,
            mention=f"<@{user_id}>",
            display_name="untrusted-display-name",
        )

    async def test_commands_are_registered_under_ami_debug_not_amas_debug(self) -> None:
        names = {command.name for command in self.main.bot.tree.get_commands()}
        self.assertIn("ami-debug", names)
        self.assertNotIn("amas-debug", names)
        group = next(command for command in self.main.bot.tree.get_commands() if command.name == "ami-debug")
        children = {command.name for command in group.commands}
        self.assertTrue({"resonance-show", "resonance-set", "resonance-history"}.issubset(children))
        self.assertTrue(
            {
                "resonance-show-id",
                "resonance-set-id",
                "resonance-history-id",
            }.issubset(children)
        )
        for callback in (
            self.main.resonance_show_id.callback,
            self.main.resonance_set_id.callback,
            self.main.resonance_history_id.callback,
        ):
            self.assertIn("user_id", signature(callback).parameters)
            self.assertNotIn("target", signature(callback).parameters)
        self.assertTrue(
            {"maintenance-on", "maintenance-off", "maintenance-status"}.issubset(children)
        )
        self.assertTrue(
            {
                "resonance-freeze-on",
                "resonance-freeze-off",
                "resonance-freeze-status",
            }.issubset(children)
        )
        self.assertTrue(
            {"update-upload", "update-status", "update-discard"}.issubset(children)
        )

    async def test_show_missing_profile_is_ephemeral_and_does_not_create_state(self) -> None:
        interaction = _Interaction()
        await self.main.resonance_show.callback(interaction, self._target())

        self.assertEqual(len(interaction.response.messages), 1)
        message, ephemeral = interaction.response.messages[0]
        self.assertTrue(ephemeral)
        self.assertIn("Target: <@1000>", message)
        self.assertIn("Stored: No", message)
        self.assertIn("Expected Revision for first set: 0", message)
        self.assertIn("Relationship Evaluation: NOT_EVALUATED", message)
        self.assertIn("Latest Policy Event: NONE", message)
        self.assertIsNone(self.repository.get_profile("100", "1000"))

    async def test_resonance_freeze_commands_are_ephemeral_creator_only_and_manual_set_still_works(self) -> None:
        on = _Interaction()
        await self.main.resonance_freeze_on.callback(on)
        self.assertTrue(on.response.messages[0][1])
        self.assertIn("freeze 已啟用", on.response.messages[0][0])
        self.assertTrue(self.freeze_service.is_frozen())
        self.assertNotIn("999", on.response.messages[0][0])

        status = _Interaction()
        await self.main.resonance_freeze_status.callback(status)
        self.assertEqual(len(status.response.messages), 1)
        self.assertTrue(status.response.messages[0][1])
        self.assertIn("freeze：開啟", status.response.messages[0][0])

        manual_set = _Interaction()
        await self.main.resonance_set.callback(
            manual_set,
            self._target(),
            35,
            0,
            SimpleNamespace(value="CREATOR_REVIEW"),
        )
        self.assertTrue(manual_set.response.messages[0][1])
        self.assertEqual(self.repository.get_profile("100", "1000").resonance_value, 35)

        already_on = _Interaction()
        await self.main.resonance_freeze_on.callback(already_on)
        self.assertIn("原本已 freeze", already_on.response.messages[0][0])
        self.assertEqual(self.freeze_service.get_state().revision, 1)

        denied = _Interaction(user_id=998)
        await self.main.resonance_freeze_off.callback(denied)
        wrong_channel = _Interaction(channel_id=501)
        await self.main.resonance_freeze_off.callback(wrong_channel)
        self.assertTrue(all(item.response.messages[0][1] for item in (denied, wrong_channel)))
        self.assertTrue(self.freeze_service.is_frozen())

        off = _Interaction()
        await self.main.resonance_freeze_off.callback(off)
        self.assertTrue(off.response.messages[0][1])
        self.assertIn("freeze 已解除", off.response.messages[0][0])
        self.assertFalse(self.freeze_service.is_frozen())

    async def test_show_exposes_existing_cadence_and_policy_event_metadata(self) -> None:
        evaluated_at_utc = datetime(2026, 8, 25, 12, tzinfo=UTC)
        settings = ResonancePolicySettings(enabled=True, mode="apply")
        application = ResonancePolicyApplicationService(
            creator_user_id="999",
            default_human_resonance=50,
            settings=settings,
            policy_engine=ResonancePolicyEngine(settings),
            repository=self.repository,
        )
        application.process_signal(
            signal=ResonancePolicySignal(
                signal_id="00000000-0000-4000-8000-000000000002",
                guild_id="100",
                user_id="1000",
                signal_type=ResonancePolicySignalType.CONSTRUCTIVE_CORRECTION_ACCEPTED,
                source=ResonancePolicySignalSource.SYSTEM_DETERMINISTIC,
                occurred_at_utc=evaluated_at_utc,
            ),
            evaluated_at_utc=evaluated_at_utc,
        )
        self.assertTrue(
            self.repository.claim_relationship_evaluation(
                guild_id="100",
                user_id="1000",
                exchange_id="123456789",
                evaluated_at_utc=evaluated_at_utc,
            )
        )

        interaction = _Interaction()
        await self.main.resonance_show.callback(interaction, self._target())

        message, ephemeral = interaction.response.messages[0]
        self.assertTrue(ephemeral)
        self.assertIn("Stored: Yes", message)
        self.assertIn("Resonance: 51", message)
        self.assertIn("Revision: 1", message)
        self.assertIn("Last Relationship Evaluation UTC: 2026-08-25T12:00:00+00:00", message)
        self.assertIn("Last Relationship Exchange ID: 123456789", message)
        self.assertIn("Latest Policy Event: POLICY_ADJUSTMENT", message)

    async def test_creator_history_uses_immutable_marker_without_repository_state(self) -> None:
        interaction = _Interaction()
        await self.main.resonance_history.callback(interaction, self._target(user_id=999), 10)

        self.assertEqual(
            interaction.response.messages,
            [("Target: <@999>\nimmutable creator identity", True)],
        )
        self.assertIsNone(self.repository.get_profile("100", "999"))

    async def test_set_and_history_are_ephemeral_and_actor_is_masked(self) -> None:
        interaction = _Interaction()
        choice = SimpleNamespace(value="CREATOR_REVIEW")
        reference = datetime(2026, 1, 15, 12, 0, 0, 999_000, tzinfo=UTC)
        with patch(
            "services.persona.sqlite_resonance_repository._utc_now",
            return_value=reference,
        ):
            await self.main.resonance_set.callback(interaction, self._target(), 68, 0, choice)
        self.assertIn("Target: <@1000>", interaction.response.messages[0][0])
        self.assertIn("New: 68 / DAWN", interaction.response.messages[0][0])
        self.assertTrue(interaction.response.messages[0][1])

        history_interaction = _Interaction()
        await self.main.resonance_history.callback(history_interaction, self._target(), 10)
        history = history_interaction.response.messages[0][0]
        self.assertIn("Target: <@1000>", history)
        self.assertIn("Actor: CREATOR", history)
        self.assertIn("Created UTC: 2026-01-15T12:00:00.999000+00:00", history)
        actor_lines = [line for line in history.splitlines() if line.startswith("Actor: ")]
        self.assertTrue(actor_lines)
        self.assertTrue(all(line == "Actor: CREATOR" for line in actor_lines))
        self.assertNotIn("Actor: 999", history)
        self.assertNotIn("untrusted-display-name", history)
        self.assertTrue(history_interaction.response.messages[0][1])

    async def test_resonance_commands_do_not_enter_chat_search_or_provider_pipelines(self) -> None:
        original_handlers = (
            self.main.bot.chat_handler,
            self.main.bot.search_handler,
            self.main.bot.gpt_handler,
            self.main.bot.message_chat_handler,
        )
        sentinel = _ForbiddenComponent()
        self.main.bot.chat_handler = sentinel
        self.main.bot.search_handler = sentinel
        self.main.bot.gpt_handler = sentinel
        self.main.bot.message_chat_handler = sentinel
        try:
            interaction = _Interaction()
            await self.main.resonance_show.callback(interaction, self._target())
            self.assertIn("Target: <@1000>", interaction.response.messages[0][0])
        finally:
            (
                self.main.bot.chat_handler,
                self.main.bot.search_handler,
                self.main.bot.gpt_handler,
                self.main.bot.message_chat_handler,
            ) = original_handlers

    async def test_maintenance_commands_are_ephemeral_creator_only_and_status_is_safe(self) -> None:
        self.main.bot.admin_maintenance_handler = AdminMaintenanceHandler(
            self.maintenance_service,
            creator_user_id=999,
            update_interlock=UpdateMaintenanceInterlock(
                UpdateOperationCoordinator(),
                FileUpdateApplicationRepository(
                    Path(self._temporary_directory.name) / "application"
                ),
            ),
        )
        interaction = _Interaction()
        await self.main.maintenance_on.callback(interaction)
        self.assertIn("維護模式已啟用。", interaction.response.messages[0][0])
        self.assertTrue(interaction.response.messages[0][1])
        self.assertNotIn("999", interaction.response.messages[0][0])
        self.assertNotIn("maintenance_state.json", interaction.response.messages[0][0])
        self.assertNotIn("NONE", interaction.response.messages[0][0])
        self.assertNotIn("ON", interaction.response.messages[0][0])

        status_interaction = _Interaction()
        await self.main.maintenance_status.callback(status_interaction)
        self.assertIn("維護模式：開啟", status_interaction.response.messages[0][0])

        denied = _Interaction(user_id=998)
        await self.main.maintenance_off.callback(denied)
        self.assertEqual(len(denied.response.messages), 1)
        self.assertEqual(self.maintenance_service.get_state().revision, 1)

        dm = _Interaction(guild_id=None, channel_id=None)
        await self.main.maintenance_off.callback(dm)
        self.assertEqual(self.maintenance_service.get_state().active, True)

        await self.main.maintenance_off.callback(_Interaction())
        self.assertFalse(self.maintenance_service.get_state().active)

    async def test_non_creator_owner_is_rejected_before_service_or_repository(self) -> None:
        interaction = _Interaction(user_id=998)
        await self.main.resonance_show.callback(interaction, self._target())

        self.assertEqual(len(interaction.response.messages), 1)
        self.assertIsNone(self.repository.get_profile("100", "1000"))

    async def test_wrong_channel_and_dm_are_rejected_without_repository_access(self) -> None:
        wrong_channel = _Interaction(channel_id=501)
        await self.main.resonance_show.callback(wrong_channel, self._target())
        dm = _Interaction(guild_id=None, channel_id=None)
        await self.main.resonance_show.callback(dm, self._target())

        self.assertEqual(len(wrong_channel.response.messages), 1)
        self.assertEqual(len(dm.response.messages), 1)
        self.assertIsNone(self.repository.get_profile("100", "1000"))

    async def test_conflict_no_change_and_bot_target_have_safe_responses(self) -> None:
        choice = SimpleNamespace(value="CREATOR_REVIEW")
        await self.main.resonance_set.callback(_Interaction(), self._target(), 68, 0, choice)

        stale = _Interaction()
        await self.main.resonance_set.callback(stale, self._target(), 80, 0, choice)
        self.assertIn("Expected revision: 0", stale.response.messages[0][0])
        self.assertNotIn("sqlite", stale.response.messages[0][0].lower())

        no_change = _Interaction()
        await self.main.resonance_set.callback(no_change, self._target(), 68, 1, choice)
        self.assertNotIn("event-", no_change.response.messages[0][0].lower())

        bot_target = _Interaction()
        await self.main.resonance_show.callback(bot_target, self._target(bot=True))
        self.assertNotIn("sql", bot_target.response.messages[0][0].lower())

    async def test_resonance_id_fallback_validates_before_repository_or_member_lookup(self) -> None:
        guild = _Guild()
        for invalid_id in ("", "abc", "0", "-1", "001000"):
            with self.subTest(user_id=invalid_id):
                interaction = _Interaction(guild=guild)
                await self.main.resonance_show_id.callback(interaction, invalid_id)
                self.assertEqual(len(interaction.response.messages), 1)
                self.assertTrue(interaction.response.messages[0][1])
        self.assertEqual(guild.get_member_calls, 0)
        self.assertEqual(guild.fetch_member_calls, 0)
        self.assertIsNone(self.repository.get_profile("100", "1000"))

    async def test_resonance_id_fallback_cache_hit_matches_picker_show_without_mutation(self) -> None:
        target = self._target()
        picker_interaction = _Interaction()
        await self.main.resonance_show.callback(picker_interaction, target)

        guild = _Guild((target,))
        id_interaction = _Interaction(guild=guild)
        await self.main.resonance_show_id.callback(id_interaction, "1000")

        self.assertEqual(id_interaction.response.messages, picker_interaction.response.messages)
        self.assertEqual(guild.get_member_calls, 1)
        self.assertEqual(guild.fetch_member_calls, 0)
        self.assertIsNone(self.repository.get_profile("100", "1000"))

    async def test_resonance_id_fallback_fetches_human_for_history_and_set(self) -> None:
        target = self._target()
        guild = _Guild(fetch_result=target)
        history_interaction = _Interaction(guild=guild)
        await self.main.resonance_history_id.callback(history_interaction, "1000", 10)
        self.assertIn("Target: <@1000>", history_interaction.response.messages[0][0])
        self.assertTrue(history_interaction.response.messages[0][1])
        self.assertEqual(guild.fetch_member_calls, 1)
        self.assertIsNone(self.repository.get_profile("100", "1000"))

        set_interaction = _Interaction(guild=_Guild(fetch_result=target))
        choice = SimpleNamespace(value="CREATOR_REVIEW")
        await self.main.resonance_set_id.callback(set_interaction, "1000", 68, 0, choice)
        self.assertIn("New: 68 / DAWN", set_interaction.response.messages[0][0])
        self.assertTrue(set_interaction.response.messages[0][1])
        profile = self.repository.get_profile("100", "1000")
        assert profile is not None
        self.assertEqual(profile.revision, 1)

    async def test_resonance_id_fallback_member_lookup_failures_are_ephemeral_and_fail_closed(self) -> None:
        not_found = self.main.discord.NotFound(
            SimpleNamespace(status=404, reason="missing", headers={}),
            {"message": "missing", "code": 0},
        )
        missing = _Interaction(guild=_Guild(fetch_error=not_found))
        await self.main.resonance_show_id.callback(missing, "1000")
        self.assertEqual(missing.response.messages, [("找不到此伺服器成員。", True)])

        api_error = self.main.discord.HTTPException(
            SimpleNamespace(status=500, reason="unavailable", headers={}),
            {"message": "unavailable", "code": 0},
        )
        unavailable = _Interaction(guild=_Guild(fetch_error=api_error))
        await self.main.resonance_show_id.callback(unavailable, "1000")
        self.assertTrue(unavailable.response.messages[0][1])
        self.assertNotIn("unavailable", unavailable.response.messages[0][0].lower())
        self.assertIsNone(self.repository.get_profile("100", "1000"))

    async def test_resonance_id_fallback_preserves_guards_bot_and_creator_semantics(self) -> None:
        target = self._target()
        guild = _Guild((target,))
        non_creator = _Interaction(user_id=998, guild=guild)
        await self.main.resonance_show_id.callback(non_creator, "1000")
        wrong_channel = _Interaction(channel_id=501, guild=guild)
        await self.main.resonance_show_id.callback(wrong_channel, "1000")
        dm = _Interaction(guild_id=None, channel_id=None)
        await self.main.resonance_show_id.callback(dm, "1000")
        self.assertEqual(guild.get_member_calls, 0)
        self.assertTrue(all(item.response.messages[0][1] for item in (non_creator, wrong_channel, dm)))

        bot = self._target(user_id=1001, bot=True)
        bot_interaction = _Interaction(guild=_Guild((bot,)))
        await self.main.resonance_show_id.callback(bot_interaction, "1001")
        self.assertTrue(bot_interaction.response.messages[0][1])
        self.assertIsNone(self.repository.get_profile("100", "1001"))

        creator = self._target(user_id=999)
        creator_show = _Interaction(guild=_Guild((creator,)))
        await self.main.resonance_show_id.callback(creator_show, "999")
        self.assertIn("Resonance: 100", creator_show.response.messages[0][0])
        self.assertIn("Tier: ORIGIN", creator_show.response.messages[0][0])
        self.assertTrue(creator_show.response.messages[0][1])
        creator_history = _Interaction(guild=_Guild((creator,)))
        await self.main.resonance_history_id.callback(creator_history, "999", 10)
        self.assertEqual(
            creator_history.response.messages,
            [("Target: <@999>\nimmutable creator identity", True)],
        )
        creator_set = _Interaction(guild=_Guild((creator,)))
        await self.main.resonance_set_id.callback(
            creator_set,
            "999",
            68,
            0,
            SimpleNamespace(value="CREATOR_REVIEW"),
        )
        self.assertTrue(creator_set.response.messages[0][1])
        self.assertIsNone(self.repository.get_profile("100", "999"))

    async def test_resonance_set_id_preserves_expected_revision_conflict(self) -> None:
        target = self._target()
        choice = SimpleNamespace(value="CREATOR_REVIEW")
        await self.main.resonance_set_id.callback(
            _Interaction(guild=_Guild((target,))), "1000", 68, 0, choice
        )
        stale = _Interaction(guild=_Guild((target,)))
        await self.main.resonance_set_id.callback(stale, "1000", 80, 0, choice)
        self.assertIn("Expected revision: 0", stale.response.messages[0][0])
        self.assertTrue(stale.response.messages[0][1])


if __name__ == "__main__":
    unittest.main()
