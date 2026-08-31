"""Discord boundary tests for the public, self-scoped resonance command."""

from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from handlers.resonance import PublicResonanceHandler
from services.config_loader import PersonaSettings, ResonancePersistenceSettings
from services.persona.resonance_public_service import ResonancePublicService
from services.persona.sqlite_resonance_repository import SQLiteResonanceRepository


class _Response:
    def __init__(self) -> None:
        self.messages: list[tuple[str, bool]] = []

    def is_done(self) -> bool:
        return False

    async def send_message(self, content: str, *, ephemeral: bool = False) -> None:
        self.messages.append((content, ephemeral))


class _Followup:
    async def send(self, content: str, *, ephemeral: bool = False) -> None:
        raise AssertionError("Public resonance responses must not be deferred.")


class _Interaction:
    def __init__(
        self,
        *,
        user_id: int = 1000,
        user_is_bot: bool = False,
        guild_id: int | None = 100,
    ) -> None:
        self.user = SimpleNamespace(id=user_id, bot=user_is_bot)
        self.guild_id = guild_id
        self.response = _Response()
        self.followup = _Followup()


class _ForbiddenComponent:
    def __getattr__(self, name: str):
        raise AssertionError(f"Unexpected chat/provider pipeline access: {name}")


class _FailingRepository:
    def get_profile(self, guild_id: str, user_id: str):
        raise RuntimeError("simulated repository failure")


class ResonancePublicCommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        import main

        self.main = main
        self._temporary_directory = tempfile.TemporaryDirectory()
        database_path = Path(self._temporary_directory.name) / "persona.sqlite3"
        self.repository = SQLiteResonanceRepository(database_path)
        self.repository.initialize()
        self.persona = PersonaSettings(
            enabled=True,
            prompt_path=Path("unused.md"),
            prompt_version="amas-runtime-test",
            creator_user_id=999,
            default_human_resonance=50,
            resonance_persistence=ResonancePersistenceSettings(True, database_path),
        )
        self.main.bot.public_resonance_handler = PublicResonanceHandler(
            ResonancePublicService(persona=self.persona, repository=self.repository)
        )

    def tearDown(self) -> None:
        self.main.bot.public_resonance_handler = None
        self.repository.close()
        self._temporary_directory.cleanup()

    async def test_public_resonance_is_a_parameterless_top_level_command(self) -> None:
        command = next(
            item for item in self.main.bot.tree.get_commands() if item.name == "resonance"
        )
        self.assertEqual(len(command.parameters), 0)
        self.assertNotIn(
            "resonance",
            {
                command.name
                for group in self.main.bot.tree.get_commands()
                if group.name == "ami-debug"
                for command in group.commands
            },
        )
        group = next(command for command in self.main.bot.tree.get_commands() if command.name == "ami-debug")
        self.assertTrue(
            {"resonance-show", "resonance-set", "resonance-history"}
            .issubset({command.name for command in group.commands})
        )

    async def test_missing_human_profile_returns_default_without_creating_state(self) -> None:
        interaction = _Interaction()

        await self.main.resonance.callback(interaction)

        self.assertEqual(len(interaction.response.messages), 1)
        message, ephemeral = interaction.response.messages[0]
        self.assertFalse(ephemeral)
        self.assertIn("心智諧振值：50 / 80", message)
        self.assertIn("階級：OBSERVATION", message)
        self.assertIsNone(self.repository.get_profile("100", "1000"))
        self.assertEqual(self.repository.list_events(guild_id="100", user_id="1000", limit=20), ())

    async def test_existing_human_profile_uses_stored_value_and_runtime_tier(self) -> None:
        self.repository.get_or_create_human_profile("100", "1000", 63)
        interaction = _Interaction()

        await self.main.resonance.callback(interaction)

        message, ephemeral = interaction.response.messages[0]
        self.assertFalse(ephemeral)
        self.assertIn("心智諧振值：63 / 80", message)
        self.assertIn("階級：EMBER", message)
        self.assertIn("可以被保存的穩定火光", message)

    async def test_creator_is_origin_without_a_persisted_profile(self) -> None:
        interaction = _Interaction(user_id=999)

        await self.main.resonance.callback(interaction)

        self.assertEqual(
            interaction.response.messages,
            [("心智諧振值：100\n階級：ORIGIN\n狀態：起源諧振保持不變。", False)],
        )
        self.assertIsNone(self.repository.get_profile("100", "999"))

    async def test_dm_fails_closed_without_repository_access(self) -> None:
        self.main.bot.public_resonance_handler = _ForbiddenComponent()
        interaction = _Interaction(guild_id=None)

        await self.main.resonance.callback(interaction)

        self.assertEqual(
            interaction.response.messages,
            [("心智諧振目前只在伺服器中的互動關係內建立。", True)],
        )
        self.assertIsNone(self.repository.get_profile("100", "1000"))

    async def test_bot_actor_fails_closed_without_human_profile_creation(self) -> None:
        interaction = _Interaction(user_is_bot=True)

        await self.main.resonance.callback(interaction)

        self.assertEqual(
            interaction.response.messages,
            [("此帳號目前無法使用心智諧振查詢。", True)],
        )
        self.assertIsNone(self.repository.get_profile("100", "1000"))

    async def test_response_exposes_no_audit_or_internal_fields_and_never_calls_chat_pipelines(self) -> None:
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
            await self.main.resonance.callback(interaction)
        finally:
            (
                self.main.bot.chat_handler,
                self.main.bot.search_handler,
                self.main.bot.gpt_handler,
                self.main.bot.message_chat_handler,
            ) = original_handlers
        message, ephemeral = interaction.response.messages[0]
        self.assertFalse(ephemeral)
        for forbidden in (
            "revision",
            "event",
            "reason",
            "warning",
            "safety",
            "policy",
            "confidence",
            "database",
            "1000",
        ):
            self.assertNotIn(forbidden, message.casefold())

    async def test_repository_failure_fails_closed_without_internal_error_detail(self) -> None:
        self.main.bot.public_resonance_handler = PublicResonanceHandler(
            ResonancePublicService(persona=self.persona, repository=_FailingRepository())
        )
        interaction = _Interaction()

        await self.main.resonance.callback(interaction)

        self.assertEqual(interaction.response.messages, [("心智諧振目前無法查詢。", True)])

    def test_all_public_human_and_creator_tiers_have_deterministic_descriptions(self) -> None:
        self.assertEqual(
            set(self.main._PUBLIC_RESONANCE_TIER_DESCRIPTIONS),
            {
                "COLLAPSE",
                "IRON_GRAY",
                "OBSERVATION",
                "EMBER",
                "DAWN",
                "FULL_RESONANCE",
                "ORIGIN",
            },
        )
        self.assertTrue(
            all(self.main._PUBLIC_RESONANCE_TIER_DESCRIPTIONS.values())
        )


if __name__ == "__main__":
    unittest.main()
