"""Command-boundary tests for the guarded, ephemeral context-inspection route."""

import unittest
from types import SimpleNamespace

import main
from handlers.admin_context import (
    AdminContextHandler,
    InvalidTargetChannelError,
    UnsupportedAdminContextScopeError,
)
from services.admin_access import AdminAccessControl
from services.config_loader import AdminSettings
from services.context_inspection import ContextInspection, InvalidContextInspectionLimit
from services.context_key_factory import ContextKeyFactory
from services.context_manager import ContextManager
from services.context_scope import ContextScope
from services.token_estimator import ConservativeTokenEstimator


class FakeResponse:
    def __init__(self) -> None:
        self.done = False
        self.deferred: list[bool] = []
        self.messages: list[tuple[str, bool]] = []

    def is_done(self) -> bool:
        return self.done

    async def defer(self, *, ephemeral: bool) -> None:
        self.done = True
        self.deferred.append(ephemeral)

    async def send_message(self, content: str, *, ephemeral: bool = False) -> None:
        self.done = True
        self.messages.append((content, ephemeral))


class FakeFollowup:
    def __init__(self) -> None:
        self.messages: list[tuple[str, bool]] = []

    async def send(self, content: str, *, ephemeral: bool = False) -> None:
        self.messages.append((content, ephemeral))


class FakeInteraction:
    def __init__(
        self, *, user_id: int = 100, channel_id: int | None = 999, guild_id: int | None = 1
    ) -> None:
        self.user = SimpleNamespace(id=user_id, display_name="Creator")
        self.channel_id = channel_id
        self.guild_id = guild_id
        self.response = FakeResponse()
        self.followup = FakeFollowup()

    @property
    def all_messages(self) -> list[tuple[str, bool]]:
        return self.response.messages + self.followup.messages


class FakeTextChannel:
    def __init__(self, *, channel_id: int = 10, guild_id: int = 1) -> None:
        self.id = channel_id
        self.guild = SimpleNamespace(id=guild_id)


class DenyingGuard:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def authorize(self, interaction: object, command_name: str) -> bool:
        self.calls.append(command_name)
        return False


class RecordingHandler:
    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.calls = 0

    async def inspect(self, interaction: object, channel: object, *, limit: int) -> ContextInspection:
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        assert isinstance(self.outcome, ContextInspection)
        return self.outcome


def _inspection() -> ContextInspection:
    return ContextInspection(
        scope=ContextScope.CHANNEL,
        guild_id=1,
        channel_id=10,
        ram_loaded=False,
        ram_recent_message_count=0,
        persistence_enabled=False,
        persistent_record_exists=None,
        persistent_state_revision=None,
        persistent_message_count=None,
        summary_exists=False,
        summary_revision=None,
        estimated_summary_tokens=None,
        active_request_lock=False,
        selected_source="none",
        messages=(),
    )


class ContextInspectionCommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._original_guard = main.bot.admin_guard
        self._original_handler = main.bot.admin_context_handler

    def tearDown(self) -> None:
        main.bot.admin_guard = self._original_guard
        main.bot.admin_context_handler = self._original_handler

    async def test_command_is_registered_and_authorization_precedes_inspection(self) -> None:
        self.assertIn("context_inspect", {command.name for command in main.bot.tree.get_commands()})
        guard = DenyingGuard()
        handler = RecordingHandler(_inspection())
        main.bot.admin_guard = guard  # type: ignore[assignment]
        main.bot.admin_context_handler = handler  # type: ignore[assignment]
        interaction = FakeInteraction()

        await main.context_inspect.callback(interaction, FakeTextChannel(), 10)

        self.assertEqual(guard.calls, ["context_inspect"])
        self.assertEqual(handler.calls, 0)
        self.assertEqual(interaction.response.deferred, [])

    async def test_guild_only_check_precedes_handler_and_stays_ephemeral(self) -> None:
        guard = AdminAccessControl(
            AdminSettings(owner_user_ids=frozenset({100}), admin_channel_ids=frozenset({999}))
        )
        from handlers.admin_guard import AdminCommandGuard

        handler = RecordingHandler(_inspection())
        main.bot.admin_guard = AdminCommandGuard(guard)
        main.bot.admin_context_handler = handler  # type: ignore[assignment]
        interaction = FakeInteraction(guild_id=None)

        await main.context_inspect.callback(interaction, FakeTextChannel(), 10)

        self.assertEqual(handler.calls, 0)
        self.assertEqual(interaction.response.deferred, [])
        self.assertEqual(len(interaction.all_messages), 1)
        self.assertTrue(interaction.all_messages[0][1])

    async def test_known_validation_failures_are_ephemeral(self) -> None:
        access = AdminAccessControl(
            AdminSettings(owner_user_ids=frozenset({100}), admin_channel_ids=frozenset({999}))
        )
        from handlers.admin_guard import AdminCommandGuard

        for error in (
            InvalidContextInspectionLimit("invalid"),
            InvalidTargetChannelError("invalid"),
            UnsupportedAdminContextScopeError("invalid"),
        ):
            with self.subTest(error=type(error).__name__):
                handler = RecordingHandler(error)
                main.bot.admin_guard = AdminCommandGuard(access)
                main.bot.admin_context_handler = handler  # type: ignore[assignment]
                interaction = FakeInteraction()

                await main.context_inspect.callback(interaction, FakeTextChannel(), 10)

                self.assertEqual(handler.calls, 1)
                self.assertEqual(interaction.response.deferred, [True])
                self.assertEqual(len(interaction.all_messages), 1)
                self.assertTrue(interaction.all_messages[0][1])

    async def test_actual_handler_rejects_other_guild_target_without_context_read(self) -> None:
        access = AdminAccessControl(
            AdminSettings(owner_user_ids=frozenset({100}), admin_channel_ids=frozenset({999}))
        )
        from handlers.admin_guard import AdminCommandGuard

        manager = ContextManager(max_messages=20)
        factory = ContextKeyFactory(ContextScope.CHANNEL)
        main.bot.admin_guard = AdminCommandGuard(access)
        main.bot.admin_context_handler = AdminContextHandler(
            manager, factory, ConservativeTokenEstimator()
        )
        interaction = FakeInteraction(guild_id=1)

        await main.context_inspect.callback(
            interaction, FakeTextChannel(channel_id=10, guild_id=2), 10
        )

        key = factory.create(
            guild_id=1, channel_id=10, identity=SimpleNamespace(user_id=100)
        )
        self.assertEqual(await manager.get_messages(key), ())
        self.assertEqual(len(interaction.all_messages), 1)
        self.assertTrue(interaction.all_messages[0][1])


if __name__ == "__main__":
    unittest.main()
