"""Authorization, privacy, and response-boundary tests for /context_preview."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import main
from handlers.admin_context import AdminContextHandler, InvalidTargetChannelError
from handlers.admin_guard import ACCESS_DENIED_MESSAGE, AdminCommandGuard
from services.admin_access import AdminAccessControl
from services.config_loader import AdminSettings
from services.context_inspection import (
    ContextMessagePreview,
    ContextPreview,
    InvalidContextPreviewLimit,
)
from services.context_key_factory import ContextKeyFactory
from services.context_manager import ContextManager
from services.context_scope import ContextScope
from services.token_estimator import ConservativeTokenEstimator


SECRET = "SECRET_CONTEXT_PREVIEW_DO_NOT_LOG"


class FakeResponse:
    def __init__(self) -> None:
        self.done = False
        self.deferred: list[bool] = []
        self.messages: list[tuple[str, bool]] = []
        self.allowed_mentions: list[object | None] = []

    def is_done(self) -> bool:
        return self.done

    async def defer(self, *, ephemeral: bool) -> None:
        self.done = True
        self.deferred.append(ephemeral)

    async def send_message(
        self,
        content: str,
        *,
        ephemeral: bool = False,
        allowed_mentions: object | None = None,
    ) -> None:
        self.done = True
        self.messages.append((content, ephemeral))
        self.allowed_mentions.append(allowed_mentions)


class FakeFollowup:
    def __init__(self) -> None:
        self.messages: list[tuple[str, bool]] = []
        self.allowed_mentions: list[object | None] = []

    async def send(
        self,
        content: str,
        *,
        ephemeral: bool = False,
        allowed_mentions: object | None = None,
    ) -> None:
        self.messages.append((content, ephemeral))
        self.allowed_mentions.append(allowed_mentions)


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

    async def preview(self, interaction: object, channel: object, *, limit: int) -> ContextPreview:
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        assert isinstance(self.outcome, ContextPreview)
        return self.outcome


def _access_guard() -> AdminCommandGuard:
    return AdminCommandGuard(
        AdminAccessControl(
            AdminSettings(owner_user_ids=frozenset({100}), admin_channel_ids=frozenset({999}))
        )
    )


def _preview() -> ContextPreview:
    content = f"@everyone {SECRET}"
    return ContextPreview(
        scope=ContextScope.CHANNEL,
        guild_id=1,
        channel_id=10,
        ram_loaded=True,
        persistence_enabled=False,
        persistent_record_exists=None,
        active_request_lock=False,
        selected_source="ram",
        summary_exists=False,
        summary_revision=None,
        messages=(
            ContextMessagePreview(
                ordinal=1,
                role="user",
                author_id=100,
                source_message_id=123,
                original_character_count=len(content),
                preview_character_count=len(content),
                truncated=False,
                preview_text=content,
            ),
        ),
    )


class ContextPreviewCommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._original_guard = main.bot.admin_guard
        self._original_handler = main.bot.admin_context_handler

    def tearDown(self) -> None:
        main.bot.admin_guard = self._original_guard
        main.bot.admin_context_handler = self._original_handler

    async def test_command_is_registered_and_authorization_precedes_preview_read(self) -> None:
        self.assertIn("context_preview", {command.name for command in main.bot.tree.get_commands()})
        guard = DenyingGuard()
        handler = RecordingHandler(_preview())
        main.bot.admin_guard = guard  # type: ignore[assignment]
        main.bot.admin_context_handler = handler  # type: ignore[assignment]

        await main.context_preview.callback(FakeInteraction(), FakeTextChannel(), 3)

        self.assertEqual(guard.calls, ["context_preview"])
        self.assertEqual(handler.calls, 0)

    async def test_allowed_preview_is_ephemeral_and_content_is_absent_from_logs(self) -> None:
        handler = RecordingHandler(_preview())
        main.bot.admin_guard = _access_guard()
        main.bot.admin_context_handler = handler  # type: ignore[assignment]
        interaction = FakeInteraction()

        with self.assertLogs("main", level="INFO") as logs:
            await main.context_preview.callback(interaction, FakeTextChannel(), 3)

        self.assertEqual(handler.calls, 1)
        self.assertEqual(interaction.response.deferred, [True])
        self.assertEqual(len(interaction.all_messages), 1)
        response, ephemeral = interaction.all_messages[0]
        self.assertTrue(ephemeral)
        self.assertIn("SECRET\\_CONTEXT\\_PREVIEW\\_DO\\_NOT\\_LOG", response)
        self.assertNotIn("@everyone", response)
        self.assertNotIn(SECRET, "\n".join(logs.output))
        self.assertIsNotNone(interaction.followup.allowed_mentions[0])

    async def test_non_creator_and_wrong_admin_channel_are_denied_ephemerally(self) -> None:
        for interaction in (
            FakeInteraction(user_id=200),
            FakeInteraction(user_id=100, channel_id=888),
        ):
            with self.subTest(user_id=interaction.user.id, channel_id=interaction.channel_id):
                handler = RecordingHandler(_preview())
                main.bot.admin_guard = _access_guard()
                main.bot.admin_context_handler = handler  # type: ignore[assignment]

                await main.context_preview.callback(interaction, FakeTextChannel(), 3)

                self.assertEqual(handler.calls, 0)
                self.assertEqual(interaction.all_messages, [(ACCESS_DENIED_MESSAGE, True)])

    async def test_dm_is_denied_before_preview_and_stays_ephemeral(self) -> None:
        handler = RecordingHandler(_preview())
        main.bot.admin_guard = _access_guard()
        main.bot.admin_context_handler = handler  # type: ignore[assignment]
        interaction = FakeInteraction(guild_id=None)

        await main.context_preview.callback(interaction, FakeTextChannel(), 3)

        self.assertEqual(handler.calls, 0)
        self.assertEqual(interaction.response.deferred, [])
        self.assertEqual(len(interaction.all_messages), 1)
        self.assertTrue(interaction.all_messages[0][1])

    async def test_invalid_limit_is_generic_and_ephemeral(self) -> None:
        handler = RecordingHandler(InvalidContextPreviewLimit("invalid"))
        main.bot.admin_guard = _access_guard()
        main.bot.admin_context_handler = handler  # type: ignore[assignment]
        interaction = FakeInteraction()

        await main.context_preview.callback(interaction, FakeTextChannel(), 3)

        self.assertEqual(handler.calls, 1)
        self.assertEqual(interaction.response.deferred, [True])
        self.assertEqual(len(interaction.all_messages), 1)
        self.assertTrue(interaction.all_messages[0][1])
        self.assertNotIn(SECRET, interaction.all_messages[0][0])

    async def test_failure_log_and_response_do_not_expose_content(self) -> None:
        handler = RecordingHandler(RuntimeError(SECRET))
        main.bot.admin_guard = _access_guard()
        main.bot.admin_context_handler = handler  # type: ignore[assignment]
        interaction = FakeInteraction()

        with self.assertLogs("main", level="ERROR") as logs:
            await main.context_preview.callback(interaction, FakeTextChannel(), 3)

        self.assertEqual(handler.calls, 1)
        self.assertEqual(len(interaction.all_messages), 1)
        self.assertNotIn(SECRET, interaction.all_messages[0][0])
        self.assertNotIn(SECRET, "\n".join(logs.output))

    async def test_formatter_failure_is_generic_and_does_not_log_preview_text(self) -> None:
        handler = RecordingHandler(_preview())
        main.bot.admin_guard = _access_guard()
        main.bot.admin_context_handler = handler  # type: ignore[assignment]
        interaction = FakeInteraction()

        with patch("main.format_context_preview", side_effect=RuntimeError(SECRET)):
            with self.assertLogs("main", level="ERROR") as logs:
                await main.context_preview.callback(interaction, FakeTextChannel(), 3)

        self.assertEqual(handler.calls, 1)
        self.assertEqual(len(interaction.all_messages), 1)
        self.assertNotIn(SECRET, interaction.all_messages[0][0])
        self.assertNotIn(SECRET, "\n".join(logs.output))

    async def test_cross_guild_target_is_rejected_without_context_read(self) -> None:
        manager = ContextManager(max_messages=20)
        factory = ContextKeyFactory(ContextScope.CHANNEL)
        main.bot.admin_guard = _access_guard()
        main.bot.admin_context_handler = AdminContextHandler(
            manager, factory, ConservativeTokenEstimator()
        )
        interaction = FakeInteraction(guild_id=1)

        await main.context_preview.callback(
            interaction, FakeTextChannel(channel_id=10, guild_id=2), 3
        )

        key = factory.create(
            guild_id=1, channel_id=10, identity=SimpleNamespace(user_id=100)
        )
        self.assertEqual(await manager.get_messages(key), ())
        self.assertEqual(len(interaction.all_messages), 1)
        self.assertTrue(interaction.all_messages[0][1])


if __name__ == "__main__":
    unittest.main()
