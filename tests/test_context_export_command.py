"""Authorization and privacy boundary tests for /context_export."""

import unittest
from datetime import UTC, datetime
from types import SimpleNamespace

import main
from handlers.admin_context import AdminContextHandler
from handlers.admin_context_export import AdminContextExportHandler, ContextExportResult
from handlers.admin_guard import ACCESS_DENIED_MESSAGE, AdminCommandGuard
from services.admin_access import AdminAccessControl
from services.config_loader import AdminSettings
from services.context_export import ContextExportService, ContextExportSnapshot
from services.context_inspection import AdminContextInspectionService
from services.context_key_factory import ContextKeyFactory
from services.context_manager import ContextManager
from services.context_scope import ContextScope
from services.conversation_summary import ConversationSummary
from services.llm.base import ConversationMessage
from services.token_estimator import ConservativeTokenEstimator


SECRET = "SECRET_FULL_CONTEXT_EXPORT_DO_NOT_LOG"


class FakeResponse:
    def __init__(self) -> None:
        self.done = False
        self.deferred: list[bool] = []
        self.messages: list[tuple[str, bool, object | None]] = []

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
        self.messages.append((content, ephemeral, allowed_mentions))


class FakeFollowup:
    def __init__(self) -> None:
        self.messages: list[tuple[str, bool, object | None]] = []
        self.files: list[object | None] = []

    async def send(
        self,
        content: str,
        *,
        ephemeral: bool = False,
        allowed_mentions: object | None = None,
        file: object | None = None,
    ) -> None:
        self.messages.append((content, ephemeral, allowed_mentions))
        self.files.append(file)


class FakeInteraction:
    def __init__(
        self, *, user_id: int = 100, channel_id: int | None = 999, guild_id: int | None = 1
    ) -> None:
        self.user = SimpleNamespace(id=user_id, display_name=SECRET)
        self.channel_id = channel_id
        self.guild_id = guild_id
        self.response = FakeResponse()
        self.followup = FakeFollowup()

    @property
    def all_messages(self) -> list[tuple[str, bool, object | None]]:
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

    async def export(self, interaction: object, channel: object) -> ContextExportResult:
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        assert isinstance(self.outcome, ContextExportResult)
        return self.outcome


class FailingExportService:
    async def snapshot(self, key: object, *, guild_id: int, channel_id: int) -> object:
        raise RuntimeError(SECRET)


def _guard() -> AdminCommandGuard:
    return AdminCommandGuard(
        AdminAccessControl(
            AdminSettings(owner_user_ids=frozenset({100}), admin_channel_ids=frozenset({999}))
        )
    )


def _message() -> ConversationMessage:
    return ConversationMessage(
        role="user",
        content=f"完整內容 {SECRET} @everyone\r\n```block```\n" + "x" * 280,
        author_id=100,
        author_display_name=SECRET,
        source_message_id=123,
        created_at_utc=datetime(2026, 8, 8, 12, 0, tzinfo=UTC),
    )


def _snapshot() -> ContextExportSnapshot:
    return ContextExportSnapshot(
        scope=ContextScope.CHANNEL,
        guild_id=1,
        channel_id=10,
        selected_source="ram",
        ram_was_loaded=True,
        persistence_enabled=False,
        persistent_record_exists=None,
        persistent_revision=None,
        active_request=False,
        summarized_through_sequence=None,
        summary=ConversationSummary(f"summary {SECRET}", 1, 2),
        messages=(_message(),),
    )


class ContextExportCommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._original_guard = main.bot.admin_guard
        self._original_handler = main.bot.admin_context_export_handler
        self.manager = ContextManager(max_messages=20)
        self.factory = ContextKeyFactory(ContextScope.CHANNEL)
        self.admin_context = AdminContextHandler(
            self.manager, self.factory, ConservativeTokenEstimator()
        )
        self.handler = AdminContextExportHandler(
            self.admin_context,
            ContextExportService(
                AdminContextInspectionService(
                    self.manager, ConservativeTokenEstimator()
                )
            ),
            utc_now=lambda: datetime(2026, 8, 8, 12, 0, tzinfo=UTC),
        )
        main.bot.admin_guard = _guard()
        main.bot.admin_context_export_handler = self.handler

    def tearDown(self) -> None:
        main.bot.admin_guard = self._original_guard
        main.bot.admin_context_export_handler = self._original_handler

    def _key(self):
        return self.factory.create(
            guild_id=1, channel_id=10, identity=SimpleNamespace(user_id=100)
        )

    async def test_command_is_registered_and_authorization_precedes_export(self) -> None:
        self.assertIn("context_export", {command.name for command in main.bot.tree.get_commands()})
        guard = DenyingGuard()
        main.bot.admin_guard = guard  # type: ignore[assignment]

        await main.context_export.callback(FakeInteraction(), FakeTextChannel())

        self.assertEqual(guard.calls, ["context_export"])

    async def test_full_attachment_is_ephemeral_and_content_is_absent_from_response_and_logs(
        self,
    ) -> None:
        message = _message()
        await self.manager.append_message(self._key(), message)
        interaction = FakeInteraction()

        with self.assertLogs("main", level="INFO") as logs:
            await main.context_export.callback(interaction, FakeTextChannel())

        self.assertEqual(interaction.response.deferred, [True])
        self.assertEqual(len(interaction.all_messages), 1)
        response, ephemeral, allowed_mentions = interaction.all_messages[0]
        self.assertTrue(ephemeral)
        self.assertIsNotNone(allowed_mentions)
        self.assertNotIn(SECRET, response)
        self.assertEqual(len(interaction.followup.files), 1)
        attachment = interaction.followup.files[0]
        assert attachment is not None
        attachment.fp.seek(0)  # type: ignore[attr-defined]
        exported = attachment.fp.read().decode("utf-8")  # type: ignore[attr-defined]
        self.assertIn(message.content, exported)
        self.assertNotIn(SECRET, "\n".join(logs.output))
        self.assertIn("amas_context_1_10_20260808T120000Z.txt", attachment.filename)  # type: ignore[attr-defined]

    async def test_no_context_is_ephemeral_and_does_not_create_ram_state(self) -> None:
        interaction = FakeInteraction()

        await main.context_export.callback(interaction, FakeTextChannel())

        self.assertEqual(interaction.response.deferred, [True])
        self.assertEqual(interaction.all_messages[0][0], "There is no retained context to export.")
        self.assertEqual((await self.manager.get_state(self._key())).messages, ())

    async def test_non_creator_wrong_channel_and_dm_are_denied_before_export(self) -> None:
        for interaction in (
            FakeInteraction(user_id=200),
            FakeInteraction(channel_id=888),
            FakeInteraction(guild_id=None),
        ):
            with self.subTest(interaction=interaction):
                await main.context_export.callback(interaction, FakeTextChannel())
                self.assertEqual(len(interaction.all_messages), 1)
                self.assertTrue(interaction.all_messages[0][1])
                if interaction.guild_id is not None:
                    self.assertEqual(interaction.all_messages[0][0], ACCESS_DENIED_MESSAGE)

    async def test_failure_and_oversize_logs_are_content_free(self) -> None:
        main.bot.admin_context_export_handler = RecordingHandler(RuntimeError(SECRET))  # type: ignore[assignment]
        interaction = FakeInteraction()
        with self.assertLogs("main", level="ERROR") as logs:
            await main.context_export.callback(interaction, FakeTextChannel())
        self.assertNotIn(SECRET, interaction.all_messages[0][0])
        self.assertNotIn(SECRET, "\n".join(logs.output))

        snapshot = _snapshot()
        main.bot.admin_context_export_handler = RecordingHandler(
            ContextExportResult(
                key=self._key(),
                guild_id=1,
                channel_id=10,
                snapshot=snapshot,
                export_bytes=None,
                export_byte_count=2 * 1024 * 1024 + 1,
                filename=None,
            )
        )  # type: ignore[assignment]
        interaction = FakeInteraction()
        with self.assertLogs("main", level="WARNING") as logs:
            await main.context_export.callback(interaction, FakeTextChannel())
        self.assertEqual(
            interaction.all_messages[0][0], "Context export is too large to send safely."
        )
        self.assertNotIn(SECRET, "\n".join(logs.output))

    async def test_resolved_key_failure_log_keeps_canonical_hash_and_hides_error_text(self) -> None:
        main.bot.admin_context_export_handler = AdminContextExportHandler(
            self.admin_context,
            FailingExportService(),  # type: ignore[arg-type]
        )
        interaction = FakeInteraction()

        with self.assertLogs("main", level="ERROR") as logs:
            await main.context_export.callback(interaction, FakeTextChannel())

        output = "\n".join(logs.output)
        self.assertIn(f"key_hash={main._context_key_hash(self._key())}", output)
        self.assertIn("error_type=RuntimeError", output)
        self.assertNotIn(SECRET, output)
        self.assertNotIn(SECRET, interaction.all_messages[0][0])

    async def test_guild_scope_logs_the_actual_resolved_key_hash(self) -> None:
        guild_factory = ContextKeyFactory(ContextScope.GUILD)
        guild_admin_context = AdminContextHandler(
            self.manager, guild_factory, ConservativeTokenEstimator()
        )
        main.bot.admin_context_export_handler = AdminContextExportHandler(
            guild_admin_context,
            ContextExportService(
                AdminContextInspectionService(
                    self.manager, ConservativeTokenEstimator()
                )
            ),
            utc_now=lambda: datetime(2026, 8, 8, 12, 0, tzinfo=UTC),
        )
        guild_key = guild_factory.create(
            guild_id=1, channel_id=10, identity=SimpleNamespace(user_id=100)
        )
        await self.manager.append_message(guild_key, _message())
        interaction = FakeInteraction()

        with self.assertLogs("main", level="INFO") as logs:
            await main.context_export.callback(interaction, FakeTextChannel(channel_id=77))

        self.assertIn(f"key_hash={main._context_key_hash(guild_key)}", "\n".join(logs.output))
        self.assertNotEqual(
            main._context_key_hash(guild_key),
            main._context_key_hash((ContextScope.GUILD, 1, 77)),
        )


if __name__ == "__main__":
    unittest.main()
