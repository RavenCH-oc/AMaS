"""Command-boundary tests for confirmed /context_remove_last mutations."""

import asyncio
import re
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import main
from handlers.admin_context import AdminContextHandler
from handlers.admin_context_mutation import AdminContextMutationHandler
from handlers.admin_guard import ACCESS_DENIED_MESSAGE, AdminCommandGuard
from services.admin_access import AdminAccessControl
from services.config_loader import AdminSettings
from services.context_key_factory import ContextKeyFactory
from services.context_manager import ContextManager
from services.context_mutation import ContextMutationService
from services.context_mutation_confirmation import ContextMutationConfirmationStore
from services.context_scope import ContextScope
from services.conversation_summary import ConversationSummary
from services.llm.base import ConversationMessage
from services.token_estimator import ConservativeTokenEstimator


UTC = timezone.utc
SECRET = "SECRET_REMOVED_CONTEXT_DO_NOT_LOG"
_CODE_PATTERN = re.compile(r"Confirmation code: ([A-Za-z0-9_-]+)")
_KEY_HASH_PATTERN = re.compile(r"key_hash=([0-9a-f]{12})")


class FakeMonotonicClock:
    def __init__(self) -> None:
        self.value = 1_000.0

    def __call__(self) -> float:
        return self.value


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

    async def send(
        self,
        content: str,
        *,
        ephemeral: bool = False,
        allowed_mentions: object | None = None,
    ) -> None:
        self.messages.append((content, ephemeral, allowed_mentions))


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


def _message(role: str, content: str) -> ConversationMessage:
    return ConversationMessage(
        role=role,
        content=content,
        author_id=100 if role == "user" else None,
        author_display_name=SECRET if role == "user" else None,
        source_message_id=1 if role == "user" else None,
        created_at_utc=datetime(2026, 8, 8, 12, 0, tzinfo=UTC),
    )


def _exchange(index: int) -> tuple[ConversationMessage, ConversationMessage]:
    return (
        _message("user", f"{SECRET}-user-{index}"),
        _message("assistant", f"{SECRET}-assistant-{index}"),
    )


class ContextRemoveLastCommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._original_guard = main.bot.admin_guard
        self._original_handler = main.bot.admin_context_mutation_handler
        self.manager = ContextManager(max_messages=20)
        self.factory = ContextKeyFactory(ContextScope.CHANNEL)
        self.clock = FakeMonotonicClock()
        self.admin_context = AdminContextHandler(
            self.manager, self.factory, ConservativeTokenEstimator()
        )
        self.handler = AdminContextMutationHandler(
            self.admin_context,
            ContextMutationService(self.manager),
            ContextMutationConfirmationStore(clock=self.clock),
        )
        main.bot.admin_guard = AdminCommandGuard(
            AdminAccessControl(
                AdminSettings(owner_user_ids=frozenset({100}), admin_channel_ids=frozenset({999}))
            )
        )
        main.bot.admin_context_mutation_handler = self.handler

    def tearDown(self) -> None:
        main.bot.admin_guard = self._original_guard
        main.bot.admin_context_mutation_handler = self._original_handler

    def _key(self, *, channel_id: int = 10):
        return self.factory.create(
            guild_id=1, channel_id=channel_id, identity=SimpleNamespace(user_id=100)
        )

    async def _prepare(self, *, channel_id: int = 10) -> tuple[FakeInteraction, str]:
        interaction = FakeInteraction()
        await main.context_remove_last.callback(
            interaction, FakeTextChannel(channel_id=channel_id), None, False
        )
        self.assertEqual(interaction.response.deferred, [True])
        response = interaction.all_messages[0][0]
        matched = _CODE_PATTERN.search(response)
        self.assertIsNotNone(matched)
        assert matched is not None
        return interaction, matched.group(1)

    async def _confirm(
        self, confirmation_code: str, *, channel_id: int = 10, user_id: int = 100
    ) -> FakeInteraction:
        interaction = FakeInteraction(user_id=user_id)
        await main.context_remove_last.callback(
            interaction, FakeTextChannel(channel_id=channel_id), confirmation_code, True
        )
        return interaction

    def _key_hash_from_logs(self, records: list[str]) -> str:
        matches = _KEY_HASH_PATTERN.findall("\n".join(records))
        self.assertEqual(len(matches), 1)
        return matches[0]

    async def test_command_is_registered_and_authorization_precedes_all_mutation_work(self) -> None:
        self.assertIn(
            "context_remove_last", {command.name for command in main.bot.tree.get_commands()}
        )
        guard = DenyingGuard()
        main.bot.admin_guard = guard  # type: ignore[assignment]
        await self.manager.append_exchange(self._key(), *_exchange(1))

        await main.context_remove_last.callback(
            FakeInteraction(), FakeTextChannel(), None, False
        )

        self.assertEqual(guard.calls, ["context_remove_last"])
        self.assertEqual(await self.manager.get_messages(self._key()), _exchange(1))

    async def test_denials_and_dm_are_ephemeral_without_preparing(self) -> None:
        await self.manager.append_exchange(self._key(), *_exchange(1))
        for interaction in (
            FakeInteraction(user_id=200),
            FakeInteraction(channel_id=888),
            FakeInteraction(guild_id=None),
        ):
            with self.subTest(user_id=interaction.user.id, channel_id=interaction.channel_id):
                await main.context_remove_last.callback(
                    interaction, FakeTextChannel(), None, False
                )
                self.assertEqual(len(interaction.all_messages), 1)
                self.assertTrue(interaction.all_messages[0][1])
                self.assertEqual(await self.manager.get_messages(self._key()), _exchange(1))

    async def test_prepare_success_is_ephemeral_content_free_and_mention_safe(self) -> None:
        await self.manager.append_exchange(self._key(), *_exchange(1))
        with self.assertLogs("main", level="INFO") as logs:
            interaction, confirmation_code = await self._prepare()
        response, ephemeral, allowed_mentions = interaction.all_messages[0]

        self.assertTrue(ephemeral)
        self.assertIsNotNone(allowed_mentions)
        self.assertTrue(self.handler.is_well_formed_confirmation_code(confirmation_code))
        self.assertIn("remove 2 messages / 1 formal exchange", response)
        self.assertIn("Summary: preserved", response)
        self.assertNotIn(SECRET, response)
        self.assertNotIn("@everyone", response)
        self.assertNotIn(SECRET, "\n".join(logs.output))

    async def test_partial_or_malformed_confirmation_never_falls_back_to_prepare(self) -> None:
        await self.manager.append_exchange(self._key(), *_exchange(1))
        for confirmation_code, confirm in ((None, True), ("malformed", True), ("token", False)):
            with self.subTest(confirmation_code=confirmation_code, confirm=confirm):
                interaction = FakeInteraction()
                await main.context_remove_last.callback(
                    interaction, FakeTextChannel(), confirmation_code, confirm
                )
                self.assertEqual(interaction.response.deferred, [])
                self.assertEqual(len(interaction.all_messages), 1)
                self.assertTrue(interaction.all_messages[0][1])
                self.assertEqual(await self.manager.get_messages(self._key()), _exchange(1))

    async def test_prepare_non_ready_statuses_do_not_issue_confirmation_codes(self) -> None:
        no_context = FakeInteraction()
        await main.context_remove_last.callback(no_context, FakeTextChannel(), None, False)
        self.assertNotIn("Confirmation code:", no_context.all_messages[0][0])

        await self.manager.append_message(self._key(), _message("user", SECRET))
        malformed = FakeInteraction()
        await main.context_remove_last.callback(malformed, FakeTextChannel(), None, False)
        self.assertNotIn("Confirmation code:", malformed.all_messages[0][0])

        entered = asyncio.Event()
        release = asyncio.Event()

        async def hold_request() -> None:
            async with self.manager.request_scope(self._key()):
                entered.set()
                await release.wait()

        task = asyncio.create_task(hold_request())
        await entered.wait()
        try:
            busy = FakeInteraction()
            await main.context_remove_last.callback(busy, FakeTextChannel(), None, False)
            self.assertNotIn("Confirmation code:", busy.all_messages[0][0])
            self.assertIn("busy", busy.all_messages[0][0])
        finally:
            release.set()
            await task

    async def test_invalid_target_and_unsupported_scope_fail_closed(self) -> None:
        await self.manager.append_exchange(self._key(), *_exchange(1))
        other_guild = FakeInteraction()
        await main.context_remove_last.callback(
            other_guild, FakeTextChannel(guild_id=2), None, False
        )
        self.assertEqual(await self.manager.get_messages(self._key()), _exchange(1))
        self.assertTrue(other_guild.all_messages[0][1])

        user_factory = ContextKeyFactory(ContextScope.USER_CHANNEL)
        unsupported_context = AdminContextHandler(
            self.manager, user_factory, ConservativeTokenEstimator()
        )
        main.bot.admin_context_mutation_handler = AdminContextMutationHandler(
            unsupported_context,
            ContextMutationService(self.manager),
            ContextMutationConfirmationStore(clock=self.clock),
        )
        unsupported = FakeInteraction()
        await main.context_remove_last.callback(unsupported, FakeTextChannel(), None, False)
        self.assertIn("does not support", unsupported.all_messages[0][0])

    async def test_expired_cross_target_and_cross_user_codes_are_rejected_without_mutation(self) -> None:
        await self.manager.append_exchange(self._key(), *_exchange(1))
        _, expired_code = await self._prepare()
        self.clock.value += 120
        expired = await self._confirm(expired_code)
        self.assertIn("invalid, expired", expired.all_messages[0][0])
        self.assertEqual(await self.manager.get_messages(self._key()), _exchange(1))

        _, cross_target_code = await self._prepare()
        cross_target = await self._confirm(cross_target_code, channel_id=20)
        self.assertIn("does not match", cross_target.all_messages[0][0])
        self.assertEqual(await self.manager.get_messages(self._key()), _exchange(1))
        self.assertEqual(await self.manager.get_messages(self._key(channel_id=20)), ())

        cross_user = await self._confirm(cross_target_code, user_id=200)
        self.assertEqual(cross_user.all_messages, [(ACCESS_DENIED_MESSAGE, True, None)])
        self.assertEqual(await self.manager.get_messages(self._key()), _exchange(1))

    async def test_success_is_single_use_and_logs_no_removed_content(self) -> None:
        await self.manager.append_exchange(self._key(), *_exchange(1))
        _, confirmation_code = await self._prepare()
        with self.assertLogs("main", level="INFO") as logs:
            applied = await self._confirm(confirmation_code)

        self.assertIn("Removed messages: 2", applied.all_messages[0][0])
        self.assertTrue(applied.all_messages[0][1])
        self.assertIsNotNone(applied.all_messages[0][2])
        self.assertEqual(await self.manager.get_messages(self._key()), ())
        self.assertNotIn(SECRET, "\n".join(logs.output))
        replay = await self._confirm(confirmation_code)
        self.assertIn("invalid, expired", replay.all_messages[0][0])
        self.assertEqual(await self.manager.get_messages(self._key()), ())

    async def test_channel_scope_prepare_and_apply_logs_share_the_canonical_key_hash(self) -> None:
        await self.manager.append_exchange(self._key(), *_exchange(1))
        with self.assertLogs("main", level="INFO") as prepare_logs:
            _, confirmation_code = await self._prepare()
        with self.assertLogs("main", level="INFO") as apply_logs:
            applied = await self._confirm(confirmation_code)

        self.assertIn("Removed messages: 2", applied.all_messages[0][0])
        self.assertEqual(
            self._key_hash_from_logs(prepare_logs.output),
            self._key_hash_from_logs(apply_logs.output),
        )

    async def test_guild_scope_uses_resolved_key_not_target_channel_tuple_for_audit_hash(self) -> None:
        guild_factory = ContextKeyFactory(ContextScope.GUILD)
        guild_key = guild_factory.create(
            guild_id=1, channel_id=10, identity=SimpleNamespace(user_id=100)
        )
        self.assertEqual(
            guild_key,
            guild_factory.create(
                guild_id=1, channel_id=20, identity=SimpleNamespace(user_id=100)
            ),
        )
        guild_admin_context = AdminContextHandler(
            self.manager, guild_factory, ConservativeTokenEstimator()
        )
        main.bot.admin_context_mutation_handler = AdminContextMutationHandler(
            guild_admin_context,
            ContextMutationService(self.manager),
            ContextMutationConfirmationStore(clock=self.clock),
        )
        await self.manager.append_exchange(guild_key, *_exchange(1))

        with self.assertLogs("main", level="INFO") as prepare_logs:
            _, confirmation_code = await self._prepare(channel_id=10)
        with self.assertLogs("main", level="INFO") as apply_logs:
            applied = await self._confirm(confirmation_code, channel_id=10)

        canonical_hash = main._context_key_hash(guild_key)
        self.assertIn("Removed messages: 2", applied.all_messages[0][0])
        self.assertEqual(self._key_hash_from_logs(prepare_logs.output), canonical_hash)
        self.assertEqual(self._key_hash_from_logs(apply_logs.output), canonical_hash)
        self.assertNotEqual(
            canonical_hash,
            main._context_key_hash((ContextScope.GUILD, 1, 10)),
        )

    async def test_preview_does_not_invalidate_a_confirmation(self) -> None:
        await self.manager.append_exchange(self._key(), *_exchange(1))
        _, confirmation_code = await self._prepare()

        await self.admin_context.preview(FakeInteraction(), FakeTextChannel())
        applied = await self._confirm(confirmation_code)

        self.assertIn("Removed messages: 2", applied.all_messages[0][0])
        self.assertEqual(await self.manager.get_messages(self._key()), ())

    async def test_mutation_failure_response_is_private_and_still_consumes_code(self) -> None:
        await self.manager.append_exchange(self._key(), *_exchange(1))
        _, confirmation_code = await self._prepare()
        with patch.object(
            self.handler._mutation_service,  # type: ignore[attr-defined]
            "remove_last_exchange",
            side_effect=RuntimeError(SECRET),
        ):
            with self.assertLogs("main", level="ERROR") as logs:
                failed = await self._confirm(confirmation_code)

        self.assertNotIn(SECRET, failed.all_messages[0][0])
        self.assertNotIn(SECRET, "\n".join(logs.output))
        self.assertEqual(await self.manager.get_messages(self._key()), _exchange(1))
        replay = await self._confirm(confirmation_code)
        self.assertIn("invalid, expired", replay.all_messages[0][0])

    async def test_stale_after_exchange_summary_and_clear_never_mutates_again(self) -> None:
        await self.manager.append_exchange(self._key(), *_exchange(1))
        _, after_exchange_code = await self._prepare()
        await self.manager.append_exchange(self._key(), *_exchange(2))
        stale_exchange = await self._confirm(after_exchange_code)
        self.assertIn("changed after preparation", stale_exchange.all_messages[0][0])
        self.assertEqual(await self.manager.get_messages(self._key()), _exchange(1) + _exchange(2))

        _, after_summary_code = await self._prepare()
        current = await self.manager.get_messages(self._key())
        await self.manager.replace_state(
            self._key(), messages=current, summary=ConversationSummary(SECRET, 2, 1)
        )
        stale_summary = await self._confirm(after_summary_code)
        self.assertIn("changed after preparation", stale_summary.all_messages[0][0])
        self.assertEqual(await self.manager.get_messages(self._key()), current)

        _, after_clear_code = await self._prepare()
        await self.admin_context.clear(FakeInteraction(), FakeTextChannel())
        stale_clear = await self._confirm(after_clear_code)
        self.assertIn("changed after preparation", stale_clear.all_messages[0][0])
        self.assertEqual(await self.manager.get_messages(self._key()), ())

    async def test_busy_apply_consumes_confirmation_without_interrupting_request(self) -> None:
        await self.manager.append_exchange(self._key(), *_exchange(1))
        _, confirmation_code = await self._prepare()
        entered = asyncio.Event()
        release = asyncio.Event()

        async def hold_request() -> None:
            async with self.manager.request_scope(self._key()):
                entered.set()
                await release.wait()

        task = asyncio.create_task(hold_request())
        await entered.wait()
        try:
            busy = await self._confirm(confirmation_code)
            self.assertIn("busy", busy.all_messages[0][0])
            self.assertEqual(await self.manager.get_messages(self._key()), _exchange(1))
        finally:
            release.set()
            await task
        replay = await self._confirm(confirmation_code)
        self.assertIn("invalid, expired", replay.all_messages[0][0])


if __name__ == "__main__":
    unittest.main()
