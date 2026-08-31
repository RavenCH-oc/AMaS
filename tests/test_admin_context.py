"""Tests for authorized target-channel context administration without an LLM."""

import unittest
from types import SimpleNamespace

from handlers.admin_context import (
    AdminContextHandler,
    InvalidTargetChannelError,
    UnsupportedAdminContextScopeError,
)
from services.context_key_factory import ContextKeyFactory
from services.context_manager import ContextManager
from services.context_scope import ContextScope
from services.conversation_summary import ConversationSummary
from services.llm.base import ConversationMessage
from services.token_estimator import ConservativeTokenEstimator


class FakeInteraction:
    def __init__(self, *, user_id: int = 100, guild_id: int | None = 1) -> None:
        self.user = SimpleNamespace(id=user_id, display_name="Owner")
        self.guild_id = guild_id


class FakeTextChannel:
    def __init__(self, channel_id: int, guild_id: int) -> None:
        self.id = channel_id
        self.guild = SimpleNamespace(id=guild_id)


def user_message(content: str) -> ConversationMessage:
    return ConversationMessage(
        role="user", content=content, author_id=100, author_display_name="Owner"
    )


class AdminContextHandlerTests(unittest.IsolatedAsyncioTestCase):
    def _handler(
        self, scope: ContextScope
    ) -> tuple[AdminContextHandler, ContextManager, ContextKeyFactory]:
        manager = ContextManager(max_messages=20)
        factory = ContextKeyFactory(scope)
        return (
            AdminContextHandler(manager, factory, ConservativeTokenEstimator()),
            manager,
            factory,
        )

    async def test_clear_channel_scope_removes_target_messages_and_summary_only(self) -> None:
        handler, manager, factory = self._handler(ContextScope.CHANNEL)
        interaction = FakeInteraction()
        target = FakeTextChannel(10, 1)
        other = FakeTextChannel(20, 1)
        identity = SimpleNamespace(user_id=100)
        target_key = factory.create(guild_id=1, channel_id=10, identity=identity)
        other_key = factory.create(guild_id=1, channel_id=20, identity=identity)
        first = user_message("first")
        second = ConversationMessage(role="assistant", content="answer")
        await manager.append_message(target_key, first)
        await manager.append_message(target_key, second)
        await manager.commit_summary(
            target_key,
            expected_messages=(first,),
            summary=ConversationSummary("safe summary", 1, 1),
            remove_message_count=1,
        )
        await manager.append_message(other_key, user_message("other"))

        result = await handler.clear(interaction, target)

        self.assertEqual(result.channel_id, 10)
        self.assertEqual(await manager.get_messages(target_key), ())
        self.assertIsNone(await manager.get_summary(target_key))
        self.assertEqual(await manager.get_messages(other_key), (user_message("other"),))

    async def test_guild_scope_clear_only_affects_target_guild(self) -> None:
        handler, manager, factory = self._handler(ContextScope.GUILD)
        interaction = FakeInteraction()
        identity = SimpleNamespace(user_id=100)
        first_key = factory.create(guild_id=1, channel_id=10, identity=identity)
        second_key = factory.create(guild_id=2, channel_id=10, identity=identity)
        await manager.append_message(first_key, user_message("guild one"))
        await manager.append_message(second_key, user_message("guild two"))

        await handler.clear(interaction, FakeTextChannel(10, 1))

        self.assertEqual(await manager.get_messages(first_key), ())
        self.assertEqual(await manager.get_messages(second_key), (user_message("guild two"),))

    async def test_invalid_other_guild_target_is_rejected_without_mutation(self) -> None:
        handler, manager, factory = self._handler(ContextScope.CHANNEL)
        interaction = FakeInteraction()
        key = factory.create(
            guild_id=1, channel_id=10, identity=SimpleNamespace(user_id=100)
        )
        await manager.append_message(key, user_message("keep"))

        with self.assertRaises(InvalidTargetChannelError):
            await handler.clear(interaction, FakeTextChannel(10, 2))

        self.assertEqual(await manager.get_messages(key), (user_message("keep"),))

    async def test_user_channel_scope_is_explicitly_not_supported_for_admin_clear(self) -> None:
        handler, manager, factory = self._handler(ContextScope.USER_CHANNEL)
        interaction = FakeInteraction()
        key = factory.create(
            guild_id=1, channel_id=10, identity=SimpleNamespace(user_id=100)
        )
        await manager.append_message(key, user_message("keep"))

        with self.assertRaises(UnsupportedAdminContextScopeError):
            await handler.clear(interaction, FakeTextChannel(10, 1))

        self.assertEqual(await manager.get_messages(key), (user_message("keep"),))

    async def test_status_returns_safe_statistics_without_creating_context_or_lock(self) -> None:
        handler, manager, factory = self._handler(ContextScope.CHANNEL)
        interaction = FakeInteraction()
        target = FakeTextChannel(10, 1)

        status = await handler.get_status(interaction, target)

        self.assertEqual(status.scope, ContextScope.CHANNEL)
        self.assertEqual(status.recent_message_count, 0)
        self.assertFalse(status.has_summary)
        self.assertIsNone(status.summary_revision)
        self.assertIsNone(status.estimated_summary_tokens)
        self.assertFalse(status.has_active_request_lock)
        key = factory.create(
            guild_id=1, channel_id=10, identity=SimpleNamespace(user_id=100)
        )
        self.assertEqual(await manager.get_messages(key), ())
        self.assertFalse(await manager.has_active_request_lock(key))


if __name__ == "__main__":
    unittest.main()
