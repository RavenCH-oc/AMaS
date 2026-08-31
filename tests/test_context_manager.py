"""Tests for in-memory short-term conversation context."""

import asyncio
import unittest

from services.context_manager import (
    ContextManager,
    ContextMutationBusyError,
    ConversationKey,
)
from services.conversation_summary import ConversationSummary
from services.llm.base import ConversationMessage


def message(role: str, content: str) -> ConversationMessage:
    return ConversationMessage(role=role, content=content)


class ContextManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_new_key_returns_empty_tuple(self) -> None:
        manager = ContextManager()
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)

        messages = await manager.get_messages(key)

        self.assertEqual(messages, ())
        self.assertIsInstance(messages, tuple)

    async def test_append_preserves_message_order(self) -> None:
        manager = ContextManager()
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        expected = (message("user", "one"), message("assistant", "two"))

        for entry in expected:
            await manager.append_message(key, entry)

        self.assertEqual(await manager.get_messages(key), expected)

    async def test_different_user_ids_are_isolated(self) -> None:
        manager = ContextManager()
        first_key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        second_key = ConversationKey(guild_id=1, channel_id=10, user_id=200)

        await manager.append_message(first_key, message("user", "first"))

        self.assertEqual(await manager.get_messages(second_key), ())

    async def test_different_channel_ids_are_isolated(self) -> None:
        manager = ContextManager()
        first_key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        second_key = ConversationKey(guild_id=1, channel_id=20, user_id=100)

        await manager.append_message(first_key, message("user", "first"))

        self.assertEqual(await manager.get_messages(second_key), ())

    async def test_different_guild_ids_are_isolated(self) -> None:
        manager = ContextManager()
        first_key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        second_key = ConversationKey(guild_id=2, channel_id=10, user_id=100)

        await manager.append_message(first_key, message("user", "first"))

        self.assertEqual(await manager.get_messages(second_key), ())

    async def test_oldest_messages_are_removed_at_limit(self) -> None:
        manager = ContextManager(max_messages=3)
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)

        for index in range(5):
            await manager.append_message(key, message("user", str(index)))

        self.assertEqual(
            await manager.get_messages(key),
            (message("user", "2"), message("user", "3"), message("user", "4")),
        )

    async def test_clear_only_removes_the_requested_key(self) -> None:
        manager = ContextManager()
        first_key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        second_key = ConversationKey(guild_id=1, channel_id=10, user_id=200)
        await manager.append_message(first_key, message("user", "first"))
        await manager.append_message(second_key, message("user", "second"))

        await manager.clear(first_key)

        self.assertEqual(await manager.get_messages(first_key), ())
        self.assertEqual(await manager.get_messages(second_key), (message("user", "second"),))

    async def test_clearing_an_empty_key_succeeds(self) -> None:
        manager = ContextManager()
        key = ConversationKey(guild_id=None, channel_id=10, user_id=100)

        await manager.clear(key)

        self.assertEqual(await manager.get_messages(key), ())

    async def test_message_snapshot_cannot_modify_internal_state(self) -> None:
        manager = ContextManager()
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        await manager.append_message(key, message("user", "original"))

        snapshot = await manager.get_messages(key)
        modified_snapshot = snapshot + (message("assistant", "local only"),)

        self.assertEqual(len(snapshot), 1)
        self.assertEqual(len(modified_snapshot), 2)
        self.assertEqual(await manager.get_messages(key), (message("user", "original"),))

    async def test_concurrent_appends_do_not_lose_messages(self) -> None:
        manager = ContextManager(max_messages=20)
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)

        await asyncio.gather(
            *(
                manager.append_message(key, message("user", f"message-{index}"))
                for index in range(20)
            )
        )

        stored_messages = await manager.get_messages(key)
        self.assertEqual(len(stored_messages), 20)
        self.assertEqual(
            {entry.content for entry in stored_messages},
            {f"message-{index}" for index in range(20)},
        )

    async def test_summary_commit_replaces_only_the_expected_prefix(self) -> None:
        manager = ContextManager(max_messages=10)
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        first_exchange = (
            message("user", "first question"),
            message("assistant", "first answer"),
        )
        latest_exchange = (
            message("user", "latest question"),
            message("assistant", "latest answer"),
        )
        for entry in first_exchange + latest_exchange:
            await manager.append_message(key, entry)

        committed = await manager.commit_summary(
            key,
            expected_messages=first_exchange,
            summary=ConversationSummary("第一份摘要", 2, 1),
            remove_message_count=2,
        )

        self.assertTrue(committed)
        self.assertEqual(await manager.get_messages(key), latest_exchange)
        summary = await manager.get_summary(key)
        assert summary is not None
        self.assertEqual(summary.text, "第一份摘要")
        self.assertEqual(summary.revision, 1)

    async def test_summary_commit_fails_when_expected_prefix_changed(self) -> None:
        manager = ContextManager(max_messages=10)
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        await manager.append_message(key, message("user", "actual"))
        expected = (message("user", "different"),)

        committed = await manager.commit_summary(
            key,
            expected_messages=expected,
            summary=ConversationSummary("不應保存", 1, 1),
            remove_message_count=1,
        )

        self.assertFalse(committed)
        self.assertIsNone(await manager.get_summary(key))
        self.assertEqual(await manager.get_messages(key), (message("user", "actual"),))

    async def test_summary_revision_increments_after_each_successful_commit(self) -> None:
        manager = ContextManager(max_messages=10)
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        first = (message("user", "one"),)
        second = (message("assistant", "two"),)
        for entry in first + second:
            await manager.append_message(key, entry)

        self.assertTrue(
            await manager.commit_summary(
                key,
                expected_messages=first,
                summary=ConversationSummary("first", 1, 1),
                remove_message_count=1,
            )
        )
        self.assertTrue(
            await manager.commit_summary(
                key,
                expected_messages=second,
                summary=ConversationSummary("second", 1, 1),
                remove_message_count=1,
            )
        )

        summary = await manager.get_summary(key)
        assert summary is not None
        self.assertEqual(summary.revision, 2)

    async def test_clear_removes_both_messages_and_summary(self) -> None:
        manager = ContextManager(max_messages=10)
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        expected = (message("user", "one"),)
        await manager.append_message(key, expected[0])
        await manager.commit_summary(
            key,
            expected_messages=expected,
            summary=ConversationSummary("摘要", 1, 1),
            remove_message_count=1,
        )

        await manager.clear(key)

        self.assertEqual(await manager.get_messages(key), ())
        self.assertIsNone(await manager.get_summary(key))

    async def test_generation_is_monotonic_for_successful_state_mutations_only(self) -> None:
        manager = ContextManager(max_messages=10)
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        first = message("user", "one")
        second = message("assistant", "two")

        self.assertEqual(await manager.get_generation(key), 0)
        await manager.get_state(key)
        await manager.get_messages(key)
        await manager.get_summary(key)
        self.assertEqual(await manager.get_generation(key), 0)

        await manager.append_message(key, first)
        self.assertEqual(await manager.get_generation(key), 1)
        await manager.append_exchange(key, message("user", "three"), second)
        self.assertEqual(await manager.get_generation(key), 2)
        self.assertTrue(
            await manager.commit_summary(
                key,
                expected_messages=(first,),
                summary=ConversationSummary("summary", 1, 1),
                remove_message_count=1,
            )
        )
        self.assertEqual(await manager.get_generation(key), 3)
        await manager.replace_state(key, messages=(first, second), summary=None)
        self.assertEqual(await manager.get_generation(key), 4)
        await manager.clear(key)
        self.assertEqual(await manager.get_generation(key), 5)
        await manager.clear(key)
        self.assertEqual(await manager.get_generation(key), 6)

    async def test_mutation_scope_fails_closed_while_normal_request_is_active(self) -> None:
        manager = ContextManager()
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        entered = asyncio.Event()
        release = asyncio.Event()

        async def hold_request_scope() -> None:
            async with manager.request_scope(key):
                entered.set()
                await release.wait()

        task = asyncio.create_task(hold_request_scope())
        await entered.wait()
        try:
            with self.assertRaises(ContextMutationBusyError):
                async with manager.try_mutation_scope(key):
                    self.fail("A busy mutation scope must not be entered.")
        finally:
            release.set()
            await task

    async def test_normal_request_runs_after_mutation_scope_releases(self) -> None:
        manager = ContextManager()
        key = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        request_started = asyncio.Event()
        request_entered = asyncio.Event()

        async def wait_for_request_scope() -> None:
            request_started.set()
            async with manager.request_scope(key):
                request_entered.set()

        async with manager.try_mutation_scope(key):
            task = asyncio.create_task(wait_for_request_scope())
            await request_started.wait()
            self.assertFalse(request_entered.is_set())

        await request_entered.wait()
        await task

    async def test_mutation_scope_does_not_globally_serialize_a_different_key(self) -> None:
        manager = ContextManager()
        key_a = ConversationKey(guild_id=1, channel_id=10, user_id=100)
        key_b = ConversationKey(guild_id=1, channel_id=20, user_id=100)
        mutation_entered = asyncio.Event()
        release_mutation = asyncio.Event()
        request_b_entered = asyncio.Event()

        async def hold_key_a_mutation() -> None:
            async with manager.try_mutation_scope(key_a):
                mutation_entered.set()
                await release_mutation.wait()

        async def enter_key_b_request() -> None:
            async with manager.request_scope(key_b):
                request_b_entered.set()

        mutation = asyncio.create_task(hold_key_a_mutation())
        await mutation_entered.wait()
        request = asyncio.create_task(enter_key_b_request())
        try:
            await asyncio.wait_for(request_b_entered.wait(), timeout=1)
        finally:
            release_mutation.set()
            await mutation
            await request


if __name__ == "__main__":
    unittest.main()
