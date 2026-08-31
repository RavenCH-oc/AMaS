"""Tests for safe, per-conversation summary scheduling and commits."""

import asyncio
import unittest

from services.config_loader import ContextSettings
from services.context_manager import ContextManager, ConversationKey
from services.conversation_summary import ConversationSummary
from services.llm.base import ConversationMessage
from services.summary_coordinator import SummaryCoordinator
from services.token_estimator import ConservativeTokenEstimator


def message(role: str, content: str) -> ConversationMessage:
    return ConversationMessage(role=role, content=content)


def settings(*, trigger: int = 1, minimum: int = 4) -> ContextSettings:
    return ContextSettings(
        max_messages=20,
        max_prompt_tokens=100,
        reserved_output_tokens=10,
        max_user_input_tokens=40,
        summary_trigger_tokens=trigger,
        summary_target_tokens=1,
        summary_min_messages=minimum,
    )


class RecordingSummaryService:
    def __init__(self, *, response: str = "新的摘要") -> None:
        self.response = response
        self.calls: list[tuple[ConversationSummary | None, tuple[ConversationMessage, ...]]] = []
        self.started = asyncio.Event()
        self.release: asyncio.Event | None = None
        self.active_calls = 0
        self.max_active_calls = 0
        self.error: Exception | None = None

    async def summarize(
        self,
        *,
        previous_summary: ConversationSummary | None,
        messages: tuple[ConversationMessage, ...],
    ) -> ConversationSummary:
        self.active_calls += 1
        self.max_active_calls = max(self.max_active_calls, self.active_calls)
        self.calls.append((previous_summary, messages))
        self.started.set()
        try:
            if self.release is not None:
                await self.release.wait()
            if self.error is not None:
                raise self.error
            return ConversationSummary(
                text=self.response,
                source_message_count=len(messages),
                revision=(previous_summary.revision if previous_summary else 0) + 1,
            )
        finally:
            self.active_calls -= 1


class SummaryCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_does_not_run_before_trigger_or_minimum_message_count(self) -> None:
        manager = ContextManager(max_messages=20)
        key = ConversationKey(1, 10, 100)
        service = RecordingSummaryService()
        coordinator = SummaryCoordinator(
            manager, service, ConservativeTokenEstimator(), settings(trigger=10_000)
        )
        await self._append_exchanges(manager, key, 2)

        outcome = await coordinator.maybe_summarize(key)

        self.assertFalse(outcome.attempted)
        self.assertEqual(service.calls, [])

        coordinator = SummaryCoordinator(
            manager, service, ConservativeTokenEstimator(), settings(trigger=1, minimum=6)
        )
        outcome = await coordinator.maybe_summarize(key)
        self.assertFalse(outcome.attempted)
        self.assertEqual(service.calls, [])

    async def test_summarizes_only_oldest_complete_exchanges_and_keeps_latest(self) -> None:
        manager = ContextManager(max_messages=20)
        key = ConversationKey(1, 10, 100)
        service = RecordingSummaryService()
        coordinator = SummaryCoordinator(
            manager, service, ConservativeTokenEstimator(), settings()
        )
        await self._append_exchanges(manager, key, 3)

        outcome = await coordinator.maybe_summarize(key)

        self.assertTrue(outcome.committed)
        self.assertEqual(len(service.calls), 1)
        selected = service.calls[0][1]
        self.assertEqual(
            selected,
            (
                message("user", "user-0"),
                message("assistant", "assistant-0"),
                message("user", "user-1"),
                message("assistant", "assistant-1"),
            ),
        )
        self.assertEqual(
            await manager.get_messages(key),
            (message("user", "user-2"), message("assistant", "assistant-2")),
        )
        summary = await manager.get_summary(key)
        assert summary is not None
        self.assertEqual(summary.revision, 1)

    async def test_never_summarizes_an_assistant_prefix_or_orphan(self) -> None:
        manager = ContextManager(max_messages=20)
        key = ConversationKey(1, 10, 100)
        service = RecordingSummaryService()
        coordinator = SummaryCoordinator(
            manager, service, ConservativeTokenEstimator(), settings()
        )
        for entry in (
            message("assistant", "orphan"),
            message("user", "u1"),
            message("assistant", "a1"),
            message("user", "u2"),
            message("assistant", "a2"),
            message("user", "unfinished"),
        ):
            await manager.append_message(key, entry)

        outcome = await coordinator.maybe_summarize(key)

        self.assertFalse(outcome.attempted)
        self.assertEqual(service.calls, [])
        self.assertEqual(len(await manager.get_messages(key)), 6)

    async def test_summary_failure_preserves_history(self) -> None:
        manager = ContextManager(max_messages=20)
        key = ConversationKey(1, 10, 100)
        service = RecordingSummaryService()
        service.error = RuntimeError("summary failed")
        coordinator = SummaryCoordinator(
            manager, service, ConservativeTokenEstimator(), settings()
        )
        await self._append_exchanges(manager, key, 2)
        before = await manager.get_messages(key)

        with self.assertLogs("services.summary_coordinator", level="ERROR"):
            outcome = await coordinator.maybe_summarize(key)

        self.assertTrue(outcome.attempted)
        self.assertFalse(outcome.committed)
        self.assertEqual(await manager.get_messages(key), before)
        self.assertIsNone(await manager.get_summary(key))

    async def test_clear_during_summary_causes_safe_commit_failure(self) -> None:
        manager = ContextManager(max_messages=20)
        key = ConversationKey(1, 10, 100)
        service = RecordingSummaryService()
        service.release = asyncio.Event()
        coordinator = SummaryCoordinator(
            manager, service, ConservativeTokenEstimator(), settings()
        )
        await self._append_exchanges(manager, key, 2)

        task = asyncio.create_task(coordinator.maybe_summarize(key))
        await service.started.wait()
        await manager.clear(key)
        service.release.set()
        outcome = await task

        self.assertTrue(outcome.attempted)
        self.assertFalse(outcome.committed)
        self.assertEqual(await manager.get_messages(key), ())
        self.assertIsNone(await manager.get_summary(key))

    async def test_same_key_summary_work_is_serialized(self) -> None:
        manager = ContextManager(max_messages=20)
        key = ConversationKey(1, 10, 100)
        service = RecordingSummaryService()
        service.release = asyncio.Event()
        coordinator = SummaryCoordinator(
            manager, service, ConservativeTokenEstimator(), settings()
        )
        await self._append_exchanges(manager, key, 2)

        first = asyncio.create_task(coordinator.maybe_summarize(key))
        await service.started.wait()
        second = asyncio.create_task(coordinator.maybe_summarize(key))
        await asyncio.sleep(0)
        self.assertEqual(len(service.calls), 1)
        service.release.set()
        await asyncio.gather(first, second)
        self.assertEqual(service.max_active_calls, 1)

    async def test_different_keys_can_summarize_in_parallel(self) -> None:
        manager = ContextManager(max_messages=20)
        service = RecordingSummaryService()
        service.release = asyncio.Event()
        coordinator = SummaryCoordinator(
            manager, service, ConservativeTokenEstimator(), settings()
        )
        first_key = ConversationKey(1, 10, 100)
        second_key = ConversationKey(1, 10, 200)
        await self._append_exchanges(manager, first_key, 2)
        await self._append_exchanges(manager, second_key, 2)

        first = asyncio.create_task(coordinator.maybe_summarize(first_key))
        second = asyncio.create_task(coordinator.maybe_summarize(second_key))
        try:
            await asyncio.wait_for(self._wait_for_call_count(service, 2), timeout=0.1)
        finally:
            service.release.set()
            await asyncio.gather(first, second)

        self.assertEqual(service.max_active_calls, 2)

    @staticmethod
    async def _append_exchanges(
        manager: ContextManager, key: ConversationKey, count: int
    ) -> None:
        for index in range(count):
            await manager.append_exchange(
                key,
                message("user", f"user-{index}"),
                message("assistant", f"assistant-{index}"),
            )

    @staticmethod
    async def _wait_for_call_count(service: RecordingSummaryService, count: int) -> None:
        while len(service.calls) < count:
            await asyncio.sleep(0)


if __name__ == "__main__":
    unittest.main()
