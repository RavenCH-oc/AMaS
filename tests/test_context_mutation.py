"""Tests for the internal, bounded Phase 4D-3B context mutation primitive."""

import asyncio
import tempfile
import traceback
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

from services.config_loader import MemoryPersistenceSettings
from services.context_manager import ContextManager, ConversationKey
from services.context_mutation import (
    ContextMutationFinalizationError,
    ContextMutationOperation,
    ContextMutationService,
    ContextMutationStatus,
)
from services.context_scope import ContextScope
from services.conversation_summary import ConversationSummary
from services.llm.base import ConversationMessage
from services.memory.context_key import PersistentContextKey
from services.memory.models import MemoryWriteResult
from services.memory.persistence_service import (
    ContextMemoryMutationError,
    ContextPersistenceService,
)
from services.memory.sqlite_memory_repository import SQLiteMemoryRepository


UTC = timezone.utc
SECRET = "SECRET_REMOVED_CONTEXT_DO_NOT_LOG"


def _key() -> ConversationKey:
    return ConversationKey(
        guild_id=1,
        channel_id=10,
        user_id=None,
        scope=ContextScope.CHANNEL,
    )


def _settings(path: Path, *, enabled: bool = True) -> MemoryPersistenceSettings:
    return MemoryPersistenceSettings(
        enabled=enabled,
        database_path=path,
        max_recent_messages_per_context=20,
        retention_days=30,
        cleanup_on_startup=False,
        lazy_load=True,
    )


def _message(role: str, content: str, *, source_message_id: int | None = None) -> ConversationMessage:
    return ConversationMessage(
        role=role,
        content=content,
        author_id=100 if role == "user" else None,
        author_display_name="Creator" if role == "user" else None,
        source_message_id=source_message_id,
        created_at_utc=datetime(2026, 8, 8, 12, 0, tzinfo=UTC),
    )


def _exchange(index: int) -> tuple[ConversationMessage, ConversationMessage]:
    return (
        _message("user", f"user-{index}", source_message_id=10_000 + index),
        _message("assistant", f"assistant-{index}"),
    )


class ContextMutationRamTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.manager = ContextManager(max_messages=20)
        self.key = _key()
        self.service = ContextMutationService(self.manager)

    async def test_prepare_validates_only_an_exact_user_assistant_tail(self) -> None:
        empty = await self.service.prepare_remove_last_exchange(
            self.key, guild_id=1, channel_id=10
        )
        self.assertEqual(empty.status, ContextMutationStatus.NO_CONTEXT)

        await self.manager.append_message(self.key, _message("user", "only"))
        one = await self.service.prepare_remove_last_exchange(
            self.key, guild_id=1, channel_id=10
        )
        self.assertEqual(one.status, ContextMutationStatus.NO_COMPLETE_TAIL_EXCHANGE)

        await self.manager.replace_state(
            self.key,
            messages=(
                _message("assistant", "wrong-first"),
                _message("user", "wrong-last"),
            ),
            summary=None,
        )
        malformed = await self.service.prepare_remove_last_exchange(
            self.key, guild_id=1, channel_id=10
        )
        self.assertEqual(malformed.status, ContextMutationStatus.NO_COMPLETE_TAIL_EXCHANGE)

        await self.manager.replace_state(
            self.key, messages=_exchange(1), summary=ConversationSummary(SECRET, 2, 1)
        )
        ready = await self.service.prepare_remove_last_exchange(
            self.key, guild_id=1, channel_id=10
        )
        self.assertEqual(ready.status, ContextMutationStatus.READY)
        self.assertIsNotNone(ready.precondition)
        self.assertEqual(ready.precondition.operation, ContextMutationOperation.REMOVE_LAST_EXCHANGE)
        self.assertNotIn(SECRET, repr(ready))
        self.assertEqual(await self.manager.get_summary(self.key), ConversationSummary(SECRET, 2, 1))

        for messages in (
            (_message("user", "first"), _message("user", "second")),
            (_message("assistant", "first"), _message("assistant", "second")),
        ):
            with self.subTest(messages=tuple(message.role for message in messages)):
                await self.manager.replace_state(self.key, messages=messages, summary=None)
                prepared = await self.service.prepare_remove_last_exchange(
                    self.key, guild_id=1, channel_id=10
                )
                self.assertEqual(
                    prepared.status, ContextMutationStatus.NO_COMPLETE_TAIL_EXCHANGE
                )

    async def test_disabled_persistence_removes_exactly_two_and_preserves_summary(self) -> None:
        first = _exchange(1)
        last = _exchange(2)
        summary = ConversationSummary(SECRET, 2, 1)
        await self.manager.replace_state(
            self.key, messages=first + last, summary=summary
        )
        before_generation = await self.manager.get_generation(self.key)
        preparation = await self.service.prepare_remove_last_exchange(
            self.key, guild_id=1, channel_id=10
        )
        assert preparation.precondition is not None

        result = await self.service.remove_last_exchange(
            self.key,
            guild_id=1,
            channel_id=10,
            precondition=preparation.precondition,
        )

        self.assertEqual(result.status, ContextMutationStatus.APPLIED)
        self.assertEqual(result.removed_message_count, 2)
        self.assertFalse(result.summary_removed)
        self.assertEqual(result.previous_generation, before_generation)
        self.assertEqual(result.next_generation, before_generation + 1)
        self.assertEqual(await self.manager.get_messages(self.key), first)
        self.assertEqual(await self.manager.get_summary(self.key), summary)
        self.assertNotIn(SECRET, repr(result))

    async def test_changed_generation_returns_stale_without_mutation(self) -> None:
        await self.manager.append_exchange(self.key, *_exchange(1))
        preparation = await self.service.prepare_remove_last_exchange(
            self.key, guild_id=1, channel_id=10
        )
        assert preparation.precondition is not None
        await self.manager.append_exchange(self.key, *_exchange(2))
        before = await self.manager.get_state(self.key)
        before_generation = await self.manager.get_generation(self.key)

        result = await self.service.remove_last_exchange(
            self.key,
            guild_id=1,
            channel_id=10,
            precondition=preparation.precondition,
        )

        self.assertEqual(result.status, ContextMutationStatus.STALE_PRECONDITION)
        self.assertEqual(await self.manager.get_state(self.key), before)
        self.assertEqual(await self.manager.get_generation(self.key), before_generation)

    async def test_busy_scope_returns_content_free_busy_without_reading_state(self) -> None:
        await self.manager.append_exchange(self.key, *_exchange(1))
        entered = asyncio.Event()
        release = asyncio.Event()

        async def hold_request() -> None:
            async with self.manager.request_scope(self.key):
                entered.set()
                await release.wait()

        task = asyncio.create_task(hold_request())
        await entered.wait()
        try:
            preparation = await self.service.prepare_remove_last_exchange(
                self.key, guild_id=1, channel_id=10
            )
            self.assertEqual(preparation.status, ContextMutationStatus.BUSY)
        finally:
            release.set()
            await task


class ContextMutationPersistenceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.path = Path(self._temporary_directory.name) / "memory.sqlite3"
        self.repository = SQLiteMemoryRepository(self.path)
        await self.repository.initialize()
        self.key = _key()

    async def asyncTearDown(self) -> None:
        await self.repository.aclose()
        self._temporary_directory.cleanup()

    async def _loaded_service(
        self,
    ) -> tuple[ContextManager, ContextPersistenceService, ContextMutationService]:
        manager = ContextManager(max_messages=20)
        persistence = ContextPersistenceService(
            manager, _settings(self.path), self.repository
        )
        async with manager.request_scope(self.key):
            await persistence.ensure_loaded(self.key)
        return manager, persistence, ContextMutationService(manager, persistence)

    async def test_ram_loaded_persists_first_preserves_summary_and_keeps_empty_row(self) -> None:
        manager, persistence, service = await self._loaded_service()
        summary = ConversationSummary(SECRET, 2, 1)
        await manager.replace_state(self.key, messages=_exchange(1), summary=summary)
        async with manager.request_scope(self.key):
            self.assertTrue(
                await persistence.persist_snapshot(
                    self.key, summarized_message_count=2
                )
            )
        before_generation = await manager.get_generation(self.key)
        before_revision = persistence.loaded_revision(self.key)
        preparation = await service.prepare_remove_last_exchange(
            self.key, guild_id=1, channel_id=10
        )
        assert preparation.precondition is not None

        result = await service.remove_last_exchange(
            self.key,
            guild_id=1,
            channel_id=10,
            precondition=preparation.precondition,
        )

        durable = await self.repository.load_state_for_mutation(
            PersistentContextKey.from_conversation_key(self.key)
        )
        self.assertEqual(result.status, ContextMutationStatus.APPLIED)
        self.assertEqual(result.previous_revision, before_revision)
        self.assertEqual(result.next_revision, before_revision + 1)
        self.assertEqual(result.previous_generation, before_generation)
        self.assertEqual(result.next_generation, before_generation + 1)
        self.assertEqual(await manager.get_messages(self.key), ())
        self.assertEqual(await manager.get_summary(self.key), summary)
        self.assertTrue(durable.exists)
        self.assertEqual(durable.messages, ())
        self.assertEqual(durable.summary, summary)
        self.assertEqual(durable.summarized_through_sequence, 2)
        self.assertEqual(durable.state_revision, before_revision + 1)

    async def test_ram_loaded_missing_record_uses_revision_zero_create_path(self) -> None:
        manager, persistence, service = await self._loaded_service()
        await manager.append_exchange(self.key, *_exchange(1))
        self.assertEqual(persistence.loaded_revision(self.key), 0)
        self.assertFalse(persistence.loaded_record_exists(self.key))
        preparation = await service.prepare_remove_last_exchange(
            self.key, guild_id=1, channel_id=10
        )
        assert preparation.precondition is not None

        result = await service.remove_last_exchange(
            self.key,
            guild_id=1,
            channel_id=10,
            precondition=preparation.precondition,
        )

        durable = await self.repository.load_state_for_mutation(
            PersistentContextKey.from_conversation_key(self.key)
        )
        self.assertEqual(result.status, ContextMutationStatus.APPLIED)
        self.assertEqual(result.previous_revision, 0)
        self.assertEqual(result.next_revision, 1)
        self.assertTrue(durable.exists)
        self.assertEqual(durable.messages, ())
        self.assertIsNone(durable.summary)

    async def test_persistent_save_failure_and_conflict_leave_ram_unchanged_without_retry(self) -> None:
        manager, persistence, service = await self._loaded_service()
        await manager.append_exchange(self.key, *_exchange(1))
        async with manager.request_scope(self.key):
            self.assertTrue(await persistence.persist_snapshot(self.key))
        preparation = await service.prepare_remove_last_exchange(
            self.key, guild_id=1, channel_id=10
        )
        assert preparation.precondition is not None
        before = await manager.get_state(self.key)
        before_generation = await manager.get_generation(self.key)

        with patch.object(
            persistence,
            "save_state_for_mutation",
            side_effect=ContextMemoryMutationError("fixed failure"),
        ):
            with self.assertRaises(ContextMemoryMutationError):
                await service.remove_last_exchange(
                    self.key,
                    guild_id=1,
                    channel_id=10,
                    precondition=preparation.precondition,
                )
        self.assertEqual(await manager.get_state(self.key), before)
        self.assertEqual(await manager.get_generation(self.key), before_generation)

        save = AsyncMock(
            return_value=MemoryWriteResult(
                written=False,
                state_revision=persistence.loaded_revision(self.key) + 1,
                message_count=0,
                summary_revision=None,
                revision_conflict=True,
            )
        )
        with patch.object(persistence, "save_state_for_mutation", save):
            conflict = await service.remove_last_exchange(
                self.key,
                guild_id=1,
                channel_id=10,
                precondition=preparation.precondition,
            )
        self.assertEqual(conflict.status, ContextMutationStatus.STALE_PRECONDITION)
        self.assertEqual(save.await_count, 1)
        self.assertEqual(await manager.get_state(self.key), before)
        self.assertEqual(await manager.get_generation(self.key), before_generation)

    async def test_cancellation_after_durable_cas_finishes_finalization_before_reraising(
        self,
    ) -> None:
        manager, persistence, service = await self._loaded_service()
        await manager.append_exchange(self.key, *_exchange(1))
        async with manager.request_scope(self.key):
            self.assertTrue(await persistence.persist_snapshot(self.key))
        before_generation = await manager.get_generation(self.key)
        before_revision = persistence.loaded_revision(self.key)
        preparation = await service.prepare_remove_last_exchange(
            self.key, guild_id=1, channel_id=10
        )
        assert preparation.precondition is not None
        finalization_entered = asyncio.Event()
        release_finalization = asyncio.Event()
        original_replace_state = manager.replace_state

        async def hold_ram_finalization(*args: object, **kwargs: object) -> None:
            finalization_entered.set()
            await release_finalization.wait()
            await original_replace_state(*args, **kwargs)

        with patch.object(manager, "replace_state", side_effect=hold_ram_finalization):
            mutation = asyncio.create_task(
                service.remove_last_exchange(
                    self.key,
                    guild_id=1,
                    channel_id=10,
                    precondition=preparation.precondition,
                )
            )
            await finalization_entered.wait()
            mutation.cancel()
            release_finalization.set()
            with self.assertRaises(asyncio.CancelledError):
                await mutation

        durable = await self.repository.load_state_for_mutation(
            PersistentContextKey.from_conversation_key(self.key)
        )
        self.assertEqual(durable.messages, ())
        self.assertEqual(await manager.get_messages(self.key), ())
        self.assertEqual(persistence.loaded_revision(self.key), before_revision + 1)
        self.assertTrue(persistence.loaded_record_exists(self.key))
        self.assertEqual(await manager.get_generation(self.key), before_generation + 1)
        async with manager.request_scope(self.key):
            pass
        self.assertFalse(await manager.has_active_request_lock(self.key))

    async def test_cancellation_before_durable_cas_does_not_fabricate_applied_result(self) -> None:
        manager, persistence, service = await self._loaded_service()
        await manager.append_exchange(self.key, *_exchange(1))
        async with manager.request_scope(self.key):
            self.assertTrue(await persistence.persist_snapshot(self.key))
        before_state = await manager.get_state(self.key)
        before_generation = await manager.get_generation(self.key)
        before_revision = persistence.loaded_revision(self.key)
        preparation = await service.prepare_remove_last_exchange(
            self.key, guild_id=1, channel_id=10
        )
        assert preparation.precondition is not None
        save_entered = asyncio.Event()
        durable_save_permitted = asyncio.Event()

        async def wait_before_durable_save(*args: object, **kwargs: object) -> MemoryWriteResult:
            save_entered.set()
            await durable_save_permitted.wait()
            raise AssertionError("Cancellation must interrupt before a durable write.")

        with patch.object(
            persistence, "save_state_for_mutation", side_effect=wait_before_durable_save
        ):
            mutation = asyncio.create_task(
                service.remove_last_exchange(
                    self.key,
                    guild_id=1,
                    channel_id=10,
                    precondition=preparation.precondition,
                )
            )
            await save_entered.wait()
            mutation.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await mutation

        durable = await self.repository.load_state_for_mutation(
            PersistentContextKey.from_conversation_key(self.key)
        )
        self.assertEqual(durable.messages, before_state.messages)
        self.assertEqual(await manager.get_state(self.key), before_state)
        self.assertEqual(await manager.get_generation(self.key), before_generation)
        self.assertEqual(persistence.loaded_revision(self.key), before_revision)

    async def test_post_cas_finalization_failure_invalidates_stale_ram_until_safe_reload(
        self,
    ) -> None:
        manager, persistence, service = await self._loaded_service()
        summary = ConversationSummary(SECRET, 2, 1)
        await manager.replace_state(self.key, messages=_exchange(1), summary=summary)
        async with manager.request_scope(self.key):
            self.assertTrue(
                await persistence.persist_snapshot(self.key, summarized_message_count=2)
            )
        preparation = await service.prepare_remove_last_exchange(
            self.key, guild_id=1, channel_id=10
        )
        assert preparation.precondition is not None

        with patch.object(
            persistence,
            "record_mutation_write",
            side_effect=RuntimeError("unexpected finalization failure"),
        ):
            with self.assertRaises(ContextMutationFinalizationError) as raised:
                await service.remove_last_exchange(
                    self.key,
                    guild_id=1,
                    channel_id=10,
                    precondition=preparation.precondition,
                )

        durable = await self.repository.load_state_for_mutation(
            PersistentContextKey.from_conversation_key(self.key)
        )
        self.assertIsNone(raised.exception.__cause__)
        self.assertFalse(persistence.is_loaded(self.key))
        invalidated_state = await manager.get_state(self.key)
        self.assertEqual(invalidated_state.messages, ())
        self.assertIsNone(invalidated_state.summary)
        self.assertEqual(durable.messages, ())
        self.assertEqual(durable.summary, summary)
        async with manager.request_scope(self.key):
            await persistence.ensure_loaded(self.key)
        self.assertTrue(persistence.is_loaded(self.key))
        self.assertEqual(await manager.get_messages(self.key), ())
        self.assertEqual(await manager.get_summary(self.key), summary)

    async def test_unloaded_ram_uses_mutation_read_and_remains_unloaded(self) -> None:
        first_manager, first_persistence, _ = await self._loaded_service()
        await first_manager.replace_state(
            self.key,
            messages=_exchange(1) + _exchange(2),
            summary=ConversationSummary("summary", 2, 1),
        )
        async with first_manager.request_scope(self.key):
            self.assertTrue(
                await first_persistence.persist_snapshot(
                    self.key, summarized_message_count=2
                )
            )

        second_manager = ContextManager(max_messages=20)
        second_persistence = ContextPersistenceService(
            second_manager, _settings(self.path), self.repository
        )
        service = ContextMutationService(second_manager, second_persistence)
        preparation = await service.prepare_remove_last_exchange(
            self.key, guild_id=1, channel_id=10
        )
        assert preparation.precondition is not None
        with patch.object(
            second_persistence,
            "load_state_for_mutation",
            wraps=second_persistence.load_state_for_mutation,
        ) as read:
            result = await service.remove_last_exchange(
                self.key,
                guild_id=1,
                channel_id=10,
                precondition=preparation.precondition,
            )

        durable = await self.repository.load_state_for_mutation(
            PersistentContextKey.from_conversation_key(self.key)
        )
        self.assertEqual(result.status, ContextMutationStatus.APPLIED)
        self.assertEqual(read.await_count, 1)
        self.assertFalse(second_persistence.is_loaded(self.key))
        self.assertEqual(await second_manager.get_messages(self.key), ())
        self.assertEqual([item.content for item in durable.messages], ["user-1", "assistant-1"])
        self.assertEqual(durable.summarized_through_sequence, 2)

    async def test_unloaded_missing_record_is_no_context_without_creation(self) -> None:
        manager = ContextManager(max_messages=20)
        persistence = ContextPersistenceService(manager, _settings(self.path), self.repository)
        service = ContextMutationService(manager, persistence)

        preparation = await service.prepare_remove_last_exchange(
            self.key, guild_id=1, channel_id=10
        )

        self.assertEqual(preparation.status, ContextMutationStatus.NO_CONTEXT)
        self.assertFalse(persistence.is_loaded(self.key))
        self.assertFalse(
            (
                await self.repository.load_state_for_mutation(
                    PersistentContextKey.from_conversation_key(self.key)
                )
            ).exists
        )

    async def test_mutation_repository_errors_suppress_content_from_exception_chains_and_logs(
        self,
    ) -> None:
        class FailingRepository:
            async def load_state_for_mutation(self, key: object) -> object:
                raise RuntimeError(SECRET)

            async def save_state(self, *args: object, **kwargs: object) -> object:
                raise RuntimeError(SECRET)

        manager = ContextManager(max_messages=20)
        persistence = ContextPersistenceService(
            manager,
            _settings(self.path),
            FailingRepository(),  # type: ignore[arg-type]
        )

        async def mutation_read() -> None:
            await persistence.load_state_for_mutation(self.key)

        async def mutation_write() -> None:
            await persistence.save_state_for_mutation(
                self.key,
                messages=_exchange(1),
                summary=ConversationSummary(SECRET, 2, 1),
                summarized_through_sequence=0,
                expected_revision=0,
            )

        for operation, invoke in (
            ("mutation_read", mutation_read),
            ("mutation_write", mutation_write),
        ):
            with self.subTest(operation=operation):
                with self.assertLogs(
                    "services.memory.persistence_service", level="ERROR"
                ) as logs:
                    with self.assertRaises(ContextMemoryMutationError) as raised:
                        await invoke()

                exception = raised.exception
                rendered_traceback = "".join(traceback.format_exception(exception))
                self.assertNotIn(SECRET, str(exception))
                self.assertNotIn(SECRET, repr(exception))
                self.assertIsNone(exception.__cause__)
                self.assertNotIn(SECRET, rendered_traceback)
                self.assertNotIn(SECRET, "\n".join(logs.output))
                self.assertIn(f"operation={operation}", "\n".join(logs.output))
                self.assertIn("error_type=RuntimeError", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
