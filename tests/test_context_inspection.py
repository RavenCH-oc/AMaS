"""Read-only and privacy regression tests for Phase 4D-1 context inspection."""

import asyncio
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from handlers.admin_context import AdminContextHandler, format_context_inspection
from services.config_loader import MemoryPersistenceSettings
from services.context_inspection import (
    AdminContextInspectionService,
    ContextInspection,
    ContextMessageInspection,
    InvalidContextInspectionLimit,
)
from services.context_key_factory import ContextKeyFactory
from services.context_manager import ContextManager
from services.context_scope import ContextScope
from services.conversation_summary import ConversationSummary
from services.llm.base import ConversationMessage
from services.memory.context_key import PersistentContextKey
from services.memory.models import (
    PersistentContextInspectionSnapshot,
    PersistentContextMetadata,
)
from services.memory.persistence_service import (
    ContextMemoryInspectionError,
    ContextPersistenceService,
)
from services.memory.sqlite_memory_repository import SQLiteMemoryRepository
from services.token_estimator import ConservativeTokenEstimator


SECRET_CONTEXT_TEXT = "SECRET_CONTEXT_TEXT_DO_NOT_RENDER"


class FakeInteraction:
    def __init__(self, *, guild_id: int | None = 1) -> None:
        self.guild_id = guild_id
        self.user = SimpleNamespace(id=100, display_name="Creator")


class FakeTextChannel:
    def __init__(self, channel_id: int = 10, guild_id: int = 1) -> None:
        self.id = channel_id
        self.guild = SimpleNamespace(id=guild_id)


def _settings(path: Path, *, enabled: bool = True) -> MemoryPersistenceSettings:
    return MemoryPersistenceSettings(
        enabled=enabled,
        database_path=path,
        retention_days=90,
        max_recent_messages_per_context=40,
        cleanup_on_startup=True,
        lazy_load=True,
    )


def _message(index: int, *, role: str = "user") -> ConversationMessage:
    return ConversationMessage(
        role=role,
        content=f"message {index} {SECRET_CONTEXT_TEXT}",
        author_id=100 if role == "user" else None,
        author_display_name="Creator" if role == "user" else None,
        source_message_id=10_000 + index if role == "user" else None,
        created_at_utc=datetime(2026, 8, 8, 12, index % 60, tzinfo=UTC),
    )


class FakeInspectionPersistence:
    """Record which durable inspection route is used by one service call."""

    enabled = True

    def __init__(
        self,
        *,
        ram_loaded: bool,
        metadata: PersistentContextMetadata,
        snapshot: PersistentContextInspectionSnapshot,
    ) -> None:
        self._ram_loaded = ram_loaded
        self._metadata = metadata
        self._snapshot = snapshot
        self.metadata_calls = 0
        self.snapshot_calls = 0

    def is_loaded(self, key: object) -> bool:
        return self._ram_loaded

    async def inspect_metadata(self, key: object) -> PersistentContextMetadata:
        self.metadata_calls += 1
        return self._metadata

    async def inspect_context(
        self, key: object
    ) -> PersistentContextInspectionSnapshot:
        self.snapshot_calls += 1
        return self._snapshot


class ContextInspectionRamTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.manager = ContextManager(max_messages=20)
        self.factory = ContextKeyFactory(ContextScope.CHANNEL)
        self.handler = AdminContextHandler(
            self.manager, self.factory, ConservativeTokenEstimator()
        )
        self.interaction = FakeInteraction()
        self.target = FakeTextChannel()
        self.key = self.factory.create(
            guild_id=1, channel_id=10, identity=SimpleNamespace(user_id=100)
        )

    async def test_tail_is_metadata_only_oldest_to_newest_without_ram_mutation(self) -> None:
        for index in range(1, 13):
            await self.manager.append_message(
                self.key, _message(index, role="user" if index % 2 else "assistant")
            )
        before = await self.manager.get_state(self.key)

        inspection = await self.handler.inspect(self.interaction, self.target, limit=5)

        self.assertTrue(inspection.ram_loaded)
        self.assertEqual(inspection.selected_source, "ram")
        self.assertEqual(inspection.ram_recent_message_count, 12)
        self.assertEqual([message.ordinal for message in inspection.messages], [8, 9, 10, 11, 12])
        self.assertEqual(
            [message.role for message in inspection.messages],
            ["assistant", "user", "assistant", "user", "assistant"],
        )
        self.assertEqual(inspection.messages[1].author_id, 100)
        self.assertEqual(inspection.messages[1].source_message_id, 10_009)
        self.assertIsNone(inspection.messages[0].author_id)
        self.assertIsNone(inspection.messages[0].source_message_id)
        self.assertIsNone(inspection.messages[0].source_message_occurred_at_utc)
        self.assertEqual(
            inspection.messages[1].content_character_count,
            len(_message(9).content),
        )
        self.assertGreater(inspection.messages[1].estimated_content_tokens, 0)
        self.assertEqual(await self.manager.get_state(self.key), before)
        self.assertFalse(await self.manager.has_active_request_lock(self.key))

        rendered = format_context_inspection(inspection)
        self.assertNotIn(SECRET_CONTEXT_TEXT, repr(inspection))
        self.assertNotIn(SECRET_CONTEXT_TEXT, rendered)
        self.assertNotIn("content", ContextMessageInspection.__dataclass_fields__)

    async def test_invalid_limit_is_rejected_before_any_context_change(self) -> None:
        await self.manager.append_message(self.key, _message(1))
        before = await self.manager.get_state(self.key)

        with self.assertRaises(InvalidContextInspectionLimit):
            await self.handler.inspect(self.interaction, self.target, limit=0)
        with self.assertRaises(InvalidContextInspectionLimit):
            await self.handler.inspect(self.interaction, self.target, limit=21)

        self.assertEqual(await self.manager.get_state(self.key), before)

    async def test_summary_metadata_is_projected_without_summary_text(self) -> None:
        first = _message(1)
        await self.manager.append_message(self.key, first)
        await self.manager.append_message(self.key, _message(2, role="assistant"))
        summary = ConversationSummary(SECRET_CONTEXT_TEXT, 1, 1)
        self.assertTrue(
            await self.manager.commit_summary(
                self.key,
                expected_messages=(first,),
                summary=summary,
                remove_message_count=1,
            )
        )

        inspection = await self.handler.inspect(self.interaction, self.target)
        rendered = format_context_inspection(inspection)

        self.assertTrue(inspection.summary_exists)
        self.assertEqual(inspection.summary_revision, 1)
        self.assertEqual(
            inspection.estimated_summary_tokens,
            ConservativeTokenEstimator().estimate_text(SECRET_CONTEXT_TEXT),
        )
        self.assertNotIn(SECRET_CONTEXT_TEXT, repr(inspection))
        self.assertNotIn(SECRET_CONTEXT_TEXT, rendered)

    async def test_active_request_is_reported_without_acquiring_another_lock(self) -> None:
        entered = asyncio.Event()
        release = asyncio.Event()

        async def hold_request_lock() -> None:
            async with self.manager.request_scope(self.key):
                entered.set()
                await release.wait()

        task = asyncio.create_task(hold_request_lock())
        await entered.wait()
        try:
            inspection = await self.handler.inspect(self.interaction, self.target)
            self.assertTrue(inspection.active_request_lock)
            self.assertIn("Snapshot may be in-flight.", format_context_inspection(inspection))
        finally:
            release.set()
            await task

    async def test_loaded_ram_uses_persistent_metadata_without_durable_content_read(self) -> None:
        await self.manager.append_message(self.key, _message(1))
        persistence = FakeInspectionPersistence(
            ram_loaded=True,
            metadata=PersistentContextMetadata(True, 14, 8, 2, None, None),
            snapshot=PersistentContextInspectionSnapshot(
                True,
                99,
                (_message(2),),
                ConversationSummary(SECRET_CONTEXT_TEXT, 1, 9),
            ),
        )
        service = AdminContextInspectionService(
            self.manager,
            ConservativeTokenEstimator(),
            persistence,  # type: ignore[arg-type]
        )

        inspection = await service.inspect(
            self.key, guild_id=1, channel_id=10, limit=10
        )

        self.assertEqual(inspection.selected_source, "ram")
        self.assertEqual(inspection.persistent_state_revision, 14)
        self.assertEqual(inspection.persistent_message_count, 8)
        self.assertEqual(inspection.messages[0].content_character_count, len(_message(1).content))
        self.assertEqual(persistence.metadata_calls, 1)
        self.assertEqual(persistence.snapshot_calls, 0)


class ContextInspectionPersistentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.path = Path(self._temporary_directory.name) / "memory.sqlite3"
        self.repository = SQLiteMemoryRepository(self.path)
        await self.repository.initialize()
        self.factory = ContextKeyFactory(ContextScope.CHANNEL)
        self.key = self.factory.create(
            guild_id=1, channel_id=10, identity=SimpleNamespace(user_id=100)
        )
        self.interaction = FakeInteraction()
        self.target = FakeTextChannel()

    async def asyncTearDown(self) -> None:
        await self.repository.aclose()
        self._temporary_directory.cleanup()

    async def test_unloaded_ram_uses_durable_snapshot_without_loading_or_writing(self) -> None:
        first_manager = ContextManager(max_messages=20)
        first_persistence = ContextPersistenceService(
            first_manager, _settings(self.path), self.repository
        )
        async with first_manager.request_scope(self.key):
            await first_persistence.ensure_loaded(self.key)
            await first_manager.append_exchange(self.key, _message(1), _message(2, role="assistant"))
            self.assertTrue(await first_persistence.persist_snapshot(self.key))

        before = await self.repository.get_metadata(
            PersistentContextKey.from_conversation_key(self.key)
        )
        second_manager = ContextManager(max_messages=20)
        second_persistence = ContextPersistenceService(
            second_manager, _settings(self.path), self.repository
        )
        handler = AdminContextHandler(
            second_manager,
            self.factory,
            ConservativeTokenEstimator(),
            second_persistence,
        )

        async def metadata_must_not_be_read(key: object) -> object:
            raise AssertionError("RAM-unloaded inspection must use one durable snapshot.")

        second_persistence.inspect_metadata = metadata_must_not_be_read  # type: ignore[method-assign]

        inspection = await handler.inspect(self.interaction, self.target, limit=10)

        after = await self.repository.get_metadata(
            PersistentContextKey.from_conversation_key(self.key)
        )
        self.assertFalse(second_persistence.is_loaded(self.key))
        self.assertFalse(inspection.ram_loaded)
        self.assertEqual(await second_manager.get_messages(self.key), ())
        self.assertTrue(inspection.persistence_enabled)
        self.assertTrue(inspection.persistent_record_exists)
        self.assertEqual(inspection.persistent_state_revision, before.state_revision)
        self.assertEqual(inspection.persistent_message_count, 2)
        self.assertEqual(inspection.selected_source, "persistent")
        self.assertEqual([message.ordinal for message in inspection.messages], [1, 2])
        self.assertEqual(before, after)

    async def test_missing_persistent_context_stays_missing(self) -> None:
        manager = ContextManager(max_messages=20)
        persistence = ContextPersistenceService(manager, _settings(self.path), self.repository)
        handler = AdminContextHandler(
            manager, self.factory, ConservativeTokenEstimator(), persistence
        )

        async def metadata_must_not_be_read(key: object) -> object:
            raise AssertionError("RAM-unloaded missing context must use one snapshot.")

        persistence.inspect_metadata = metadata_must_not_be_read  # type: ignore[method-assign]

        inspection = await handler.inspect(self.interaction, self.target)

        self.assertFalse(inspection.ram_loaded)
        self.assertEqual(inspection.selected_source, "none")
        self.assertFalse(inspection.persistent_record_exists)
        self.assertEqual(inspection.messages, ())
        self.assertFalse(persistence.is_loaded(self.key))

    async def test_authoritative_missing_snapshot_cannot_retain_stale_metadata(self) -> None:
        manager = ContextManager(max_messages=20)
        persistence = FakeInspectionPersistence(
            ram_loaded=False,
            metadata=PersistentContextMetadata(True, 14, 8, 2, None, None),
            snapshot=PersistentContextInspectionSnapshot(False, None, (), None),
        )
        service = AdminContextInspectionService(
            manager,
            ConservativeTokenEstimator(),
            persistence,  # type: ignore[arg-type]
        )

        inspection = await service.inspect(
            self.key, guild_id=1, channel_id=10, limit=10
        )

        self.assertFalse(inspection.ram_loaded)
        self.assertFalse(inspection.persistent_record_exists)
        self.assertIsNone(inspection.persistent_state_revision)
        self.assertEqual(inspection.persistent_message_count, 0)
        self.assertEqual(inspection.selected_source, "none")
        self.assertEqual(inspection.messages, ())
        self.assertFalse(inspection.summary_exists)
        self.assertEqual(persistence.metadata_calls, 0)
        self.assertEqual(persistence.snapshot_calls, 1)

    async def test_durable_inspection_failure_fails_closed_without_logging_content(self) -> None:
        class FailingRepository:
            async def get_metadata(self, key: object) -> object:
                raise RuntimeError(SECRET_CONTEXT_TEXT)

        manager = ContextManager(max_messages=20)
        persistence = ContextPersistenceService(
            manager, _settings(self.path), FailingRepository()  # type: ignore[arg-type]
        )
        handler = AdminContextHandler(
            manager, self.factory, ConservativeTokenEstimator(), persistence
        )

        with self.assertLogs("services.memory.persistence_service", level="ERROR") as logs:
            with self.assertRaises(ContextMemoryInspectionError):
                await handler.inspect(self.interaction, self.target)

        self.assertEqual(await manager.get_messages(self.key), ())
        self.assertFalse(persistence.is_loaded(self.key))
        self.assertNotIn(SECRET_CONTEXT_TEXT, "\n".join(logs.output))


class ContextInspectionFormatterTests(unittest.TestCase):
    def test_formatter_bounds_discord_output_and_keeps_newest_entries(self) -> None:
        inspection = ContextInspection(
            scope=ContextScope.CHANNEL,
            guild_id=1,
            channel_id=10,
            ram_loaded=True,
            ram_recent_message_count=20,
            persistence_enabled=True,
            persistent_record_exists=True,
            persistent_state_revision=99,
            persistent_message_count=20,
            summary_exists=True,
            summary_revision=8,
            estimated_summary_tokens=1234,
            active_request_lock=False,
            selected_source="ram",
            messages=tuple(
                ContextMessageInspection(
                    ordinal=index,
                    role="user" if index % 2 else "assistant",
                    author_id=123456789012345678 if index % 2 else None,
                    source_message_id=223456789012345678 if index % 2 else None,
                    source_message_occurred_at_utc=datetime(2026, 8, 8, 12, index, tzinfo=UTC),
                    content_character_count=999999,
                    estimated_content_tokens=888888,
                )
                for index in range(1, 21)
            ),
        )

        rendered = format_context_inspection(inspection)

        self.assertLessEqual(len(rendered), 2_000)
        self.assertIn("... older metadata omitted", rendered)
        self.assertIn("#20", rendered)
        self.assertNotIn(SECRET_CONTEXT_TEXT, rendered)


if __name__ == "__main__":
    unittest.main()
