"""Read-only full retained-context export tests for Phase 4D-2C."""

import asyncio
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from services.config_loader import MemoryPersistenceSettings
from services.context_export import (
    MAX_CONTEXT_EXPORT_BYTES,
    ContextExportService,
)
from services.context_inspection import AdminContextInspectionService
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
from services.memory.persistence_service import ContextPersistenceService
from services.memory.sqlite_memory_repository import SQLiteMemoryRepository
from services.token_estimator import ConservativeTokenEstimator


SECRET = "SECRET_FULL_CONTEXT_EXPORT_DO_NOT_LOG"


def _settings(path: Path) -> MemoryPersistenceSettings:
    return MemoryPersistenceSettings(
        enabled=True,
        database_path=path,
        retention_days=90,
        max_recent_messages_per_context=40,
        cleanup_on_startup=True,
        lazy_load=True,
    )


def _message(
    index: int,
    *,
    role: str = "user",
    content: str | None = None,
) -> ConversationMessage:
    return ConversationMessage(
        role=role,
        content=content if content is not None else f"{SECRET} message {index}",
        author_id=100 if role == "user" else None,
        author_display_name=SECRET if role == "user" else None,
        source_message_id=10_000 + index if role == "user" else None,
        created_at_utc=datetime(2026, 8, 8, 12, index % 60, tzinfo=UTC),
    )


class FakeExportPersistence:
    """Observe the shared source-reader selection without durable content leakage."""

    enabled = True

    def __init__(
        self,
        *,
        ram_loaded: bool,
        metadata: PersistentContextMetadata,
        snapshot: PersistentContextInspectionSnapshot,
        summarized_through: int = 0,
    ) -> None:
        self._ram_loaded = ram_loaded
        self._metadata = metadata
        self._snapshot = snapshot
        self._summarized_through = summarized_through
        self.metadata_calls = 0
        self.snapshot_calls = 0

    def is_loaded(self, key: object) -> bool:
        return self._ram_loaded

    def loaded_summarized_through(self, key: object) -> int:
        if not self._ram_loaded:
            raise AssertionError("unloaded source must not read local loaded metadata")
        return self._summarized_through

    async def inspect_metadata(self, key: object) -> PersistentContextMetadata:
        self.metadata_calls += 1
        return self._metadata

    async def inspect_context(
        self, key: object
    ) -> PersistentContextInspectionSnapshot:
        self.snapshot_calls += 1
        return self._snapshot


class ContextExportRamTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.manager = ContextManager(max_messages=20)
        self.factory = ContextKeyFactory(ContextScope.CHANNEL)
        self.key = self.factory.create(
            guild_id=1, channel_id=10, identity=SimpleNamespace(user_id=100)
        )

    def _service(self, persistence: object | None = None) -> ContextExportService:
        return ContextExportService(
            AdminContextInspectionService(
                self.manager,
                ConservativeTokenEstimator(),
                persistence,  # type: ignore[arg-type]
            )
        )

    async def test_full_unicode_multiline_content_and_summary_round_trip_without_mutation(
        self,
    ) -> None:
        summarized = _message(1, content=f"summary source {SECRET}")
        retained_content = (
            f"繁體中文 {SECRET}\r\nEnglish 😀\n@everyone\n```python\nprint('raw')\n```\n"
            + "x" * 280
        )
        retained = _message(2, role="assistant", content=retained_content)
        await self.manager.append_message(self.key, summarized)
        await self.manager.append_message(self.key, retained)
        self.assertTrue(
            await self.manager.commit_summary(
                self.key,
                expected_messages=(summarized,),
                summary=ConversationSummary(f"full summary {SECRET}", 1, 4),
                remove_message_count=1,
            )
        )
        before_state = await self.manager.get_state(self.key)
        before_generation = await self.manager.get_generation(self.key)
        reader = AdminContextInspectionService(
            self.manager, ConservativeTokenEstimator()
        )
        service = ContextExportService(reader)

        snapshot = await service.snapshot(self.key, guild_id=1, channel_id=10)
        assert snapshot is not None
        payload = service.render(snapshot)
        preview = await reader.preview(self.key, guild_id=1, channel_id=10, limit=1)

        self.assertEqual(snapshot.selected_source, "ram")
        self.assertEqual(snapshot.messages, (retained,))
        self.assertEqual(snapshot.summary, before_state.summary)
        self.assertIn(retained_content, payload.text)
        self.assertIn(f"full summary {SECRET}", payload.text)
        self.assertIn("\r\n", payload.text)
        self.assertEqual(payload.data.decode("utf-8"), payload.text)
        self.assertNotIn(SECRET, repr(snapshot))
        self.assertNotIn(SECRET, repr(payload))
        self.assertLessEqual(preview.messages[0].preview_character_count, 240)
        self.assertTrue(preview.messages[0].truncated)
        self.assertNotIn("…", retained_content)
        self.assertEqual(await self.manager.get_state(self.key), before_state)
        self.assertEqual(await self.manager.get_generation(self.key), before_generation)

    async def test_loaded_ram_never_reads_durable_content_and_uses_local_progress(self) -> None:
        ram_message = _message(1, content=f"RAM only {SECRET}")
        await self.manager.append_message(self.key, ram_message)
        persistence = FakeExportPersistence(
            ram_loaded=True,
            metadata=PersistentContextMetadata(True, 17, 3, 2, None, None),
            snapshot=PersistentContextInspectionSnapshot(
                True,
                99,
                (_message(2, content="durable content must not appear"),),
                ConversationSummary("durable summary must not appear", 1, 9),
            ),
            summarized_through=12,
        )

        snapshot = await self._service(persistence).snapshot(
            self.key, guild_id=1, channel_id=10
        )
        assert snapshot is not None
        payload = ContextExportService.render(snapshot)

        self.assertEqual(snapshot.selected_source, "ram")
        self.assertTrue(snapshot.ram_was_loaded)
        self.assertEqual(snapshot.persistent_revision, 17)
        self.assertEqual(snapshot.summarized_through_sequence, 12)
        self.assertEqual(snapshot.messages, (ram_message,))
        self.assertIn("Summarized Through Sequence: 12", payload.text)
        self.assertNotIn("durable content must not appear", payload.text)
        self.assertEqual(persistence.metadata_calls, 1)
        self.assertEqual(persistence.snapshot_calls, 0)

    async def test_active_request_is_observed_without_waiting_or_acquiring_a_lock(self) -> None:
        await self.manager.append_message(self.key, _message(1))
        entered = asyncio.Event()
        release = asyncio.Event()

        async def hold_request() -> None:
            async with self.manager.request_scope(self.key):
                entered.set()
                await release.wait()

        task = asyncio.create_task(hold_request())
        await entered.wait()
        try:
            snapshot = await self._service().snapshot(
                self.key, guild_id=1, channel_id=10
            )
            assert snapshot is not None
            self.assertTrue(snapshot.active_request)
            self.assertIn("Active Request: yes", self._service().render(snapshot).text)
        finally:
            release.set()
            await task

    async def test_persistence_disabled_uses_ram_or_reports_no_context(self) -> None:
        service = self._service()
        self.assertIsNone(await service.snapshot(self.key, guild_id=1, channel_id=10))
        await self.manager.append_message(self.key, _message(1))
        snapshot = await service.snapshot(self.key, guild_id=1, channel_id=10)
        assert snapshot is not None
        self.assertFalse(snapshot.persistence_enabled)
        self.assertEqual(snapshot.selected_source, "ram")

    async def test_render_reports_oversize_without_silent_truncation(self) -> None:
        huge = _message(1, content="x" * (MAX_CONTEXT_EXPORT_BYTES + 1))
        await self.manager.append_message(self.key, huge)
        snapshot = await self._service().snapshot(self.key, guild_id=1, channel_id=10)
        assert snapshot is not None
        payload = ContextExportService.render(snapshot)

        self.assertGreater(payload.byte_count, MAX_CONTEXT_EXPORT_BYTES)
        self.assertIn(huge.content, payload.text)


class ContextExportPersistentTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.path = Path(self._temporary_directory.name) / "memory.sqlite3"
        self.repository = SQLiteMemoryRepository(self.path)
        await self.repository.initialize()
        self.factory = ContextKeyFactory(ContextScope.CHANNEL)
        self.key = self.factory.create(
            guild_id=1, channel_id=10, identity=SimpleNamespace(user_id=100)
        )

    async def asyncTearDown(self) -> None:
        await self.repository.aclose()
        self._temporary_directory.cleanup()

    async def test_unloaded_ram_uses_one_authoritative_persistent_snapshot_without_access_update(
        self,
    ) -> None:
        first_manager = ContextManager(max_messages=20)
        first_persistence = ContextPersistenceService(
            first_manager, _settings(self.path), self.repository
        )
        first = _message(1, content=f"persisted first {SECRET}")
        second = _message(2, role="assistant", content=f"persisted second {SECRET}")
        third = _message(3, content=f"persisted third {SECRET}")
        fourth = _message(4, role="assistant", content=f"persisted fourth {SECRET}")
        async with first_manager.request_scope(self.key):
            await first_persistence.ensure_loaded(self.key)
            await first_manager.append_exchange(self.key, first, second)
            await first_manager.append_exchange(self.key, third, fourth)
            self.assertTrue(
                await first_manager.commit_summary(
                    self.key,
                    expected_messages=(first, second),
                    summary=ConversationSummary(f"persisted summary {SECRET}", 2, 1),
                    remove_message_count=2,
                )
            )
            self.assertTrue(
                await first_persistence.persist_snapshot(
                    self.key, summarized_message_count=2
                )
            )

        before = await self.repository.get_metadata(
            PersistentContextKey.from_conversation_key(self.key)
        )
        second_manager = ContextManager(max_messages=20)
        second_persistence = ContextPersistenceService(
            second_manager, _settings(self.path), self.repository
        )
        reader = AdminContextInspectionService(
            second_manager, ConservativeTokenEstimator(), second_persistence
        )
        service = ContextExportService(reader)

        async def metadata_must_not_be_read(key: object) -> object:
            raise AssertionError("unloaded export must use one authoritative snapshot")

        second_persistence.inspect_metadata = metadata_must_not_be_read  # type: ignore[method-assign]
        snapshot = await service.snapshot(self.key, guild_id=1, channel_id=10)
        after = await self.repository.get_metadata(
            PersistentContextKey.from_conversation_key(self.key)
        )

        assert snapshot is not None
        self.assertEqual(snapshot.selected_source, "persistent")
        self.assertFalse(snapshot.ram_was_loaded)
        self.assertEqual(snapshot.messages, (third, fourth))
        self.assertIsNotNone(snapshot.summary)
        assert snapshot.summary is not None
        self.assertEqual(snapshot.summary.text, f"persisted summary {SECRET}")
        self.assertEqual(snapshot.summary.source_message_count, 2)
        self.assertEqual(snapshot.summarized_through_sequence, 2)
        self.assertIn(
            "Summarized Through Sequence: 2",
            ContextExportService.render(snapshot).text,
        )
        self.assertEqual(snapshot.persistent_revision, before.state_revision)
        self.assertEqual((await second_manager.get_state(self.key)).messages, ())
        self.assertFalse(second_persistence.is_loaded(self.key))
        self.assertEqual(before, after)

    async def test_missing_persistent_context_returns_none_without_loading_or_creating(self) -> None:
        manager = ContextManager(max_messages=20)
        persistence = ContextPersistenceService(manager, _settings(self.path), self.repository)
        service = ContextExportService(
            AdminContextInspectionService(
                manager, ConservativeTokenEstimator(), persistence
            )
        )

        snapshot = await service.snapshot(self.key, guild_id=1, channel_id=10)

        self.assertIsNone(snapshot)
        self.assertFalse(persistence.is_loaded(self.key))
        metadata = await self.repository.get_metadata(
            PersistentContextKey.from_conversation_key(self.key)
        )
        self.assertFalse(metadata.exists)


if __name__ == "__main__":
    unittest.main()
