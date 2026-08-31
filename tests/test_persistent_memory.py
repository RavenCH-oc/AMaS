"""Local-only tests for optional durable formal text conversation memory."""

import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from services.config_loader import MemoryPersistenceSettings
from services.config_loader import ContextSettings
from services.chat_service import ChatRequest, ChatService, ChatServiceError
from services.context_key_factory import ContextKeyFactory
from services.context_manager import ContextManager, ConversationKey
from services.context_scope import ContextScope
from services.conversation_formatter import ConversationFormatter
from services.conversation_summary import ConversationSummary
from services.discord_identity import DiscordUserIdentity
from services.llm.base import ConversationMessage
from services.memory.context_key import PersistentContextKey, PersistentContextKeyError
from services.memory.persistence_service import (
    ContextMemoryClearError,
    ContextMemoryLoadError,
    ContextPersistenceService,
)
from services.memory.sqlite_memory_repository import (
    MemoryRepositoryError,
    SQLiteMemoryRepository,
)
from services.prompt_budget import PromptBudgetManager


class _PromptBuilder:
    def build_system_prompt(self, summary: object = None, *, includes_images: bool = False) -> str:
        return "system"


class _Estimator:
    def estimate_text(self, text: str) -> int:
        return len(text)

    def estimate_messages(self, messages: object) -> int:
        return sum(len(message.content) + 1 for message in messages)


class _RecordingProvider:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[dict[str, object]] = []

    async def generate(self, **kwargs: object) -> str:
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("provider failed")
        return "durable answer"


def _settings(*, enabled: bool = True, path: Path | None = None) -> MemoryPersistenceSettings:
    return MemoryPersistenceSettings(
        enabled=enabled,
        database_path=path or Path("unused-memory.sqlite3"),
        retention_days=90,
        max_recent_messages_per_context=40,
        cleanup_on_startup=True,
        lazy_load=True,
    )


def _key(*, scope: ContextScope = ContextScope.CHANNEL) -> ConversationKey:
    if scope is ContextScope.GUILD:
        return ConversationKey(guild_id=1, channel_id=None, user_id=None, scope=scope)
    if scope is ContextScope.USER_CHANNEL:
        return ConversationKey(guild_id=1, channel_id=2, user_id=3, scope=scope)
    return ConversationKey(guild_id=1, channel_id=2, user_id=None, scope=scope)


def _messages() -> tuple[ConversationMessage, ...]:
    return (
        ConversationMessage(
            role="user",
            content="first question",
            author_id=3,
            author_display_name="ExampleUser",
            source_message_id=55,
            created_at_utc=datetime(2026, 8, 1, tzinfo=UTC),
        ),
        ConversationMessage(
            role="assistant",
            content="first answer",
            created_at_utc=datetime(2026, 8, 1, 0, 0, 1, tzinfo=UTC),
        ),
    )


class PersistentContextKeyTests(unittest.TestCase):
    def test_keys_are_versioned_deterministic_and_parse_for_all_scopes(self) -> None:
        for scope in ContextScope:
            original = PersistentContextKey.from_conversation_key(_key(scope=scope))
            self.assertTrue(original.storage_key.startswith("v1:"))
            self.assertEqual(PersistentContextKey.parse(original.storage_key), original)
            self.assertEqual(original.to_conversation_key(), _key(scope=scope))

        dm = PersistentContextKey.from_conversation_key(
            ConversationKey(
                guild_id=None,
                channel_id=20,
                user_id=30,
                scope=ContextScope.USER_CHANNEL,
            )
        )
        self.assertIn(":dm:", dm.storage_key)
        self.assertEqual(PersistentContextKey.parse(dm.storage_key), dm)
        with self.assertRaises(PersistentContextKeyError):
            PersistentContextKey.parse("v0:channel:g1:c2")


class SQLiteMemoryRepositoryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.path = Path(self._temporary_directory.name) / "nested" / "memory.sqlite3"
        self.repository = SQLiteMemoryRepository(self.path)
        await self.repository.initialize()

    async def asyncTearDown(self) -> None:
        await self.repository.aclose()
        self._temporary_directory.cleanup()

    async def test_schema_wal_and_text_only_state_round_trip(self) -> None:
        key = PersistentContextKey.from_conversation_key(_key())
        from services.memory.models import PersistedConversationState

        state = PersistedConversationState(
            context_key=key,
            messages=_messages(),
            summary=ConversationSummary("earlier topic", 2, 1),
            state_revision=0,
            summarized_through_sequence=2,
            loaded_at_utc=datetime.now(tz=UTC),
        )
        write = await self.repository.save_state(
            state, expected_revision=0, max_recent_messages=40
        )
        self.assertTrue(write.written)
        self.assertTrue(self.path.exists())
        self.assertEqual(await self.repository.schema_version(), 1)
        self.assertEqual(await self.repository.journal_mode(), "wal")

        await self.repository.aclose()
        reopened = SQLiteMemoryRepository(self.path)
        restored = await reopened.load_state(key)
        assert restored is not None
        self.assertEqual(restored.messages, _messages())
        self.assertEqual(restored.summary, ConversationSummary("earlier topic", 2, 1))
        await reopened.aclose()

    async def test_revision_conflict_does_not_overwrite_existing_state(self) -> None:
        from services.memory.models import PersistedConversationState

        key = PersistentContextKey.from_conversation_key(_key())
        original = PersistedConversationState(
            key, _messages(), None, 0, 0, datetime.now(tz=UTC)
        )
        self.assertTrue(
            (
                await self.repository.save_state(
                    original, expected_revision=0, max_recent_messages=40
                )
            ).written
        )
        conflict = await self.repository.save_state(
            original, expected_revision=0, max_recent_messages=40
        )
        self.assertTrue(conflict.revision_conflict)
        restored = await self.repository.load_state(key)
        assert restored is not None
        self.assertEqual(restored.messages, _messages())

    async def test_cleanup_respects_excluded_loaded_key(self) -> None:
        from services.memory.models import PersistedConversationState

        key = PersistentContextKey.from_conversation_key(_key())
        state = PersistedConversationState(
            key, _messages(), None, 0, 0, datetime.now(tz=UTC)
        )
        await self.repository.save_state(state, expected_revision=0, max_recent_messages=40)
        self.assertEqual(
            await self.repository.cleanup_before(
                datetime.now(tz=UTC) + timedelta(days=1),
                exclude_storage_keys=(key.storage_key,),
            ),
            0,
        )
        self.assertTrue((await self.repository.get_metadata(key)).exists)

    async def test_inspection_snapshot_reads_all_durable_parts_in_one_transaction(self) -> None:
        from services.memory.models import PersistedConversationState

        key = PersistentContextKey.from_conversation_key(_key())
        summary = ConversationSummary("earlier topic", 2, 3)
        state = PersistedConversationState(
            key,
            _messages(),
            summary,
            0,
            2,
            datetime.now(tz=UTC),
        )
        write = await self.repository.save_state(
            state, expected_revision=0, max_recent_messages=40
        )
        before = await self.repository.get_metadata(key)
        trace: list[str] = []
        original_connect = self.repository._connect

        def traced_connect() -> object:
            connection = original_connect()
            connection.set_trace_callback(trace.append)
            return connection

        with patch.object(self.repository, "_connect", side_effect=traced_connect):
            snapshot = await self.repository.inspect_context(key)

        after = await self.repository.get_metadata(key)
        normalized = [statement.strip().upper() for statement in trace]
        begin_index = normalized.index("BEGIN")
        commit_index = normalized.index("COMMIT")
        context_select_index = next(
            index
            for index, statement in enumerate(normalized)
            if statement.startswith("SELECT * FROM CONVERSATION_CONTEXTS")
        )
        message_select_index = next(
            index
            for index, statement in enumerate(normalized)
            if statement.startswith("SELECT * FROM CONVERSATION_MESSAGES")
        )
        summary_select_index = next(
            index
            for index, statement in enumerate(normalized)
            if statement.startswith("SELECT * FROM CONVERSATION_SUMMARIES")
        )

        self.assertTrue(snapshot.exists)
        self.assertEqual(snapshot.state_revision, write.state_revision)
        self.assertEqual(snapshot.messages, _messages())
        self.assertEqual(snapshot.summary, summary)
        self.assertLess(begin_index, context_select_index)
        self.assertLess(context_select_index, message_select_index)
        self.assertLess(message_select_index, summary_select_index)
        self.assertLess(summary_select_index, commit_index)
        self.assertFalse(
            any(
                statement.startswith(("INSERT", "UPDATE", "DELETE", "BEGIN IMMEDIATE"))
                for statement in normalized
            )
        )
        self.assertEqual(before, after)

    async def test_mutation_snapshot_preserves_progress_without_touching_access_time(self) -> None:
        from services.memory.models import PersistedConversationState

        key = PersistentContextKey.from_conversation_key(_key())
        summary = ConversationSummary("earlier topic", 2, 3)
        state = PersistedConversationState(
            key,
            _messages(),
            summary,
            0,
            2,
            datetime.now(tz=UTC),
        )
        write = await self.repository.save_state(
            state, expected_revision=0, max_recent_messages=40
        )
        before = await self.repository.get_metadata(key)
        trace: list[str] = []
        original_connect = self.repository._connect

        def traced_connect() -> object:
            connection = original_connect()
            connection.set_trace_callback(trace.append)
            return connection

        with patch.object(self.repository, "_connect", side_effect=traced_connect):
            snapshot = await self.repository.load_state_for_mutation(key)

        after = await self.repository.get_metadata(key)
        normalized = [statement.strip().upper() for statement in trace]
        self.assertTrue(snapshot.exists)
        self.assertEqual(snapshot.state_revision, write.state_revision)
        self.assertEqual(snapshot.summarized_through_sequence, 2)
        self.assertEqual(snapshot.messages, _messages())
        self.assertEqual(snapshot.summary, summary)
        self.assertNotIn("earlier topic", repr(snapshot))
        self.assertIn("BEGIN", normalized)
        self.assertIn("COMMIT", normalized)
        self.assertFalse(any(statement.startswith("UPDATE") for statement in normalized))
        self.assertEqual(before, after)


class ContextPersistenceServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.path = Path(self._temporary_directory.name) / "memory.sqlite3"
        self.repository = SQLiteMemoryRepository(self.path)
        await self.repository.initialize()

    async def asyncTearDown(self) -> None:
        await self.repository.aclose()
        self._temporary_directory.cleanup()

    async def test_disabled_memory_does_not_create_or_open_a_database(self) -> None:
        path = Path(self._temporary_directory.name) / "disabled.sqlite3"
        manager = ContextManager(max_messages=12)
        service = ContextPersistenceService(manager, _settings(enabled=False, path=path))
        async with manager.request_scope(_key()):
            await service.ensure_loaded(_key())
            self.assertTrue(await service.persist_snapshot(_key()))
        self.assertFalse(path.exists())

    async def test_lazy_load_happens_once_and_restores_only_its_own_key(self) -> None:
        first_manager = ContextManager(max_messages=12)
        first = ContextPersistenceService(
            first_manager, _settings(path=self.path), self.repository
        )
        async with first_manager.request_scope(_key()):
            await first.ensure_loaded(_key())
            await first_manager.append_exchange(_key(), *_messages())
            self.assertTrue(await first.persist_snapshot(_key()))

        second_manager = ContextManager(max_messages=12)
        second = ContextPersistenceService(
            second_manager, _settings(path=self.path), self.repository
        )
        other_key = ConversationKey(
            guild_id=1, channel_id=2, user_id=99, scope=ContextScope.USER_CHANNEL
        )
        async with second_manager.request_scope(_key()):
            await second.ensure_loaded(_key())
            await second.ensure_loaded(_key())
        self.assertEqual(await second_manager.get_messages(_key()), _messages())
        self.assertEqual(await second_manager.get_messages(other_key), ())

    async def test_clear_deletes_database_before_changing_ram(self) -> None:
        manager = ContextManager(max_messages=12)
        service = ContextPersistenceService(manager, _settings(path=self.path), self.repository)
        async with manager.request_scope(_key()):
            await service.ensure_loaded(_key())
            await manager.append_exchange(_key(), *_messages())
            await service.persist_snapshot(_key())
            await service.clear(_key())
        self.assertEqual(await manager.get_messages(_key()), ())
        self.assertFalse((await self.repository.get_metadata(
            PersistentContextKey.from_conversation_key(_key())
        )).exists)

    async def test_successful_chat_persists_formal_exchange_and_failure_adds_nothing(self) -> None:
        context_settings = ContextSettings(
            max_messages=12,
            max_prompt_tokens=1000,
            reserved_output_tokens=100,
            max_user_input_tokens=400,
            summary_trigger_tokens=500,
            summary_target_tokens=100,
            summary_min_messages=6,
            scope=ContextScope.CHANNEL,
        )
        manager = ContextManager(max_messages=12)
        persistence = ContextPersistenceService(
            manager, _settings(path=self.path), self.repository
        )
        provider = _RecordingProvider()
        service = ChatService(
            provider,
            _PromptBuilder(),
            manager,
            PromptBudgetManager(context_settings, _Estimator()),
            None,
            ContextKeyFactory(ContextScope.CHANNEL),
            ConversationFormatter(),
            context_persistence=persistence,
        )
        identity = DiscordUserIdentity(3, "ExampleUser", "<@3>")
        key = service.context_key_factory.create(
            guild_id=1, channel_id=2, identity=identity
        )
        await service.chat(ChatRequest(key, identity, "remember this", source_message_id=7))
        persisted = await self.repository.load_state(
            PersistentContextKey.from_conversation_key(key)
        )
        assert persisted is not None
        self.assertEqual([item.content for item in persisted.messages], [
            "remember this", "durable answer"
        ])
        self.assertEqual(persisted.messages[0].source_message_id, 7)

        failing = ChatService(
            _RecordingProvider(fail=True),
            _PromptBuilder(),
            manager,
            PromptBudgetManager(context_settings, _Estimator()),
            None,
            ContextKeyFactory(ContextScope.CHANNEL),
            ConversationFormatter(),
            context_persistence=persistence,
        )
        with self.assertRaises(ChatServiceError):
            await failing.chat(ChatRequest(key, identity, "must not persist"))
        persisted_after_failure = await self.repository.load_state(
            PersistentContextKey.from_conversation_key(key)
        )
        assert persisted_after_failure is not None
        self.assertEqual(
            [item.content for item in persisted_after_failure.messages],
            ["remember this", "durable answer"],
        )

    async def test_load_failure_leaves_ram_unchanged_and_clear_failure_preserves_ram(self) -> None:
        class FailingRepository:
            async def load_state(self, key: object) -> object:
                raise MemoryRepositoryError("load failed")

            async def delete_context(self, key: object) -> bool:
                raise MemoryRepositoryError("delete failed")

        manager = ContextManager(max_messages=12)
        service = ContextPersistenceService(
            manager, _settings(), FailingRepository()  # type: ignore[arg-type]
        )
        async with manager.request_scope(_key()):
            with self.assertRaises(ContextMemoryLoadError):
                await service.ensure_loaded(_key())
        self.assertEqual(await manager.get_messages(_key()), ())

        manager = ContextManager(max_messages=12)
        await manager.append_exchange(_key(), *_messages())
        service = ContextPersistenceService(
            manager, _settings(), FailingRepository()  # type: ignore[arg-type]
        )
        async with manager.request_scope(_key()):
            with self.assertRaises(ContextMemoryClearError):
                await service.clear(_key())
        self.assertEqual(await manager.get_messages(_key()), _messages())
