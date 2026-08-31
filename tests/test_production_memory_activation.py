"""End-to-end contracts for the enabled production durable-memory setting."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import tempfile
import unittest

import pytest

from services.config_loader import load_bot_settings
from services.context_manager import ContextManager, ConversationKey
from services.context_scope import ContextScope
from services.conversation_summary import ConversationSummary
from services.llm.base import ConversationMessage
from services.memory.context_key import PersistentContextKey
from services.memory.persistence_service import ContextPersistenceService
from services.memory.sqlite_memory_repository import SQLiteMemoryRepository
from services.startup.startup_validator import StartupValidator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_CONFIG = PROJECT_ROOT / "deploy" / "production" / "bot_config.json"


pytestmark = pytest.mark.skipif(
    os.environ.get("AMAS_UPDATE_VALIDATION") == "1",
    reason="Candidate validation copies runtime inputs, not deployment artifacts.",
)


def _messages() -> tuple[ConversationMessage, ...]:
    return (
        ConversationMessage(
            role="user",
            content="remember this formal message",
            author_id=300,
            author_display_name="Member",
            source_message_id=400,
            created_at_utc=datetime(2026, 8, 7, tzinfo=UTC),
        ),
        ConversationMessage(
            role="assistant",
            content="durable formal response",
            created_at_utc=datetime(2026, 8, 7, 0, 0, 1, tzinfo=UTC),
        ),
    )


class ProductionMemoryActivationTests(unittest.IsolatedAsyncioTestCase):
    async def test_production_style_startup_validation_initializes_a_fresh_memory_database(self) -> None:
        runtime_settings = load_bot_settings(PROJECT_ROOT / "config" / "bot_config.json")
        self.assertTrue(runtime_settings.memory.persistence.enabled)
        self.assertEqual(
            runtime_settings.memory.persistence.database_path,
            PROJECT_ROOT / "data" / "memory.sqlite3",
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw = json.loads(PRODUCTION_CONFIG.read_text(encoding="utf-8"))
            raw["usage"]["database_path"] = str(root / "data" / "usage.sqlite3")
            raw["persona"]["resonance_persistence"]["database_path"] = str(
                root / "data" / "persona.sqlite3"
            )
            raw["memory"]["persistence"]["database_path"] = str(
                root / "data" / "memory.sqlite3"
            )
            config_path = root / "bot_config.json"
            config_path.write_text(json.dumps(raw), encoding="utf-8")

            settings = await StartupValidator(
                config_path=config_path,
                environment={
                    "DISCORD_TOKEN": "test-token",
                    "DEEPSEEK_API_KEY": "test-key",
                    "DASHSCOPE_API_KEY": "test-key",
                    "QWEN_BASE_URL": "https://qwen.example.invalid/v1",
                    "BRAVE_SEARCH_API_KEY": "test-key",
                },
            ).validate()

            self.assertTrue(settings.memory.persistence.enabled)
            self.assertEqual(settings.memory.persistence.database_path, root / "data" / "memory.sqlite3")
            repository = SQLiteMemoryRepository(settings.memory.persistence.database_path)
            self.assertTrue(settings.memory.persistence.database_path.is_file())
            self.assertEqual(await repository.schema_version(), 1)
            await repository.aclose()

    async def test_enabled_template_creates_restores_isolates_and_clears_channel_memory(self) -> None:
        settings = load_bot_settings(PRODUCTION_CONFIG)
        self.assertTrue(settings.memory.persistence.enabled)
        self.assertEqual(settings.context.scope, ContextScope.CHANNEL)

        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "linux-like-data" / "memory.sqlite3"
            persistence_settings = replace(
                settings.memory.persistence,
                database_path=database_path,
            )
            first_repository = SQLiteMemoryRepository(database_path)
            await first_repository.initialize()
            self.assertTrue(database_path.is_file())
            self.assertEqual(await first_repository.schema_version(), 1)
            self.assertEqual(await first_repository.journal_mode(), "wal")

            channel_a = ConversationKey(
                guild_id=10,
                channel_id=20,
                user_id=None,
                scope=ContextScope.CHANNEL,
            )
            channel_b = ConversationKey(
                guild_id=10,
                channel_id=21,
                user_id=None,
                scope=ContextScope.CHANNEL,
            )
            first_manager = ContextManager(max_messages=settings.context.max_messages)
            first_persistence = ContextPersistenceService(
                first_manager,
                persistence_settings,
                first_repository,
            )
            summary = ConversationSummary("durable summary", 2, 1)
            async with first_manager.request_scope(channel_a):
                await first_persistence.ensure_loaded(channel_a)
                await first_manager.replace_state(
                    channel_a,
                    messages=_messages(),
                    summary=summary,
                )
                self.assertTrue(
                    await first_persistence.persist_snapshot(
                        channel_a,
                        summarized_message_count=2,
                    )
                )
            await first_repository.aclose()

            second_repository = SQLiteMemoryRepository(database_path)
            await second_repository.initialize()
            second_manager = ContextManager(max_messages=settings.context.max_messages)
            second_persistence = ContextPersistenceService(
                second_manager,
                persistence_settings,
                second_repository,
            )
            async with second_manager.request_scope(channel_a):
                await second_persistence.ensure_loaded(channel_a)
            async with second_manager.request_scope(channel_b):
                await second_persistence.ensure_loaded(channel_b)
            self.assertEqual(await second_manager.get_messages(channel_a), _messages())
            self.assertEqual(await second_manager.get_summary(channel_a), summary)
            self.assertEqual(await second_manager.get_messages(channel_b), ())
            self.assertIsNone(await second_manager.get_summary(channel_b))

            async with second_manager.request_scope(channel_a):
                await second_persistence.clear(channel_a)
            self.assertFalse(
                (
                    await second_repository.get_metadata(
                        PersistentContextKey.from_conversation_key(channel_a)
                    )
                ).exists
            )
            await second_repository.aclose()

            restarted_repository = SQLiteMemoryRepository(database_path)
            await restarted_repository.initialize()
            restarted_manager = ContextManager(max_messages=settings.context.max_messages)
            restarted_persistence = ContextPersistenceService(
                restarted_manager,
                persistence_settings,
                restarted_repository,
            )
            async with restarted_manager.request_scope(channel_a):
                await restarted_persistence.ensure_loaded(channel_a)
            self.assertEqual(await restarted_manager.get_messages(channel_a), ())
            self.assertIsNone(await restarted_manager.get_summary(channel_a))
            await restarted_repository.aclose()
