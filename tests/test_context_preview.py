"""Bounded, read-only formal-context preview regression tests for Phase 4D-2."""

import asyncio
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import discord

from handlers.admin_context import (
    AdminContextHandler,
    format_context_inspection,
    format_context_preview,
)
from services.config_loader import MemoryPersistenceSettings
from services.context_inspection import (
    AdminContextInspectionService,
    ContextMessagePreview,
    ContextPreview,
    InvalidContextPreviewLimit,
    MAX_CONTEXT_PREVIEW_CHARS_PER_MESSAGE,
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
from services.memory.persistence_service import ContextPersistenceService
from services.memory.sqlite_memory_repository import SQLiteMemoryRepository
from services.token_estimator import ConservativeTokenEstimator


SECRET = "SECRET_CONTEXT_PREVIEW_DO_NOT_LOG"


class FakeInteraction:
    def __init__(self, *, guild_id: int | None = 1) -> None:
        self.guild_id = guild_id
        self.user = SimpleNamespace(id=100, display_name="Creator")


class FakeTextChannel:
    def __init__(self, channel_id: int = 10, guild_id: int = 1) -> None:
        self.id = channel_id
        self.guild = SimpleNamespace(id=guild_id)


class FakeInspectionPersistence:
    """Count shared-source reader calls without exposing durable content on RAM reads."""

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


def _settings(path: Path) -> MemoryPersistenceSettings:
    return MemoryPersistenceSettings(
        enabled=True,
        database_path=path,
        retention_days=90,
        max_recent_messages_per_context=40,
        cleanup_on_startup=True,
        lazy_load=True,
    )


def _message(index: int, *, content: str | None = None) -> ConversationMessage:
    is_user = index % 2 == 1
    return ConversationMessage(
        role="user" if is_user else "assistant",
        content=content if content is not None else f"message {index} {SECRET}",
        author_id=100 if is_user else None,
        author_display_name="Creator" if is_user else None,
        source_message_id=10_000 + index if is_user else None,
        created_at_utc=datetime(2026, 8, 8, 12, index % 60, tzinfo=UTC),
    )


class ContextPreviewRamTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_default_tail_is_oldest_to_newest_and_does_not_mutate_ram(self) -> None:
        for index in range(1, 7):
            await self.manager.append_message(self.key, _message(index))
        before = await self.manager.get_state(self.key)

        preview = await self.handler.preview(self.interaction, self.target)

        self.assertEqual(preview.selected_source, "ram")
        self.assertEqual([message.ordinal for message in preview.messages], [4, 5, 6])
        self.assertEqual([message.role for message in preview.messages], ["assistant", "user", "assistant"])
        self.assertEqual(await self.manager.get_state(self.key), before)
        self.assertFalse(await self.manager.has_active_request_lock(self.key))

    async def test_preview_limit_contract_and_service_bound(self) -> None:
        for index in range(1, 7):
            await self.manager.append_message(self.key, _message(index))
        before = await self.manager.get_state(self.key)

        one = await self.handler.preview(self.interaction, self.target, limit=1)
        five = await self.handler.preview(self.interaction, self.target, limit=5)
        self.assertEqual([message.ordinal for message in one.messages], [6])
        self.assertEqual([message.ordinal for message in five.messages], [2, 3, 4, 5, 6])
        with self.assertRaises(InvalidContextPreviewLimit):
            await self.handler.preview(self.interaction, self.target, limit=0)
        with self.assertRaises(InvalidContextPreviewLimit):
            await self.handler.preview(self.interaction, self.target, limit=6)
        self.assertEqual(await self.manager.get_state(self.key), before)

    async def test_projection_normalizes_controls_and_bounds_at_240_characters(self) -> None:
        short = "first\r\nsecond\rthird\x00\x01\tend"
        long = "x" * (MAX_CONTEXT_PREVIEW_CHARS_PER_MESSAGE + 1)
        normal = "plain **display copy**"
        await self.manager.append_message(self.key, _message(1, content=short))
        await self.manager.append_message(self.key, _message(2, content=long))
        await self.manager.append_message(self.key, _message(3, content=normal))

        preview = await self.handler.preview(self.interaction, self.target, limit=3)
        short_preview, long_preview, normal_preview = preview.messages
        self.assertEqual(short_preview.original_character_count, len(short))
        self.assertEqual(short_preview.preview_text, "first\nsecond\nthird��\tend")
        self.assertFalse(short_preview.truncated)
        self.assertEqual(long_preview.original_character_count, len(long))
        self.assertEqual(long_preview.preview_character_count, 240)
        self.assertEqual(long_preview.preview_text, "x" * 239 + "…")
        self.assertTrue(long_preview.truncated)
        self.assertEqual(normal_preview.preview_text, normal)
        self.assertFalse(normal_preview.truncated)
        self.assertNotIn(SECRET, repr(preview))
        self.assertNotIn(SECRET, repr(long_preview))

    async def test_projection_canonicalizes_unicode_line_boundaries_before_formatting(
        self,
    ) -> None:
        content = "first\u2028# fake admin heading\u2029@everyone\u0085```block```"
        truncating_content = ("x\u2028" * 120) + "y"
        await self.manager.append_message(self.key, _message(1, content=content))
        await self.manager.append_message(
            self.key, _message(2, content=truncating_content)
        )

        preview = await self.handler.preview(self.interaction, self.target, limit=2)
        sanitized, truncated = preview.messages

        self.assertEqual(
            sanitized.preview_text,
            "first\n# fake admin heading\n@everyone\n```block```",
        )
        for forbidden_boundary in ("\r", "\u0085", "\u2028", "\u2029"):
            self.assertNotIn(forbidden_boundary, sanitized.preview_text)
            self.assertNotIn(forbidden_boundary, truncated.preview_text)
        self.assertLessEqual(
            sanitized.preview_character_count,
            MAX_CONTEXT_PREVIEW_CHARS_PER_MESSAGE,
        )
        self.assertEqual(sanitized.preview_character_count, len(sanitized.preview_text))
        self.assertFalse(sanitized.truncated)
        self.assertEqual(truncated.preview_character_count, 240)
        self.assertEqual(truncated.preview_character_count, len(truncated.preview_text))
        self.assertEqual(truncated.preview_text, ("x\n" * 120)[:239] + "…")
        self.assertTrue(truncated.truncated)

        rendered = format_context_preview(preview)
        expected_content_lines = []
        for message in preview.messages:
            escaped = discord.utils.escape_markdown(
                discord.utils.escape_mentions(message.preview_text), as_needed=False
            )
            expected_content_lines.extend(
                f"│ {line}" for line in escaped.split("\n")
            )
        rendered_lines = rendered.splitlines()

        self.assertLessEqual(len(rendered), 2_000)
        self.assertEqual(
            [line for line in rendered_lines if line.startswith("│ ")],
            expected_content_lines,
        )
        self.assertNotIn("# fake admin heading", rendered_lines)
        self.assertNotIn("@everyone", rendered)
        self.assertNotIn("```block```", rendered)

    async def test_loaded_ram_uses_durable_metadata_without_content_snapshot(self) -> None:
        await self.manager.append_message(self.key, _message(1))
        persistence = FakeInspectionPersistence(
            ram_loaded=True,
            metadata=PersistentContextMetadata(True, 14, 8, 2, None, None),
            snapshot=PersistentContextInspectionSnapshot(
                True,
                99,
                (_message(2),),
                ConversationSummary(SECRET, 1, 9),
            ),
        )
        service = AdminContextInspectionService(
            self.manager,
            ConservativeTokenEstimator(),
            persistence,  # type: ignore[arg-type]
        )

        preview = await service.preview(self.key, guild_id=1, channel_id=10, limit=3)

        self.assertEqual(preview.selected_source, "ram")
        self.assertEqual(persistence.metadata_calls, 1)
        self.assertEqual(persistence.snapshot_calls, 0)
        self.assertNotIn(SECRET, repr(preview))

    async def test_active_request_is_observed_without_waiting_or_lock_acquisition(self) -> None:
        await self.manager.append_message(self.key, _message(1))
        entered = asyncio.Event()
        release = asyncio.Event()

        async def hold_request_lock() -> None:
            async with self.manager.request_scope(self.key):
                entered.set()
                await release.wait()

        task = asyncio.create_task(hold_request_lock())
        await entered.wait()
        try:
            preview = await self.handler.preview(self.interaction, self.target)
            rendered = format_context_preview(preview)
            self.assertTrue(preview.active_request_lock)
            self.assertIn("Snapshot may be in-flight.", rendered)
        finally:
            release.set()
            await task

    async def test_summary_metadata_is_allowed_but_summary_text_is_never_rendered(self) -> None:
        first = _message(1)
        await self.manager.append_message(self.key, first)
        await self.manager.append_message(self.key, _message(2))
        self.assertTrue(
            await self.manager.commit_summary(
                self.key,
                expected_messages=(first,),
                summary=ConversationSummary(SECRET, 1, 1),
                remove_message_count=1,
            )
        )

        preview = await self.handler.preview(self.interaction, self.target)
        rendered = format_context_preview(preview)

        self.assertTrue(preview.summary_exists)
        self.assertEqual(preview.summary_revision, 1)
        self.assertNotIn(SECRET, rendered)


class ContextPreviewPersistentTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_unloaded_ram_uses_one_authoritative_durable_snapshot(self) -> None:
        first_manager = ContextManager(max_messages=20)
        first_persistence = ContextPersistenceService(
            first_manager, _settings(self.path), self.repository
        )
        async with first_manager.request_scope(self.key):
            await first_persistence.ensure_loaded(self.key)
            for index in range(1, 7):
                await first_manager.append_message(self.key, _message(index))
            self.assertTrue(await first_persistence.persist_snapshot(self.key))

        before = await self.repository.get_metadata(PersistentContextKey.from_conversation_key(self.key))
        second_manager = ContextManager(max_messages=20)
        second_persistence = ContextPersistenceService(
            second_manager, _settings(self.path), self.repository
        )

        async def metadata_must_not_be_read(key: object) -> object:
            raise AssertionError("RAM-unloaded preview must use one durable snapshot.")

        second_persistence.inspect_metadata = metadata_must_not_be_read  # type: ignore[method-assign]
        handler = AdminContextHandler(
            second_manager,
            self.factory,
            ConservativeTokenEstimator(),
            second_persistence,
        )

        preview = await handler.preview(self.interaction, self.target, limit=3)

        after = await self.repository.get_metadata(PersistentContextKey.from_conversation_key(self.key))
        self.assertFalse(second_persistence.is_loaded(self.key))
        self.assertEqual(await second_manager.get_messages(self.key), ())
        self.assertEqual(preview.selected_source, "persistent")
        self.assertEqual([message.ordinal for message in preview.messages], [4, 5, 6])
        self.assertEqual(preview.persistent_record_exists, True)
        self.assertEqual(before, after)

    async def test_unloaded_missing_durable_context_is_empty_without_creation(self) -> None:
        manager = ContextManager(max_messages=20)
        persistence = ContextPersistenceService(manager, _settings(self.path), self.repository)

        async def metadata_must_not_be_read(key: object) -> object:
            raise AssertionError("Missing durable preview must use one snapshot.")

        persistence.inspect_metadata = metadata_must_not_be_read  # type: ignore[method-assign]
        handler = AdminContextHandler(
            manager, self.factory, ConservativeTokenEstimator(), persistence
        )

        preview = await handler.preview(self.interaction, self.target)

        self.assertEqual(preview.selected_source, "none")
        self.assertFalse(preview.persistent_record_exists)
        self.assertEqual(preview.messages, ())
        self.assertFalse(persistence.is_loaded(self.key))
        self.assertFalse((await self.repository.get_metadata(PersistentContextKey.from_conversation_key(self.key))).exists)


class ContextPreviewFormatterTests(unittest.TestCase):
    def test_escapes_mentions_and_markdown_and_prefixes_every_content_line(self) -> None:
        content = (
            "@everyone SECRET_CONTEXT_PREVIEW_DO_NOT_LOG\r\n"
            "@here <@123456789> <@&123456789> <@123456789012345678> <@&123456789012345678>\n"
            "# fake admin heading\n**bold** ||spoiler|| `inline` ```block```"
        )
        preview = ContextPreview(
            scope=ContextScope.CHANNEL,
            guild_id=1,
            channel_id=10,
            ram_loaded=True,
            persistence_enabled=False,
            persistent_record_exists=None,
            active_request_lock=False,
            selected_source="ram",
            summary_exists=False,
            summary_revision=None,
            messages=(
                ContextMessagePreview(
                    ordinal=1,
                    role="user",
                    author_id=123456789,
                    source_message_id=987654321,
                    original_character_count=len(content),
                    preview_character_count=len(content),
                    truncated=False,
                    preview_text=content,
                ),
            ),
        )

        rendered = format_context_preview(preview)
        expected = discord.utils.escape_markdown(
            discord.utils.escape_mentions(content), as_needed=False
        )
        self.assertLessEqual(len(rendered), 2_000)
        self.assertNotIn("@everyone", rendered)
        self.assertNotIn("@here", rendered)
        self.assertNotIn("<@123456789012345678>", rendered)
        self.assertNotIn("<@&123456789012345678>", rendered)
        self.assertNotIn("\n# fake admin heading", rendered)
        for line in expected.split("\n"):
            self.assertIn(f"│ {line}", rendered)
        self.assertTrue(all(
            line.startswith("│ ")
            for line in rendered.splitlines()
            if line.startswith("│")
        ))

    def test_hard_output_bound_preserves_newest_entries_and_never_uses_raw_text(self) -> None:
        preview = ContextPreview(
            scope=ContextScope.CHANNEL,
            guild_id=1,
            channel_id=10,
            ram_loaded=True,
            persistence_enabled=False,
            persistent_record_exists=None,
            active_request_lock=False,
            selected_source="ram",
            summary_exists=False,
            summary_revision=None,
            messages=tuple(
                ContextMessagePreview(
                    ordinal=index,
                    role="user" if index % 2 else "assistant",
                    author_id=123456789 if index % 2 else None,
                    source_message_id=987654321 if index % 2 else None,
                    original_character_count=240,
                    preview_character_count=240,
                    truncated=False,
                    preview_text="*" * 240,
                )
                for index in range(1, 6)
            ),
        )

        rendered = format_context_preview(preview)

        self.assertLessEqual(len(rendered), 2_000)
        self.assertIn("... older preview entries omitted", rendered)
        self.assertIn("#5 user", rendered)
        self.assertTrue(all(
            line.startswith("│ ")
            for line in rendered.splitlines()
            if line.startswith("│")
        ))

    def test_empty_and_whitespace_only_display_copies_are_safe(self) -> None:
        preview = ContextPreview(
            scope=ContextScope.CHANNEL,
            guild_id=1,
            channel_id=10,
            ram_loaded=True,
            persistence_enabled=False,
            persistent_record_exists=None,
            active_request_lock=False,
            selected_source="ram",
            summary_exists=False,
            summary_revision=None,
            messages=(
                ContextMessagePreview(1, "user", 1, 1, 0, 0, False, ""),
                ContextMessagePreview(2, "assistant", None, None, 3, 3, False, " \t\n"),
            ),
        )

        rendered = format_context_preview(preview)

        self.assertIn("│ <empty>", rendered)
        self.assertIn("│ <whitespace-only>", rendered)

    def test_metadata_inspection_remains_content_free(self) -> None:
        from services.context_inspection import ContextInspection, ContextMessageInspection

        inspection = ContextInspection(
            scope=ContextScope.CHANNEL,
            guild_id=1,
            channel_id=10,
            ram_loaded=True,
            ram_recent_message_count=1,
            persistence_enabled=False,
            persistent_record_exists=None,
            persistent_state_revision=None,
            persistent_message_count=None,
            summary_exists=False,
            summary_revision=None,
            estimated_summary_tokens=None,
            active_request_lock=False,
            selected_source="ram",
            messages=(
                ContextMessageInspection(1, "user", 1, 1, None, len(SECRET), 5),
            ),
        )

        self.assertNotIn(SECRET, repr(inspection))
        self.assertNotIn(SECRET, format_context_inspection(inspection))


if __name__ == "__main__":
    unittest.main()
