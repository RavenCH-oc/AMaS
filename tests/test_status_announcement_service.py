"""Offline create/update/failure contracts for status announcement publishing."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import discord

from services.public_status.announcement_service import (
    StatusAnnouncementService,
    StatusPublishOutcome,
)
from services.public_status.announcement_state import (
    FileStatusAnnouncementStateRepository,
    StatusAnnouncementState,
)
from services.public_status.models import Availability, PublicStatusSnapshot
from services.public_status.renderer import PublicStatusRenderer


class _StaticProjection:
    def __init__(self, snapshot: PublicStatusSnapshot) -> None:
        self.snapshot = snapshot
        self.calls = 0

    async def project(self) -> PublicStatusSnapshot:
        self.calls += 1
        return self.snapshot


class _Message:
    def __init__(self, message_id: int, *, author_id: int = 77, editable: bool = True) -> None:
        self.id = message_id
        self.author = SimpleNamespace(id=author_id)
        self.editable = editable
        self.edits: list[str] = []
        self.edit_error: BaseException | None = None
        self.pin_calls = 0

    async def edit(self, *, content: str) -> None:
        if self.edit_error is not None:
            raise self.edit_error
        self.edits.append(content)

    async def pin(self) -> None:
        self.pin_calls += 1
        raise AssertionError("B1 must not pin status messages.")


class _Channel:
    def __init__(self, *, created: _Message | None = None, existing: _Message | None = None) -> None:
        self.created = created or _Message(900)
        self.existing = existing
        self.send_error: BaseException | None = None
        self.fetch_error: BaseException | None = None
        self.sent: list[str] = []
        self.fetch_requests: list[int] = []

    async def send(self, content: str) -> _Message:
        if self.send_error is not None:
            raise self.send_error
        self.sent.append(content)
        return self.created

    async def fetch_message(self, message_id: int) -> _Message:
        self.fetch_requests.append(message_id)
        if self.fetch_error is not None:
            raise self.fetch_error
        if self.existing is None:
            raise AssertionError("No stored message was configured for this test.")
        return self.existing


class _Response:
    def __init__(self, status: int, reason: str) -> None:
        self.status = status
        self.reason = reason


def _snapshot() -> PublicStatusSnapshot:
    return PublicStatusSnapshot(
        service=Availability.AVAILABLE,
        maintenance_active=False,
        conversation=Availability.AVAILABLE,
        natural_invocation=Availability.AVAILABLE,
        reply_to_bot=Availability.AVAILABLE,
        image_understanding=Availability.AVAILABLE,
        web_search=Availability.AVAILABLE,
        sourced_answers=Availability.AVAILABLE,
        durable_memory_enabled=True,
        quota_command=Availability.AVAILABLE,
        notes=(),
    )


class StatusAnnouncementServiceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.repository = FileStatusAnnouncementStateRepository(
            Path(self._temporary_directory.name) / "status_announcement_state.json"
        )
        self.projection = _StaticProjection(_snapshot())
        self.service = StatusAnnouncementService(
            self.projection, PublicStatusRenderer(), self.repository, bot_user_id=77
        )

    def tearDown(self) -> None:
        self._temporary_directory.cleanup()

    async def test_create_sends_once_then_persists_without_pinning(self) -> None:
        channel = _Channel(created=_Message(303))

        outcome = await self.service.publish(guild_id=101, channel_id=202, channel=channel)

        self.assertIs(outcome, StatusPublishOutcome.CREATED)
        self.assertEqual(len(channel.sent), 1)
        self.assertIn("AMaS Current Status", channel.sent[0])
        self.assertEqual(channel.created.pin_calls, 0)
        state = self.repository.load()
        assert state is not None
        self.assertEqual((state.guild_id, state.channel_id, state.message_id, state.revision), (101, 202, 303, 1))

    async def test_preview_is_read_only_and_does_not_change_private_state(self) -> None:
        state = StatusAnnouncementState(101, 202, 303, 1, datetime(2026, 9, 1, tzinfo=UTC))
        self.repository.save(state)
        before = self.repository.path.read_bytes()

        preview = await self.service.preview()

        self.assertIn("AMaS Current Status", preview)
        self.assertEqual(self.repository.path.read_bytes(), before)
        self.assertEqual(self.repository.load(), state)

    async def test_create_failure_does_not_write_or_replace_state(self) -> None:
        channel = _Channel()
        channel.send_error = discord.Forbidden(_Response(403, "forbidden"), "forbidden")

        outcome = await self.service.publish(guild_id=101, channel_id=202, channel=channel)

        self.assertIs(outcome, StatusPublishOutcome.FAILED)
        self.assertEqual(channel.sent, [])
        self.assertIsNone(self.repository.load())

    async def test_update_edits_only_stored_bot_message_then_advances_state(self) -> None:
        before = StatusAnnouncementState(101, 202, 303, 4, datetime(2026, 9, 1, tzinfo=UTC))
        self.repository.save(before)
        message = _Message(303, author_id=77)
        channel = _Channel(existing=message)

        outcome = await self.service.publish(guild_id=101, channel_id=202, channel=channel)

        self.assertIs(outcome, StatusPublishOutcome.UPDATED)
        self.assertEqual(channel.sent, [])
        self.assertEqual(channel.fetch_requests, [303])
        self.assertEqual(len(message.edits), 1)
        state = self.repository.load()
        assert state is not None
        self.assertEqual(state.message_id, 303)
        self.assertEqual(state.revision, 5)
        self.assertGreater(state.last_successful_update_at, before.last_successful_update_at)

    async def test_missing_stored_message_creates_one_replacement_after_not_found(self) -> None:
        self.repository.save(StatusAnnouncementState(101, 202, 303, 4, datetime(2026, 9, 1, tzinfo=UTC)))
        channel = _Channel(created=_Message(404))
        channel.fetch_error = discord.NotFound(_Response(404, "missing"), "missing")

        outcome = await self.service.publish(guild_id=101, channel_id=202, channel=channel)

        self.assertIs(outcome, StatusPublishOutcome.REPLACED)
        self.assertEqual(channel.fetch_requests, [303])
        self.assertEqual(len(channel.sent), 1)
        state = self.repository.load()
        assert state is not None
        self.assertEqual((state.message_id, state.revision), (404, 5))

    async def test_forbidden_or_edit_failure_preserves_state_without_duplicate(self) -> None:
        before = StatusAnnouncementState(101, 202, 303, 4, datetime(2026, 9, 1, tzinfo=UTC))
        self.repository.save(before)
        forbidden = _Channel()
        forbidden.fetch_error = discord.Forbidden(_Response(403, "forbidden"), "forbidden")

        self.assertIs(
            await self.service.publish(guild_id=101, channel_id=202, channel=forbidden),
            StatusPublishOutcome.FAILED,
        )
        self.assertEqual(forbidden.sent, [])
        self.assertEqual(self.repository.load(), before)

        message = _Message(303, author_id=77)
        message.edit_error = discord.Forbidden(_Response(403, "forbidden"), "forbidden")
        edit_failure = _Channel(existing=message)
        self.assertIs(
            await self.service.publish(guild_id=101, channel_id=202, channel=edit_failure),
            StatusPublishOutcome.FAILED,
        )
        self.assertEqual(edit_failure.sent, [])
        self.assertEqual(self.repository.load(), before)

    async def test_cross_scope_malformed_and_non_bot_message_fail_without_disclosure(self) -> None:
        self.repository.save(StatusAnnouncementState(999, 888, 303, 1, datetime(2026, 9, 1, tzinfo=UTC)))
        cross_scope = _Channel(existing=_Message(303))

        outcome = await self.service.publish(guild_id=101, channel_id=202, channel=cross_scope)

        self.assertIs(outcome, StatusPublishOutcome.CROSS_SCOPE)
        self.assertEqual(cross_scope.fetch_requests, [])
        self.assertEqual(cross_scope.sent, [])
        self.assertNotIn("303", outcome.value)

        malformed_path = self.repository.path
        malformed_path.write_text("{ malformed", encoding="utf-8")
        malformed = _Channel()
        self.assertIs(
            await self.service.publish(guild_id=101, channel_id=202, channel=malformed),
            StatusPublishOutcome.FAILED,
        )
        self.assertEqual(malformed.sent, [])

        self.repository = FileStatusAnnouncementStateRepository(malformed_path)
        self.repository.save(StatusAnnouncementState(101, 202, 303, 1, datetime(2026, 9, 1, tzinfo=UTC)))
        self.service = StatusAnnouncementService(
            self.projection, PublicStatusRenderer(), self.repository, bot_user_id=77
        )
        not_bot = _Channel(existing=_Message(303, author_id=78))
        self.assertIs(
            await self.service.publish(guild_id=101, channel_id=202, channel=not_bot),
            StatusPublishOutcome.FAILED,
        )
        self.assertEqual(not_bot.sent, [])
        self.assertEqual(self.repository.load().revision, 1)  # type: ignore[union-attr]
