"""Offline create/edit/failure contracts for B3 user-help publishing."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import discord

from services.user_help.announcement_service import (
    UserHelpAnnouncementService,
    UserHelpPublishOutcome,
)
from services.user_help.announcement_state import (
    FileUserHelpAnnouncementStateRepository,
    UserHelpAnnouncementState,
)


class _Response:
    def __init__(self, status: int, reason: str) -> None:
        self.status = status
        self.reason = reason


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
        raise AssertionError("B3 must not pin user-help announcements.")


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


class UserHelpAnnouncementServiceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.repository = FileUserHelpAnnouncementStateRepository(
            Path(self._temporary_directory.name) / "user_help_announcement_state.json"
        )
        self.service = UserHelpAnnouncementService(self.repository, bot_user_id=77)

    def tearDown(self) -> None:
        self._temporary_directory.cleanup()

    async def test_preview_is_static_read_only_and_has_all_public_commands(self) -> None:
        preview = await self.service.preview()

        self.assertIn("AMaS — User Features & Commands", preview)
        for command in ("/help", "/ping", "/search", "/resonance", "/quota"):
            self.assertIn(command, preview)
        self.assertFalse(self.repository.path.exists())

    async def test_create_sends_once_then_persists_without_pinning(self) -> None:
        channel = _Channel(created=_Message(303))

        outcome = await self.service.publish(guild_id=101, channel_id=202, channel=channel)

        self.assertIs(outcome, UserHelpPublishOutcome.CREATED)
        self.assertEqual(len(channel.sent), 1)
        self.assertEqual(channel.created.pin_calls, 0)
        state = self.repository.load()
        assert state is not None
        self.assertEqual((state.guild_id, state.channel_id, state.message_id, state.revision), (101, 202, 303, 1))

    async def test_update_replacement_and_fail_closed_cases_preserve_scope_safety(self) -> None:
        before = UserHelpAnnouncementState(101, 202, 303, 4, datetime(2026, 9, 1, tzinfo=UTC))
        self.repository.save(before)
        existing = _Message(303, author_id=77)
        update_channel = _Channel(existing=existing)

        self.assertIs(
            await self.service.publish(guild_id=101, channel_id=202, channel=update_channel),
            UserHelpPublishOutcome.UPDATED,
        )
        self.assertEqual(len(existing.edits), 1)
        self.assertEqual(self.repository.load().revision, 5)  # type: ignore[union-attr]

        self.repository.save(before)
        missing_channel = _Channel(created=_Message(404))
        missing_channel.fetch_error = discord.NotFound(_Response(404, "missing"), "missing")
        self.assertIs(
            await self.service.publish(guild_id=101, channel_id=202, channel=missing_channel),
            UserHelpPublishOutcome.REPLACED,
        )
        self.assertEqual(self.repository.load().message_id, 404)  # type: ignore[union-attr]

        self.repository.save(UserHelpAnnouncementState(999, 888, 303, 1, datetime(2026, 9, 1, tzinfo=UTC)))
        cross_scope = _Channel(existing=_Message(303))
        self.assertIs(
            await self.service.publish(guild_id=101, channel_id=202, channel=cross_scope),
            UserHelpPublishOutcome.CROSS_SCOPE,
        )
        self.assertEqual(cross_scope.fetch_requests, [])
        self.assertEqual(cross_scope.sent, [])

    async def test_forbidden_and_non_bot_message_never_duplicate_or_rewrite_state(self) -> None:
        before = UserHelpAnnouncementState(101, 202, 303, 4, datetime(2026, 9, 1, tzinfo=UTC))
        self.repository.save(before)
        forbidden = _Channel()
        forbidden.fetch_error = discord.Forbidden(_Response(403, "forbidden"), "forbidden")

        self.assertIs(
            await self.service.publish(guild_id=101, channel_id=202, channel=forbidden),
            UserHelpPublishOutcome.FAILED,
        )
        self.assertEqual(forbidden.sent, [])
        self.assertEqual(self.repository.load(), before)

        not_bot = _Channel(existing=_Message(303, author_id=78))
        self.assertIs(
            await self.service.publish(guild_id=101, channel_id=202, channel=not_bot),
            UserHelpPublishOutcome.FAILED,
        )
        self.assertEqual(not_bot.sent, [])
        self.assertEqual(self.repository.load(), before)


if __name__ == "__main__":
    unittest.main()
