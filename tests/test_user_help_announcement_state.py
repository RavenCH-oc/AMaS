"""Strict private state persistence tests for the B3 announcement."""

from __future__ import annotations

from datetime import UTC, datetime
import json
from pathlib import Path
import tempfile
import unittest

from services.user_help.announcement_state import (
    FileUserHelpAnnouncementStateRepository,
    UserHelpAnnouncementState,
    UserHelpAnnouncementStateRepositoryError,
)


class UserHelpAnnouncementStateRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.path = Path(self._temporary_directory.name) / "user_help_announcement_state.json"
        self.repository = FileUserHelpAnnouncementStateRepository(self.path)

    def tearDown(self) -> None:
        self._temporary_directory.cleanup()

    def test_missing_state_is_unassigned_without_creating_a_file(self) -> None:
        self.assertIsNone(self.repository.load())
        self.assertFalse(self.path.exists())

    def test_atomic_save_round_trips_the_exact_strict_schema(self) -> None:
        state = UserHelpAnnouncementState(101, 202, 303, 1, datetime(2026, 9, 1, tzinfo=UTC))

        self.repository.save(state)

        self.assertEqual(self.repository.load(), state)
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(
            set(payload),
            {
                "schema_version",
                "guild_id",
                "channel_id",
                "message_id",
                "revision",
                "last_successful_update_at",
            },
        )
        self.assertFalse(list(self.path.parent.glob("*.tmp")))

    def test_malformed_or_non_utc_state_fails_closed_without_rewrite(self) -> None:
        original = (
            '{"schema_version":1,"guild_id":101,"channel_id":202,'
            '"message_id":303,"revision":1,'
            '"last_successful_update_at":"2026-09-01T00:00:00"}\n'
        )
        self.path.write_text(original, encoding="utf-8")

        with self.assertRaises(UserHelpAnnouncementStateRepositoryError):
            self.repository.load()

        self.assertEqual(self.path.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
