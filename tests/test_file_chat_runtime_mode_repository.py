"""Filesystem contracts for global chat-runtime mode persistence."""

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from services.persona.chat_runtime_mode_models import ChatRuntimeMode, ChatRuntimeModeState
from services.persona.chat_runtime_mode_repository import ChatRuntimeModeRepositoryError
from services.persona.file_chat_runtime_mode_repository import FileChatRuntimeModeRepository


NOW = datetime(2026, 8, 28, tzinfo=timezone.utc)


class FileChatRuntimeModeRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = TemporaryDirectory()
        self.path = Path(self._temporary_directory.name) / "chat_runtime_mode.json"
        self.repository = FileChatRuntimeModeRepository(self.path)

    def tearDown(self) -> None:
        self._temporary_directory.cleanup()

    def test_missing_file_loads_unpersisted_assistant_default(self) -> None:
        state = self.repository.load()

        self.assertIs(state.mode, ChatRuntimeMode.ASSISTANT)
        self.assertEqual(state.revision, 0)
        self.assertFalse(self.path.exists())

    def test_atomic_character_write_reloads_without_temporary_file(self) -> None:
        state = ChatRuntimeModeState(ChatRuntimeMode.CHARACTER, 1, NOW, "9")

        self.repository.save(state)

        self.assertEqual(self.repository.load(), state)
        self.assertEqual(list(self.path.parent.glob(".chat_runtime_mode.json.*.tmp")), [])

    def test_persisted_assistant_reloads(self) -> None:
        state = ChatRuntimeModeState(ChatRuntimeMode.ASSISTANT, 2, NOW, "9")

        self.repository.save(state)

        self.assertEqual(FileChatRuntimeModeRepository(self.path).load(), state)

    def test_malformed_file_is_rejected_without_rewrite(self) -> None:
        original = "{ malformed"
        self.path.write_text(original, encoding="utf-8")

        with self.assertRaises(ChatRuntimeModeRepositoryError):
            self.repository.load()

        self.assertEqual(self.path.read_text(encoding="utf-8"), original)

    def test_unsupported_schema_is_rejected_without_rewrite(self) -> None:
        original = (
            '{"schema_version":99,"mode":"CHARACTER","revision":1,'
            '"changed_at_utc":"2026-08-28T00:00:00+00:00","changed_by_user_id":"9"}\n'
        )
        self.path.write_text(original, encoding="utf-8")

        with self.assertRaises(ChatRuntimeModeRepositoryError):
            self.repository.load()

        self.assertEqual(self.path.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
