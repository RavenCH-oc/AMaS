"""State, availability, fallback, and idempotency tests for chat mode control."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from services.persona.chat_runtime_mode_models import (
    ChatRuntimeMode,
    ChatRuntimeModeDegradedReason,
)
from services.persona.chat_runtime_mode_service import (
    CharacterProviderUnavailableError,
    ChatRuntimeModeService,
    ChatRuntimeModeStateUnavailableError,
)
from services.persona.file_chat_runtime_mode_repository import FileChatRuntimeModeRepository


NOW = datetime(2026, 8, 28, tzinfo=timezone.utc)


class ChatRuntimeModeServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = TemporaryDirectory()
        self.path = Path(self._temporary_directory.name) / "chat_runtime_mode.json"

    def tearDown(self) -> None:
        self._temporary_directory.cleanup()

    def _service(self, *, character_available: bool) -> ChatRuntimeModeService:
        return ChatRuntimeModeService(
            FileChatRuntimeModeRepository(self.path),
            assistant_provider_available=True,
            character_provider_available=character_available,
        )

    def test_missing_state_resolves_to_assistant(self) -> None:
        resolution = self._service(character_available=False).get_resolution()

        self.assertTrue(resolution.persisted_state_healthy)
        self.assertIs(resolution.requested_mode, ChatRuntimeMode.ASSISTANT)
        self.assertIs(resolution.effective_mode, ChatRuntimeMode.ASSISTANT)
        self.assertIsNone(resolution.degraded_reason)

    def test_character_persists_and_reloads_when_available(self) -> None:
        service = self._service(character_available=True)
        transition = service.set_character(actor_user_id="9", changed_at_utc=NOW)

        restarted = self._service(character_available=True).get_resolution()

        self.assertTrue(transition.changed)
        self.assertEqual(transition.state.revision, 1)
        self.assertIs(restarted.requested_mode, ChatRuntimeMode.CHARACTER)
        self.assertIs(restarted.effective_mode, ChatRuntimeMode.CHARACTER)

    def test_requested_character_degrades_to_assistant_when_provider_unavailable(self) -> None:
        self._service(character_available=True).set_character(
            actor_user_id="9", changed_at_utc=NOW
        )

        resolution = self._service(character_available=False).get_resolution()

        self.assertIs(resolution.requested_mode, ChatRuntimeMode.CHARACTER)
        self.assertIs(resolution.effective_mode, ChatRuntimeMode.ASSISTANT)
        self.assertIs(
            resolution.degraded_reason,
            ChatRuntimeModeDegradedReason.CHARACTER_PROVIDER_UNAVAILABLE,
        )

    def test_unavailable_character_is_rejected_without_persistence(self) -> None:
        service = self._service(character_available=False)

        with self.assertRaises(CharacterProviderUnavailableError):
            service.set_character(actor_user_id="9", changed_at_utc=NOW)

        resolution = service.get_resolution()
        self.assertIs(resolution.requested_mode, ChatRuntimeMode.ASSISTANT)
        self.assertFalse(self.path.exists())

    def test_switch_back_to_assistant_persists_and_reloads(self) -> None:
        service = self._service(character_available=True)
        service.set_character(actor_user_id="9", changed_at_utc=NOW)
        transition = service.set_assistant(
            actor_user_id="9", changed_at_utc=NOW + timedelta(seconds=1)
        )

        restarted = self._service(character_available=True).get_resolution()

        self.assertTrue(transition.changed)
        self.assertEqual(transition.state.revision, 2)
        self.assertIs(restarted.requested_mode, ChatRuntimeMode.ASSISTANT)
        self.assertIs(restarted.effective_mode, ChatRuntimeMode.ASSISTANT)

    def test_repeated_mode_is_a_successful_noop_without_revision_increment(self) -> None:
        service = self._service(character_available=True)
        first = service.set_character(actor_user_id="9", changed_at_utc=NOW)
        repeated = service.set_character(
            actor_user_id="9", changed_at_utc=NOW + timedelta(seconds=1)
        )

        self.assertTrue(first.changed)
        self.assertFalse(repeated.changed)
        self.assertEqual(repeated.state.revision, first.state.revision)

    def test_malformed_state_stays_unhealthy_and_is_not_overwritten(self) -> None:
        original = "{ malformed"
        self.path.write_text(original, encoding="utf-8")
        service = self._service(character_available=True)

        resolution = service.get_resolution()
        self.assertFalse(resolution.persisted_state_healthy)
        self.assertIsNone(resolution.requested_mode)
        self.assertIs(resolution.effective_mode, ChatRuntimeMode.ASSISTANT)
        self.assertIs(
            resolution.degraded_reason,
            ChatRuntimeModeDegradedReason.PERSISTED_STATE_INVALID,
        )
        with self.assertRaises(ChatRuntimeModeStateUnavailableError):
            service.set_assistant(actor_user_id="9", changed_at_utc=NOW)
        self.assertEqual(self.path.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
