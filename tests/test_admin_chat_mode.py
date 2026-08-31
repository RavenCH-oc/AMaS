"""Creator-only application-layer controls for global chat runtime mode."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from handlers.admin_chat_mode import (
    AdminChatModeHandler,
    ChatRuntimeModeAdminAuthorizationError,
)
from services.persona.chat_runtime_mode_models import ChatRuntimeMode
from services.persona.chat_runtime_mode_service import CharacterProviderUnavailableError, ChatRuntimeModeService
from services.persona.file_chat_runtime_mode_repository import FileChatRuntimeModeRepository


class AdminChatModeHandlerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = TemporaryDirectory()

    def tearDown(self) -> None:
        self._temporary_directory.cleanup()

    def _handler(self, *, character_available: bool) -> AdminChatModeHandler:
        service = ChatRuntimeModeService(
            FileChatRuntimeModeRepository(
                Path(self._temporary_directory.name) / "chat_runtime_mode.json"
            ),
            assistant_provider_available=True,
            character_provider_available=character_available,
        )
        return AdminChatModeHandler(service, creator_user_id=9)

    def test_creator_can_read_default_assistant_status(self) -> None:
        status = self._handler(character_available=False).status("9")

        self.assertIs(status.requested_mode, ChatRuntimeMode.ASSISTANT)
        self.assertIs(status.effective_mode, ChatRuntimeMode.ASSISTANT)

    def test_creator_can_switch_when_character_provider_is_available(self) -> None:
        handler = self._handler(character_available=True)

        result = handler.set_character("9")

        self.assertTrue(result.changed)
        self.assertIs(handler.status("9").effective_mode, ChatRuntimeMode.CHARACTER)

    def test_character_switch_rejects_when_provider_is_unavailable(self) -> None:
        handler = self._handler(character_available=False)

        with self.assertRaises(CharacterProviderUnavailableError):
            handler.set_character("9")

        self.assertIs(handler.status("9").requested_mode, ChatRuntimeMode.ASSISTANT)

    def test_non_creator_is_rejected_before_read_or_write(self) -> None:
        handler = self._handler(character_available=True)

        with self.assertRaises(ChatRuntimeModeAdminAuthorizationError):
            handler.status("10")
        with self.assertRaises(ChatRuntimeModeAdminAuthorizationError):
            handler.set_assistant("10")


if __name__ == "__main__":
    unittest.main()
