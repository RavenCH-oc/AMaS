"""Discord boundary tests for Creator-only global chat mode commands."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from handlers.admin_chat_mode import AdminChatModeHandler
from handlers.admin_guard import AdminCommandGuard
from services.admin_access import AdminAccessControl
from services.config_loader import AdminSettings
from services.persona.chat_runtime_mode_service import ChatRuntimeModeService
from services.persona.file_chat_runtime_mode_repository import FileChatRuntimeModeRepository


class _Response:
    def __init__(self) -> None:
        self.messages: list[tuple[str, bool]] = []

    def is_done(self) -> bool:
        return False

    async def send_message(self, content: str, *, ephemeral: bool = False) -> None:
        self.messages.append((content, ephemeral))


class _Followup:
    async def send(self, *_args: object, **_kwargs: object) -> None:
        raise AssertionError("Chat mode commands must remain non-deferred and ephemeral.")


class _Interaction:
    def __init__(
        self,
        *,
        user_id: int = 9,
        guild_id: int | None = 100,
        channel_id: int | None = 500,
    ) -> None:
        self.user = SimpleNamespace(id=user_id)
        self.guild_id = guild_id
        self.channel_id = channel_id
        self.response = _Response()
        self.followup = _Followup()


class AdminChatModeCommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        import main

        self.main = main
        self._temporary_directory = TemporaryDirectory()
        self._original_guard = main.bot.admin_guard
        self._original_handler = main.bot.admin_chat_mode_handler
        main.bot.admin_guard = AdminCommandGuard(
            AdminAccessControl(
                AdminSettings(
                    owner_user_ids=frozenset({9, 10}),
                    admin_channel_ids=frozenset({500}),
                )
            )
        )

    def tearDown(self) -> None:
        self.main.bot.admin_guard = self._original_guard
        self.main.bot.admin_chat_mode_handler = self._original_handler
        self._temporary_directory.cleanup()

    def _install_handler(self, *, character_available: bool) -> None:
        service = ChatRuntimeModeService(
            FileChatRuntimeModeRepository(
                Path(self._temporary_directory.name) / "chat_runtime_mode.json"
            ),
            assistant_provider_available=True,
            character_provider_available=character_available,
        )
        self.main.bot.admin_chat_mode_handler = AdminChatModeHandler(
            service, creator_user_id=9
        )

    async def test_commands_are_registered_and_authorized_status_is_ephemeral(self) -> None:
        self._install_handler(character_available=True)
        group = next(
            command
            for command in self.main.bot.tree.get_commands()
            if command.name == "ami-debug"
        )
        children = {command.name for command in group.commands}
        self.assertTrue(
            {
                "chat-mode-assistant",
                "chat-mode-character",
                "chat-mode-status",
            }.issubset(children)
        )

        status = _Interaction()
        await self.main.chat_mode_status.callback(status)

        self.assertEqual(len(status.response.messages), 1)
        message, ephemeral = status.response.messages[0]
        self.assertTrue(ephemeral)
        self.assertIn("Requested mode：ASSISTANT", message)
        self.assertIn("Effective mode：ASSISTANT", message)
        self.assertIn("Character provider available：是", message)
        self.assertNotIn("chat_runtime_mode.json", message)

    async def test_creator_switches_character_then_assistant_with_idempotency(self) -> None:
        self._install_handler(character_available=True)

        character = _Interaction()
        await self.main.chat_mode_character.callback(character)
        self.assertTrue(character.response.messages[0][1])
        self.assertIn("Effective mode：CHARACTER", character.response.messages[0][0])

        repeated_character = _Interaction()
        await self.main.chat_mode_character.callback(repeated_character)
        self.assertIn("沒有變更", repeated_character.response.messages[0][0])

        assistant = _Interaction()
        await self.main.chat_mode_assistant.callback(assistant)
        self.assertIn("Effective mode：ASSISTANT", assistant.response.messages[0][0])

    async def test_character_unavailable_rejects_without_mode_change(self) -> None:
        self._install_handler(character_available=False)

        character = _Interaction()
        await self.main.chat_mode_character.callback(character)
        self.assertTrue(character.response.messages[0][1])
        self.assertIn("未變更", character.response.messages[0][0])

        status = _Interaction()
        await self.main.chat_mode_status.callback(status)
        self.assertIn("Requested mode：ASSISTANT", status.response.messages[0][0])
        self.assertIn("Character provider available：否", status.response.messages[0][0])

    async def test_non_creator_and_wrong_channel_are_denied_before_mutation(self) -> None:
        self._install_handler(character_available=True)

        non_creator = _Interaction(user_id=10)
        wrong_channel = _Interaction(channel_id=501)
        await self.main.chat_mode_character.callback(non_creator)
        await self.main.chat_mode_character.callback(wrong_channel)

        self.assertTrue(non_creator.response.messages[0][1])
        self.assertTrue(wrong_channel.response.messages[0][1])
        status = _Interaction()
        await self.main.chat_mode_status.callback(status)
        self.assertIn("Requested mode：ASSISTANT", status.response.messages[0][0])


if __name__ == "__main__":
    unittest.main()
