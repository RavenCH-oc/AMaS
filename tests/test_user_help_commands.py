"""Offline Discord boundary tests for B3 public and admin user-help commands."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

from handlers.admin_guard import ACCESS_DENIED_MESSAGE, AdminCommandGuard
from services.admin_access import AdminAccessControl
from services.config_loader import AdminSettings
from services.user_help.announcement_service import UserHelpPublishOutcome
from services.user_help.renderer import USER_HELP_TOPIC_ORDER


class _Response:
    def __init__(self) -> None:
        self.messages: list[tuple[str, bool]] = []

    def is_done(self) -> bool:
        return bool(self.messages)

    async def send_message(self, content: str, *, ephemeral: bool = False) -> None:
        self.messages.append((content, ephemeral))


class _Followup:
    def __init__(self) -> None:
        self.messages: list[tuple[str, bool]] = []

    async def send(self, content: str, *, ephemeral: bool = False) -> None:
        self.messages.append((content, ephemeral))


class _Channel:
    async def send(self, *_args: object, **_kwargs: object) -> None:
        raise AssertionError("A preview or public /help response must not send a channel message.")

    async def fetch_message(self, *_args: object, **_kwargs: object) -> None:
        raise AssertionError("A preview must not fetch announcement state.")


class _Interaction:
    def __init__(self, *, user_id: int = 9, channel_id: int | None = 500) -> None:
        self.user = SimpleNamespace(id=user_id)
        self.guild_id = 100 if channel_id is not None else None
        self.channel_id = channel_id
        self.channel = _Channel()
        self.response = _Response()
        self.followup = _Followup()


class _UserHelpHandler:
    def __init__(self) -> None:
        self.preview_calls = 0
        self.publish_calls: list[tuple[int, int, object]] = []

    async def preview(self) -> str:
        self.preview_calls += 1
        return "AMaS — User Features & Commands"

    async def publish(
        self, *, guild_id: int, channel_id: int, channel: object
    ) -> UserHelpPublishOutcome:
        self.publish_calls.append((guild_id, channel_id, channel))
        return UserHelpPublishOutcome.UPDATED


class UserHelpCommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        import main

        self.main = main
        self.original_guard = main.bot.admin_guard
        self.original_handler = main.bot.admin_user_help_handler
        self.handler = _UserHelpHandler()
        main.bot.admin_guard = AdminCommandGuard(
            AdminAccessControl(
                AdminSettings(
                    owner_user_ids=frozenset({9}),
                    admin_channel_ids=frozenset({500}),
                )
            )
        )
        main.bot.admin_user_help_handler = self.handler  # type: ignore[assignment]

    def tearDown(self) -> None:
        self.main.bot.admin_guard = self.original_guard
        self.main.bot.admin_user_help_handler = self.original_handler

    async def test_public_help_is_ephemeral_and_never_requires_admin_authorization(self) -> None:
        interaction = _Interaction(user_id=123, channel_id=999)

        await self.main.user_help.callback(interaction)

        self.assertEqual(len(interaction.response.messages), 1)
        content, ephemeral = interaction.response.messages[0]
        self.assertTrue(ephemeral)
        self.assertIn("AMaS 使用說明", content)
        self.assertIn("/help", content)
        self.assertEqual(interaction.followup.messages, [])

    async def test_each_fixed_user_help_topic_is_ephemeral_and_public_safe(self) -> None:
        for topic in USER_HELP_TOPIC_ORDER:
            with self.subTest(topic=topic.value):
                interaction = _Interaction(user_id=123, channel_id=999)
                await self.main.user_help.callback(interaction, topic.value)
                messages = interaction.response.messages + interaction.followup.messages
                self.assertTrue(messages)
                self.assertTrue(all(ephemeral for _content, ephemeral in messages))
                self.assertTrue(all(len(content) <= 1_800 for content, _ephemeral in messages))

    async def test_admin_preview_is_authorized_before_handler_access_and_stays_ephemeral(self) -> None:
        allowed = _Interaction()
        denied = _Interaction(user_id=10)

        await self.main.user_help_preview.callback(allowed)
        await self.main.user_help_preview.callback(denied)

        self.assertEqual(self.handler.preview_calls, 1)
        self.assertEqual(self.handler.publish_calls, [])
        self.assertEqual(allowed.response.messages, [("AMaS — User Features & Commands", True)])
        self.assertEqual(denied.response.messages, [(ACCESS_DENIED_MESSAGE, True)])

    async def test_admin_publish_is_owner_admin_channel_only_and_acknowledges_without_ids(self) -> None:
        allowed = _Interaction()
        denied = _Interaction(channel_id=501)

        await self.main.user_help_publish.callback(allowed)
        await self.main.user_help_publish.callback(denied)

        self.assertEqual(len(self.handler.publish_calls), 1)
        self.assertEqual(allowed.response.messages, [("User-help announcement updated.", True)])
        self.assertEqual(denied.response.messages, [(ACCESS_DENIED_MESSAGE, True)])
        self.assertNotIn("500", allowed.response.messages[0][0])
        self.assertNotIn("100", allowed.response.messages[0][0])

    async def test_admin_user_help_tree_has_exactly_preview_and_publish(self) -> None:
        admin = next(item for item in self.main.bot.tree.get_commands() if item.name == "admin")
        user_help = next(item for item in admin.commands if item.name == "user-help")

        self.assertEqual({command.name for command in user_help.commands}, {"preview", "publish"})
        self.assertEqual(len(user_help.commands), 2)


if __name__ == "__main__":
    unittest.main()
