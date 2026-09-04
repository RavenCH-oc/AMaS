"""Offline Discord boundary and B1-R1 command-tree tests for public status."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

from handlers.admin_guard import ACCESS_DENIED_MESSAGE, AdminCommandGuard
from services.admin_access import AdminAccessControl
from services.config_loader import AdminSettings
from services.public_status.announcement_service import StatusPublishOutcome


class _Response:
    def __init__(self) -> None:
        self.messages: list[tuple[str, bool]] = []

    def is_done(self) -> bool:
        return False

    async def send_message(self, content: str, *, ephemeral: bool = False) -> None:
        self.messages.append((content, ephemeral))


class _Followup:
    async def send(self, *_args: object, **_kwargs: object) -> None:
        raise AssertionError("Status command tests must not defer interactions.")


class _Channel:
    async def send(self, *_args: object, **_kwargs: object) -> None:
        raise AssertionError("The preview boundary must not create a public message.")

    async def fetch_message(self, *_args: object, **_kwargs: object) -> None:
        raise AssertionError("The preview boundary must not read announcement state.")


class _Interaction:
    def __init__(self, *, user_id: int = 9, channel_id: int | None = 500) -> None:
        self.user = SimpleNamespace(id=user_id)
        self.guild_id = 100 if channel_id is not None else None
        self.channel_id = channel_id
        self.channel = _Channel()
        self.response = _Response()
        self.followup = _Followup()


class _StatusHandler:
    def __init__(self) -> None:
        self.preview_calls = 0
        self.publish_calls: list[tuple[int, int, object]] = []

    async def preview(self) -> str:
        self.preview_calls += 1
        return "AMaS Current Status\nService: Available"

    async def publish(self, *, guild_id: int, channel_id: int, channel: object) -> StatusPublishOutcome:
        self.publish_calls.append((guild_id, channel_id, channel))
        return StatusPublishOutcome.UPDATED


class AdminPublicStatusCommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        import main

        self.main = main
        self.original_guard = main.bot.admin_guard
        self.original_handler = main.bot.admin_public_status_handler
        self.handler = _StatusHandler()
        main.bot.admin_guard = AdminCommandGuard(
            AdminAccessControl(
                AdminSettings(
                    owner_user_ids=frozenset({9}),
                    admin_channel_ids=frozenset({500}),
                )
            )
        )
        main.bot.admin_public_status_handler = self.handler  # type: ignore[assignment]

    def tearDown(self) -> None:
        self.main.bot.admin_guard = self.original_guard
        self.main.bot.admin_public_status_handler = self.original_handler

    async def test_b4_tree_shape_has_three_status_subcommands_and_stable_trace_paths(self) -> None:
        group = next(item for item in self.main.bot.tree.get_commands() if item.name == "ami-debug")

        self.assertEqual(len(group.commands), 18)
        children = {command.name: command for command in group.commands}
        self.assertIn("image-trace", children)
        self.assertIn("search-trace", children)
        self.assertNotIn("status-preview", children)
        self.assertNotIn("status-publish", children)
        status = children["status"]
        self.assertEqual({command.name for command in status.commands}, {"admin", "preview", "publish"})
        self.assertEqual(len(status.commands), 3)
        self.assertEqual(
            {command.name for command in children["image-trace"].commands},
            {"recent", "message", "search", "trace"},
        )
        self.assertEqual(
            {command.name for command in children["search-trace"].commands},
            {"recent", "message", "search"},
        )

    async def test_preview_is_ephemeral_and_authorized_before_any_handler_or_channel_access(self) -> None:
        allowed = _Interaction()
        denied = _Interaction(user_id=10)

        await self.main.status_preview.callback(allowed)
        await self.main.status_preview.callback(denied)

        self.assertEqual(self.handler.preview_calls, 1)
        self.assertEqual(self.handler.publish_calls, [])
        self.assertEqual(allowed.response.messages, [("AMaS Current Status\nService: Available", True)])
        self.assertEqual(denied.response.messages, [(ACCESS_DENIED_MESSAGE, True)])

    async def test_publish_is_ephemeral_owner_plus_admin_channel_and_has_no_raw_id_acknowledgement(self) -> None:
        allowed = _Interaction()
        denied = _Interaction(channel_id=501)

        await self.main.status_publish.callback(allowed)
        await self.main.status_publish.callback(denied)

        self.assertEqual(len(self.handler.publish_calls), 1)
        self.assertEqual(allowed.response.messages, [("Public status message updated.", True)])
        self.assertEqual(denied.response.messages, [(ACCESS_DENIED_MESSAGE, True)])
        self.assertNotIn("500", allowed.response.messages[0][0])
        self.assertNotIn("100", allowed.response.messages[0][0])
