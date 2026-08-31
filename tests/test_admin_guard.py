"""Tests for the reusable Discord administrative command guard."""

import unittest
from types import SimpleNamespace

from handlers.admin_guard import ACCESS_DENIED_MESSAGE, AdminCommandGuard
from services.admin_access import AdminAccessControl
from services.config_loader import AdminSettings


class FakeResponse:
    def __init__(self) -> None:
        self.messages: list[tuple[str, bool]] = []

    def is_done(self) -> bool:
        return False

    async def send_message(self, content: str, *, ephemeral: bool = False) -> None:
        self.messages.append((content, ephemeral))


class FakeFollowup:
    async def send(self, content: str, *, ephemeral: bool = False) -> None:
        raise AssertionError("The fake interaction response has not been deferred.")


class FakeInteraction:
    def __init__(
        self, *, user_id: int, channel_id: int | None, guild_id: int | None = 1
    ) -> None:
        self.user = SimpleNamespace(id=user_id)
        self.channel_id = channel_id
        self.guild_id = guild_id
        self.response = FakeResponse()
        self.followup = FakeFollowup()


class AdminCommandGuardTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.guard = AdminCommandGuard(
            AdminAccessControl(
                AdminSettings(
                    owner_user_ids=frozenset({100}),
                    admin_channel_ids=frozenset({999}),
                )
            )
        )

    async def test_authorized_owner_in_admin_channel_passes_without_reply(self) -> None:
        interaction = FakeInteraction(user_id=100, channel_id=999)

        allowed = await self.guard.authorize(interaction, "clear")

        self.assertTrue(allowed)
        self.assertEqual(interaction.response.messages, [])

    async def test_unauthorized_request_is_ephemeral_and_does_not_run_callback(self) -> None:
        interaction = FakeInteraction(user_id=200, channel_id=999)
        callback_ran = False

        with self.assertLogs("handlers.admin_guard", level="WARNING") as logs:
            if await self.guard.authorize(interaction, "clear"):
                callback_ran = True

        self.assertFalse(callback_ran)
        self.assertEqual(
            interaction.response.messages, [(ACCESS_DENIED_MESSAGE, True)]
        )
        logged = "\n".join(logs.output)
        self.assertIn("command=clear", logged)
        self.assertIn("reason=not_owner", logged)
        self.assertNotIn("999", interaction.response.messages[0][0])
        self.assertNotIn("100", interaction.response.messages[0][0])

    async def test_owner_outside_admin_channel_is_denied(self) -> None:
        interaction = FakeInteraction(user_id=100, channel_id=888)

        with self.assertLogs("handlers.admin_guard", level="WARNING") as logs:
            allowed = await self.guard.authorize(interaction, "context_status")

        self.assertFalse(allowed)
        self.assertEqual(interaction.response.messages[0], (ACCESS_DENIED_MESSAGE, True))
        self.assertIn("reason=wrong_admin_channel", "\n".join(logs.output))

    async def test_dm_is_denied_when_not_configured_as_an_admin_channel(self) -> None:
        interaction = FakeInteraction(user_id=100, channel_id=None, guild_id=None)

        allowed = await self.guard.authorize(interaction, "clear")

        self.assertFalse(allowed)
        self.assertEqual(interaction.response.messages[0], (ACCESS_DENIED_MESSAGE, True))

    async def test_maintenance_admin_channel_requires_guild(self) -> None:
        interaction = FakeInteraction(user_id=100, channel_id=999, guild_id=None)

        allowed = await self.guard.authorize_admin_channel(interaction, "maintenance_on")

        self.assertFalse(allowed)
        self.assertEqual(interaction.response.messages[0], (ACCESS_DENIED_MESSAGE, True))

    async def test_ask_uses_the_same_guard_before_any_provider_or_context_work(self) -> None:
        interaction = FakeInteraction(user_id=200, channel_id=999)
        provider_called = False
        context_modified = False

        if await self.guard.authorize(interaction, "ask"):
            provider_called = True
            context_modified = True

        self.assertFalse(provider_called)
        self.assertFalse(context_modified)
        self.assertEqual(interaction.response.messages, [(ACCESS_DENIED_MESSAGE, True)])


if __name__ == "__main__":
    unittest.main()
