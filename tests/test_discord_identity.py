"""Tests for minimal, immutable Discord user identity extraction."""

import unittest
from types import SimpleNamespace

from services.discord_identity import DiscordUserIdentity


class DiscordUserIdentityTests(unittest.TestCase):
    def test_extracts_stable_id_display_name_and_program_generated_mention(self) -> None:
        user = SimpleNamespace(id=123, display_name="ExampleUser", mention="untrusted")

        identity = DiscordUserIdentity.from_discord_user(user)

        self.assertEqual(identity.user_id, 123)
        self.assertEqual(identity.display_name, "ExampleUser")
        self.assertEqual(identity.mention, "<@123>")

    def test_blank_display_name_falls_back_to_username_then_id(self) -> None:
        named_user = SimpleNamespace(id=123, display_name="  ", name="ExampleDiscordUser")
        id_only_user = SimpleNamespace(id=456, display_name=" ")

        self.assertEqual(
            DiscordUserIdentity.from_discord_user(named_user).display_name,
            "ExampleDiscordUser",
        )
        self.assertEqual(
            DiscordUserIdentity.from_discord_user(id_only_user).display_name,
            "User 456",
        )

    def test_same_display_name_does_not_change_identity_primary_key(self) -> None:
        first = DiscordUserIdentity(100, "ExampleUser", "<@100>")
        second = DiscordUserIdentity(200, "ExampleUser", "<@200>")

        self.assertNotEqual(first.user_id, second.user_id)
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
