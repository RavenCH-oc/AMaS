"""Tests for configured Discord conversation-key isolation."""

import unittest

from services.context_key_factory import ContextKeyFactory
from services.context_scope import ContextScope
from services.discord_identity import DiscordUserIdentity


def identity(user_id: int) -> DiscordUserIdentity:
    return DiscordUserIdentity(user_id, f"User {user_id}", f"<@{user_id}>")


class ContextKeyFactoryTests(unittest.TestCase):
    def test_channel_scope_shares_one_guild_channel_across_users(self) -> None:
        factory = ContextKeyFactory(ContextScope.CHANNEL)

        first = factory.create(guild_id=1, channel_id=10, identity=identity(100))
        second = factory.create(guild_id=1, channel_id=10, identity=identity(200))

        self.assertEqual(first, second)
        self.assertEqual(first.scope, ContextScope.CHANNEL)
        self.assertIsNone(first.user_id)

    def test_channel_scope_isolates_channels_and_guilds(self) -> None:
        factory = ContextKeyFactory(ContextScope.CHANNEL)
        first = factory.create(guild_id=1, channel_id=10, identity=identity(100))

        self.assertNotEqual(
            first, factory.create(guild_id=1, channel_id=20, identity=identity(200))
        )
        self.assertNotEqual(
            first, factory.create(guild_id=2, channel_id=10, identity=identity(200))
        )

    def test_guild_scope_shares_across_channels_and_users(self) -> None:
        factory = ContextKeyFactory(ContextScope.GUILD)

        first = factory.create(guild_id=1, channel_id=10, identity=identity(100))
        second = factory.create(guild_id=1, channel_id=20, identity=identity(200))

        self.assertEqual(first, second)
        self.assertEqual(first.scope, ContextScope.GUILD)
        self.assertIsNone(first.channel_id)
        self.assertNotEqual(
            first, factory.create(guild_id=2, channel_id=10, identity=identity(100))
        )

    def test_user_channel_scope_preserves_per_user_behavior(self) -> None:
        factory = ContextKeyFactory(ContextScope.USER_CHANNEL)

        first = factory.create(guild_id=1, channel_id=10, identity=identity(100))
        second = factory.create(guild_id=1, channel_id=10, identity=identity(200))

        self.assertNotEqual(first, second)
        self.assertEqual(first.scope, ContextScope.USER_CHANNEL)

    def test_direct_messages_never_share_between_users(self) -> None:
        for scope in ContextScope:
            with self.subTest(scope=scope):
                factory = ContextKeyFactory(scope)
                first = factory.create(
                    guild_id=None, channel_id=1000, identity=identity(100)
                )
                second = factory.create(
                    guild_id=None, channel_id=2000, identity=identity(200)
                )
                self.assertNotEqual(first, second)

    def test_guild_scope_direct_message_uses_safe_user_channel_fallback(self) -> None:
        factory = ContextKeyFactory(ContextScope.GUILD)

        key = factory.create(guild_id=None, channel_id=1000, identity=identity(100))

        self.assertEqual(key.scope, ContextScope.USER_CHANNEL)
        self.assertEqual(key.user_id, 100)

    def test_same_input_is_stable_and_different_scopes_do_not_collide(self) -> None:
        identity_value = identity(100)
        channel_factory = ContextKeyFactory(ContextScope.CHANNEL)
        user_factory = ContextKeyFactory(ContextScope.USER_CHANNEL)

        first = channel_factory.create(
            guild_id=1, channel_id=10, identity=identity_value
        )
        self.assertEqual(
            first,
            channel_factory.create(guild_id=1, channel_id=10, identity=identity_value),
        )
        self.assertNotEqual(
            first,
            user_factory.create(guild_id=1, channel_id=10, identity=identity_value),
        )


if __name__ == "__main__":
    unittest.main()
