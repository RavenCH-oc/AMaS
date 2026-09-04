"""Offline boundary tests for the B2 owner/admin ``/admin help`` command."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

from handlers.admin_guard import ACCESS_DENIED_MESSAGE, AdminCommandGuard
from services.admin_access import AdminAccessControl
from services.admin_help import (
    MAX_EPHEMERAL_HELP_LENGTH,
    chunk_help_message_lines,
    render_admin_help_messages,
)
from services.config_loader import AdminSettings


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
        raise AssertionError("Admin Help must not send public messages.")


class _Interaction:
    def __init__(self, *, user_id: int = 9, channel_id: int | None = 500) -> None:
        self.user = SimpleNamespace(id=user_id)
        self.guild_id = 100 if channel_id is not None else None
        self.channel_id = channel_id
        self.channel = _Channel()
        self.response = _Response()
        self.followup = _Followup()


class AdminHelpCommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        import main

        self.main = main
        self.original_guard = main.bot.admin_guard
        self.original_renderer = main.render_admin_help_messages
        main.bot.admin_guard = AdminCommandGuard(
            AdminAccessControl(
                AdminSettings(
                    owner_user_ids=frozenset({9}),
                    admin_channel_ids=frozenset({500}),
                )
            )
        )

    def tearDown(self) -> None:
        self.main.bot.admin_guard = self.original_guard
        self.main.render_admin_help_messages = self.original_renderer

    async def test_unauthorized_and_wrong_channel_are_denied_before_rendering(self) -> None:
        denied_owner = _Interaction(user_id=10)
        denied_channel = _Interaction(channel_id=501)

        def fail_if_rendered(**_kwargs: object) -> tuple[str, ...]:
            raise AssertionError("Authorization must happen before metadata rendering.")

        self.main.render_admin_help_messages = fail_if_rendered

        await self.main.admin_help.callback(denied_owner)
        await self.main.admin_help.callback(denied_channel)

        self.assertEqual(denied_owner.response.messages, [(ACCESS_DENIED_MESSAGE, True)])
        self.assertEqual(denied_channel.response.messages, [(ACCESS_DENIED_MESSAGE, True)])
        self.assertEqual(denied_owner.followup.messages, [])
        self.assertEqual(denied_channel.followup.messages, [])

    async def test_default_index_is_ephemeral_and_deterministic_without_full_dump(self) -> None:
        interaction = _Interaction()

        await self.main.admin_help.callback(interaction)

        self.assertEqual(len(interaction.response.messages), 1)
        content, ephemeral = interaction.response.messages[0]
        self.assertTrue(ephemeral)
        self.assertIn("支援的管理指令：45", content)
        self.assertIn("Usage / Quota", content)
        self.assertNotIn("Send a routed chat request", content)
        self.assertEqual(interaction.followup.messages, [])

    async def test_category_filter_is_deterministic_and_ephemeral(self) -> None:
        interaction = _Interaction()

        await self.main.admin_help.callback(interaction, category="usage-quota")

        rendered = "\n".join(message for message, _ephemeral in interaction.response.messages)
        self.assertIn("/usage today", rendered)
        self.assertIn("/usage_cleanup", rendered)
        self.assertNotIn("/ask", rendered)
        self.assertTrue(all(ephemeral for _message, ephemeral in interaction.response.messages))

    async def test_exact_lookup_and_leading_slash_normalization(self) -> None:
        without_slash = _Interaction()
        with_slash = _Interaction()

        await self.main.admin_help.callback(
            without_slash,
            command="ami-debug status publish",
        )
        await self.main.admin_help.callback(
            with_slash,
            command="/ami-debug status publish",
        )

        first = "\n".join(message for message, _ephemeral in without_slash.response.messages)
        second = "\n".join(message for message, _ephemeral in with_slash.response.messages)
        self.assertEqual(first, second)
        self.assertIn("/ami-debug status publish", first)
        self.assertIn("Access: Owner in admin channel", first)
        self.assertIn("Operation: Mutating", first)
        self.assertIn("Persistence:", first)
        self.assertTrue(all(ephemeral for _message, ephemeral in without_slash.response.messages))

    async def test_no_fuzzy_match_category_mismatch_and_hidden_lookup_are_safe(self) -> None:
        fuzzy = _Interaction()
        mismatch = _Interaction()
        hidden = _Interaction()

        await self.main.admin_help.callback(fuzzy, command="ask-extra")
        await self.main.admin_help.callback(
            mismatch,
            category="usage-quota",
            command="/ask",
        )
        await self.main.admin_help.callback(hidden, command="/ami-debug update-status")

        self.assertEqual(fuzzy.response.messages, [("此指令不提供於管理說明中。", True)])
        self.assertEqual(mismatch.response.messages, [("此指令不屬於所選分類。", True)])
        self.assertEqual(hidden.response.messages, [("此指令不提供於管理說明中。", True)])

    def test_chunking_stays_inside_safe_discord_margin(self) -> None:
        chunks = chunk_help_message_lines(
            "Heading",
            ("x" * 2_100, "y" * 2_100),
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= MAX_EPHEMERAL_HELP_LENGTH for chunk in chunks))

    def test_rendered_help_contains_no_private_or_source_details(self) -> None:
        rendered = "\n".join(
            render_admin_help_messages(category_value="memory-context")
            + render_admin_help_messages(command_value="/ask")
        ).lower()

        for forbidden in (
            "handlers/",
            "services/",
            "data/",
            "api key",
            "123456789",
            "trace_id",
        ):
            self.assertNotIn(forbidden, rendered)

    async def test_help_does_not_use_channel_or_persistence_boundaries(self) -> None:
        interaction = _Interaction()

        await self.main.admin_help.callback(interaction, command="/admin help")

        self.assertEqual(len(interaction.response.messages), 1)
        self.assertEqual(interaction.followup.messages, [])


if __name__ == "__main__":
    unittest.main()
