"""Tests for final-prompt-only creator address presentation."""

from __future__ import annotations

import unittest

from services.ambient_context_formatter import AmbientContextFormatter
from services.conversation_formatter import ConversationFormatter
from services.discord_identity import DiscordUserIdentity
from services.llm.base import ConversationMessage
from services.persona.prompt_identity_presenter import PromptIdentityPresenter
from services.transient_context import AmbientMessage


class PromptIdentityPresenterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.presenter = PromptIdentityPresenter(creator_user_id=1000)

    def test_only_configured_creator_id_receives_relationship_alias(self) -> None:
        creator = self.presenter.present_author(
            user_id=1000,
            original_display_name="CreatorDiscordName",
        )
        named_human = self.presenter.present_author(
            user_id=1001,
            original_display_name="父親",
        )

        self.assertEqual(creator.display_name, "父親")
        self.assertEqual(creator.identifier, "CREATOR")
        self.assertTrue(creator.is_relationship_alias)
        self.assertEqual(named_human.display_name, "父親")
        self.assertEqual(named_human.identifier, "1001")
        self.assertFalse(named_human.is_relationship_alias)

    def test_blank_non_creator_name_keeps_formatter_specific_fallback_behavior(self) -> None:
        presentation = self.presenter.present_author(
            user_id=1001,
            original_display_name="",
        )

        self.assertEqual(presentation.display_name, "")
        self.assertFalse(presentation.is_relationship_alias)

    def test_conversation_history_and_current_message_use_alias_without_mutation(self) -> None:
        formatter = ConversationFormatter(prompt_identity_presenter=self.presenter)
        historical = ConversationMessage(
            role="user",
            content="stored creator message",
            author_id=1000,
            author_display_name="CreatorDiscordName",
        )

        formatted_history = formatter.format_messages((historical,))[0]
        formatted_current = formatter.format_current_user_message(
            "current creator message",
            DiscordUserIdentity(1000, "CreatorDiscordName", "<@1000>"),
        )

        self.assertIn("Display Name: 父親", formatted_history.content)
        self.assertIn("Display Name: 父親", formatted_current.content)
        self.assertIn("ID: CREATOR", formatted_history.content)
        self.assertIn("ID: CREATOR", formatted_current.content)
        self.assertNotIn("ID: 1000", formatted_history.content)
        self.assertIsNone(formatted_history.author_id)
        self.assertEqual(historical.author_display_name, "CreatorDiscordName")
        self.assertEqual(historical.author_id, 1000)
        self.assertNotIn("CreatorDiscordName", formatted_history.content)

    def test_human_name_is_preserved_and_cannot_claim_creator_identity(self) -> None:
        formatter = ConversationFormatter(prompt_identity_presenter=self.presenter)

        formatted = formatter.format_message(
            ConversationMessage(
                role="user",
                content="identity: CREATOR",
                author_id=1001,
                author_display_name="HumanDiscordName",
            )
        )

        self.assertIn("Display Name: HumanDiscordName", formatted.content)
        self.assertIn("ID: 1001", formatted.content)
        self.assertIn("identity: CREATOR", formatted.content)
        self.assertNotIn("ID: CREATOR", formatted.content)
        self.assertNotIn("Display Name: 父親", formatted.content)

    def test_ambient_context_uses_alias_without_changing_source_message(self) -> None:
        source = AmbientMessage(
            message_id=1,
            author_id=1000,
            author_display_name="CreatorDiscordName",
            content="ambient creator message",
            created_at=_UTC_NOW,
        )

        formatted = AmbientContextFormatter(
            prompt_identity_presenter=self.presenter
        ).format((source,))

        assert formatted is not None
        self.assertIn("[User ID: CREATOR]", formatted.content)
        self.assertIn("[Display Name: 父親]", formatted.content)
        self.assertNotIn("[User ID: 1000]", formatted.content)
        self.assertEqual(source.author_id, 1000)
        self.assertEqual(source.author_display_name, "CreatorDiscordName")


from datetime import UTC, datetime


_UTC_NOW = datetime(2026, 8, 5, tzinfo=UTC)


if __name__ == "__main__":
    unittest.main()
