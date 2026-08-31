"""Tests for bounded, temporary ambient channel context loading."""

import unittest
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import discord

from handlers.ambient_context_loader import AmbientContextLoader


class FakeChannel:
    def __init__(self, messages: list[object], *, failure: Exception | None = None) -> None:
        self.id = 10
        self._messages = messages
        self._failure = failure
        self.history_calls: list[dict[str, object]] = []

    async def _history(self):
        if self._failure is not None:
            raise self._failure
        for message in self._messages:
            yield message

    def history(self, **kwargs: object):
        self.history_calls.append(kwargs)
        return self._history()


def make_message(
    message_id: int,
    content: str,
    *,
    author_id: int = 100,
    display_name: str = "ExampleUser",
    bot: bool = False,
    webhook_id: int | None = None,
    message_type: discord.MessageType = discord.MessageType.default,
    attachments: tuple[object, ...] = (),
    embeds: tuple[object, ...] = (),
) -> object:
    return SimpleNamespace(
        id=message_id,
        content=content,
        author=SimpleNamespace(id=author_id, display_name=display_name, bot=bot),
        webhook_id=webhook_id,
        type=message_type,
        attachments=attachments,
        embeds=embeds,
        created_at=datetime(2026, 7, 31, tzinfo=UTC) + timedelta(seconds=message_id),
    )


def discord_error(error_type: type[discord.HTTPException], status: int) -> Exception:
    response = SimpleNamespace(status=status, reason="test", headers={})
    return error_type(response, {"message": "test", "code": 0})


class AmbientContextLoaderTests(unittest.IsolatedAsyncioTestCase):
    async def test_loads_only_prior_human_text_messages_oldest_first(self) -> None:
        # discord.py returns newest first when oldest_first=False.
        channel = FakeChannel(
            [
                make_message(4, "newest", author_id=4, display_name="New"),
                make_message(3, "", author_id=3),
                make_message(2, "bot", author_id=2, bot=True),
                make_message(1, "oldest", author_id=1, display_name="Old"),
            ]
        )
        triggering = make_message(5, "AMI question")
        triggering.channel = channel

        ambient = await AmbientContextLoader(2).load_before(triggering)

        self.assertEqual([item.message_id for item in ambient], [1, 4])
        self.assertEqual(ambient[0].author_id, 1)
        self.assertEqual(ambient[0].author_display_name, "Old")
        self.assertEqual(ambient[1].content, "newest")
        self.assertEqual(
            channel.history_calls,
            [{"limit": None, "before": triggering, "oldest_first": False}],
        )

    async def test_excludes_trigger_bots_webhooks_system_and_non_text_payloads(self) -> None:
        triggering = make_message(10, "AMI help")
        channel = FakeChannel(
            [
                triggering,
                make_message(9, "webhook", webhook_id=12),
                make_message(8, "system", message_type=discord.MessageType.pins_add),
                make_message(7, "attachment", attachments=(object(),)),
                make_message(6, "embed", embeds=(object(),)),
                make_message(5, "valid"),
            ]
        )
        triggering.channel = channel

        ambient = await AmbientContextLoader(5).load_before(triggering)

        self.assertEqual([item.content for item in ambient], ["valid"])

    async def test_zero_count_never_calls_history(self) -> None:
        triggering = make_message(5, "AMI help")
        channel = FakeChannel([])
        triggering.channel = channel

        self.assertEqual(await AmbientContextLoader(0).load_before(triggering), ())
        self.assertEqual(channel.history_calls, [])

    async def test_history_errors_degrade_to_empty_context(self) -> None:
        triggering = make_message(5, "AMI help")
        channel = FakeChannel([], failure=discord_error(discord.Forbidden, 403))
        triggering.channel = channel

        self.assertEqual(await AmbientContextLoader(2).load_before(triggering), ())


if __name__ == "__main__":
    unittest.main()
