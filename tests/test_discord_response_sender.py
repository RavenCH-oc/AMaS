"""Tests for bounded Discord response delivery retries."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import discord

from handlers.discord_response_sender import (
    DISCORD_SEND_FAILURE_MESSAGE,
    DiscordResponseSender,
)
from services.application.lifecycle import ApplicationLifecycle
from services.observability.error_classifier import ErrorCategory
from services.observability.health_registry import HealthRegistry


def discord_error(error_type: type[discord.HTTPException], status: int) -> Exception:
    response = SimpleNamespace(status=status, reason="test", headers={})
    return error_type(response, {"message": "test", "code": 0})


class FakeChannel:
    def __init__(self, outcomes: list[object] | None = None) -> None:
        self.outcomes = list(outcomes or [])
        self.calls: list[str] = []

    async def send(self, content: str) -> None:
        self.calls.append(content)
        outcome = self.outcomes.pop(0) if self.outcomes else None
        if isinstance(outcome, Exception):
            raise outcome


class FakeMessage:
    def __init__(
        self,
        *,
        response_outcomes: list[object] | None = None,
        fallback_outcomes: list[object] | None = None,
        channel_outcomes: list[object] | None = None,
    ) -> None:
        self.channel = FakeChannel(channel_outcomes)
        self._response_outcomes = list(response_outcomes or [])
        self._fallback_outcomes = list(fallback_outcomes or [])
        self.reply_calls: list[tuple[str, bool]] = []

    async def reply(self, content: str, *, mention_author: bool = False) -> None:
        self.reply_calls.append((content, mention_author))
        outcomes = (
            self._fallback_outcomes
            if content == DISCORD_SEND_FAILURE_MESSAGE
            else self._response_outcomes
        )
        outcome = outcomes.pop(0) if outcomes else None
        if isinstance(outcome, Exception):
            raise outcome


class DiscordResponseSenderTests(unittest.IsolatedAsyncioTestCase):
    async def test_normal_first_chunk_is_replied_once_without_mention(self) -> None:
        message = FakeMessage()

        delivered = await DiscordResponseSender().send(message, "response")

        self.assertEqual(delivered, 1)
        self.assertEqual(message.reply_calls, [("response", False)])
        self.assertEqual(message.channel.calls, [])

    async def test_detailed_delivery_retains_only_the_first_response_message_id(self) -> None:
        message = FakeMessage()

        async def reply_with_id(content: str, *, mention_author: bool = False) -> object:
            message.reply_calls.append((content, mention_author))
            return SimpleNamespace(id=123456)

        message.reply = reply_with_id  # type: ignore[method-assign]
        delivery = await DiscordResponseSender().send_with_details(message, "response")

        self.assertEqual(1, delivery.delivered_chunks)
        self.assertEqual(123456, delivery.response_message_id)

    async def test_transient_503_retries_once_then_succeeds(self) -> None:
        message = FakeMessage(
            response_outcomes=[discord_error(discord.DiscordServerError, 503), None]
        )
        sleep = AsyncMock()

        with patch("handlers.discord_response_sender.asyncio.sleep", sleep):
            delivered = await DiscordResponseSender().send(message, "response")

        self.assertEqual(delivered, 1)
        self.assertEqual(len(message.reply_calls), 2)
        sleep.assert_awaited_once_with(1.0)

    async def test_503_is_recorded_as_a_safe_discord_transient_error(self) -> None:
        lifecycle = ApplicationLifecycle()
        await lifecycle.mark_ready()
        registry = HealthRegistry(
            lifecycle, recent_error_capacity=5, rate_limits_enabled=True
        )
        message = FakeMessage(
            response_outcomes=[discord_error(discord.DiscordServerError, 503)] * 3,
            fallback_outcomes=[discord_error(discord.DiscordServerError, 503)] * 3,
        )
        with patch("handlers.discord_response_sender.asyncio.sleep", AsyncMock()):
            await DiscordResponseSender(registry).send(message, "response")

        summaries = await registry.recent_errors(hours=1)
        self.assertEqual(summaries[0].category, ErrorCategory.DISCORD_TRANSIENT)

    async def test_retryable_http_statuses_have_at_most_three_attempts(self) -> None:
        for status in (500, 502, 503, 504):
            with self.subTest(status=status):
                message = FakeMessage(
                    response_outcomes=[
                        discord_error(discord.HTTPException, status),
                        discord_error(discord.HTTPException, status),
                        discord_error(discord.HTTPException, status),
                    ],
                    fallback_outcomes=[discord_error(discord.HTTPException, status)] * 3,
                )
                sleep = AsyncMock()

                with patch("handlers.discord_response_sender.asyncio.sleep", sleep):
                    delivered = await DiscordResponseSender().send(message, "response")

                self.assertEqual(delivered, 0)
                response_attempts = [
                    content
                    for content, _ in message.reply_calls
                    if content != DISCORD_SEND_FAILURE_MESSAGE
                ]
                self.assertEqual(len(response_attempts), 3)
                fallback_attempts = [
                    content
                    for content, _ in message.reply_calls
                    if content == DISCORD_SEND_FAILURE_MESSAGE
                ]
                self.assertEqual(len(fallback_attempts), 3)
                self.assertEqual(sleep.await_count, 4)

    async def test_non_retryable_statuses_do_not_retry_and_fallback_is_attempted(self) -> None:
        for status in (400, 401, 403, 404):
            with self.subTest(status=status):
                message = FakeMessage(
                    response_outcomes=[discord_error(discord.HTTPException, status)],
                )
                sleep = AsyncMock()

                with patch("handlers.discord_response_sender.asyncio.sleep", sleep):
                    delivered = await DiscordResponseSender().send(message, "response")

                self.assertEqual(delivered, 0)
                self.assertEqual(
                    message.reply_calls,
                    [("response", False), (DISCORD_SEND_FAILURE_MESSAGE, False)],
                )
                sleep.assert_not_awaited()

    async def test_final_middle_chunk_failure_stops_later_chunks(self) -> None:
        message = FakeMessage(channel_outcomes=[discord_error(discord.HTTPException, 404)])

        with patch(
            "handlers.discord_response_sender.split_discord_message",
            return_value=["first", "second", "third"],
        ):
            delivered = await DiscordResponseSender().send(message, "ignored")

        self.assertEqual(delivered, 1)
        self.assertEqual(message.reply_calls, [("first", False)])
        self.assertEqual(message.channel.calls, ["second"])


if __name__ == "__main__":
    unittest.main()
