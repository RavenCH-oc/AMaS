"""Reliably send one already-generated Discord response with bounded retries."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Protocol

import discord
from dataclasses import dataclass

from handlers.chat import split_discord_message
from services.observability.error_classifier import ErrorClassifier
from services.observability.health_registry import HealthRegistry


logger = logging.getLogger(__name__)
DISCORD_SEND_FAILURE_MESSAGE = "Discord 暫時無法傳送回覆，請稍後再試。"
_RETRYABLE_STATUS_CODES = frozenset({500, 502, 503, 504})
_RETRY_DELAYS_SECONDS = (1.0, 2.0)


class ReplyableMessage(Protocol):
    """The discord.py message operations used to send the first response chunk."""

    channel: object

    async def reply(self, content: str, *, mention_author: bool = False) -> object:
        """Reply to the user-authored message."""



@dataclass(frozen=True, slots=True)
class DiscordDeliveryResult:
    delivered_chunks: int
    response_message_id: int | None


class DiscordResponseSender:
    """Send chunks once each; retry only retryable Discord transport failures."""

    def __init__(self, health_registry: HealthRegistry | None = None) -> None:
        self._health_registry = health_registry

    async def send(self, message: ReplyableMessage, response_text: str) -> int:
        """Send ``response_text`` and return the number of chunks delivered.

        A delivery failure is contained here so it cannot escape ``on_message`` or
        cause the completed model request to be repeated.
        """
        return (await self.send_with_details(message, response_text)).delivered_chunks

    async def send_with_details(
        self, message: ReplyableMessage, response_text: str
    ) -> DiscordDeliveryResult:
        """Send and retain only the first Discord response ID for trace linking."""
        chunks = tuple(chunk for chunk in split_discord_message(response_text) if chunk)
        if not chunks:
            return DiscordDeliveryResult(0, None)

        response_message_id: int | None = None
        for index, chunk in enumerate(chunks):
            if index == 0:
                operation = lambda: message.reply(chunk, mention_author=False)
            else:
                channel = message.channel
                operation = lambda: channel.send(chunk)
            try:
                delivered_message = await self._send_with_retry(operation)
                if index == 0 and type(getattr(delivered_message, "id", None)) is int:
                    response_message_id = delivered_message.id
            except Exception as error:
                if self._health_registry is not None:
                    await self._health_registry.record_error(
                        ErrorClassifier.classify(error)
                    )
                logger.warning(
                    "Discord response delivery failed chunk_index=%d chunk_count=%d "
                    "error_type=%s.",
                    index,
                    len(chunks),
                    type(error).__name__,
                )
                if index == 0:
                    await self._send_fallback(message)
                return DiscordDeliveryResult(index, response_message_id)
        return DiscordDeliveryResult(len(chunks), response_message_id)

    async def _send_fallback(self, message: ReplyableMessage) -> None:
        """Best-effort fallback after the initial reply cannot be delivered."""
        try:
            await self._send_with_retry(
                lambda: message.reply(
                    DISCORD_SEND_FAILURE_MESSAGE, mention_author=False
                )
            )
        except Exception as error:
            if self._health_registry is not None:
                await self._health_registry.record_error(
                    ErrorClassifier.classify(error)
                )
            logger.warning(
                "Discord response fallback delivery failed error_type=%s.",
                type(error).__name__,
            )

    async def _send_with_retry(self, operation: Callable[[], Awaitable[object]]) -> object:
        """Try once plus two async backoff retries for transient Discord errors."""
        for attempt in range(len(_RETRY_DELAYS_SECONDS) + 1):
            try:
                return await operation()
            except Exception as error:
                if not self._is_retryable(error) or attempt == len(_RETRY_DELAYS_SECONDS):
                    raise
                await asyncio.sleep(_RETRY_DELAYS_SECONDS[attempt])
        raise RuntimeError("Unreachable bounded retry state.")

    @staticmethod
    def _is_retryable(error: Exception) -> bool:
        if isinstance(error, discord.DiscordServerError):
            return True
        return isinstance(error, discord.HTTPException) and getattr(
            error, "status", None
        ) in _RETRYABLE_STATUS_CODES
