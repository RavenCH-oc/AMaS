"""Load bounded, temporary human channel context after an AMI trigger."""

import logging
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Protocol

import discord

from services.transient_context import AmbientMessage


logger = logging.getLogger(__name__)


class HistoryChannel(Protocol):
    """The small discord.py channel surface required by this loader."""

    def history(
        self,
        *,
        limit: int | None = 100,
        before: object | None = None,
        oldest_first: bool | None = None,
    ) -> AsyncIterator[object]:
        """Yield prior Discord messages."""


class AmbientContextLoader:
    """Fetch only the previous valid human text messages for one request."""

    def __init__(self, message_count: int) -> None:
        if type(message_count) is not int or message_count < 0:
            raise ValueError("message_count must be a non-negative integer.")
        self._message_count = message_count

    @property
    def message_count(self) -> int:
        """Return the configured, immutable upper bound for ambient messages."""
        return self._message_count

    async def load_before(self, message: discord.Message) -> tuple[AmbientMessage, ...]:
        """Return up to N valid messages before ``message``, ordered oldest first.

        Discord history failures intentionally degrade to an empty transient context:
        they must never prevent an otherwise valid request from reaching the model.
        """
        if self._message_count == 0:
            return ()

        history = getattr(message.channel, "history", None)
        if not callable(history):
            logger.warning(
                "Ambient context unavailable because channel has no history API channel_id=%s.",
                getattr(message.channel, "id", None),
            )
            return ()

        ambient_messages: list[AmbientMessage] = []
        try:
            # The iterator is consumed only until enough valid messages exist; no
            # previous message is stored and no regular, non-triggering event calls it.
            async for candidate in history(limit=None, before=message, oldest_first=False):
                ambient = self._to_ambient_message(candidate, triggering_message=message)
                if ambient is None:
                    continue
                ambient_messages.append(ambient)
                if len(ambient_messages) >= self._message_count:
                    break
        except (
            discord.Forbidden,
            discord.HTTPException,
            discord.ClientException,
            OSError,
        ):
            logger.warning(
                "Ambient context history read failed channel_id=%s error_type=%s.",
                getattr(message.channel, "id", None),
                "discord_or_io_error",
            )
            return ()
        except Exception:
            # A custom/non-history channel should not turn a normal chat trigger
            # into an unhandled on_message exception.
            logger.warning(
                "Ambient context history read failed channel_id=%s error_type=%s.",
                getattr(message.channel, "id", None),
                "unexpected_error",
                exc_info=True,
            )
            return ()

        ambient_messages.reverse()
        return tuple(ambient_messages)

    @staticmethod
    def _to_ambient_message(
        candidate: object, *, triggering_message: discord.Message
    ) -> AmbientMessage | None:
        if getattr(candidate, "id", None) == getattr(triggering_message, "id", None):
            return None
        author = getattr(candidate, "author", None)
        if author is None or getattr(author, "bot", False):
            return None
        if getattr(candidate, "webhook_id", None) is not None:
            return None
        if getattr(candidate, "type", discord.MessageType.default) is not discord.MessageType.default:
            return None
        if getattr(candidate, "attachments", ()) or getattr(candidate, "embeds", ()):
            return None

        content = getattr(candidate, "content", None)
        if not isinstance(content, str) or not content.strip():
            return None
        message_id = getattr(candidate, "id", None)
        author_id = getattr(author, "id", None)
        created_at = getattr(candidate, "created_at", None)
        if (
            type(message_id) is not int
            or type(author_id) is not int
            or not isinstance(created_at, datetime)
        ):
            return None

        display_name = getattr(author, "display_name", None)
        if not isinstance(display_name, str) or not display_name.strip():
            display_name = str(author_id)
        return AmbientMessage(
            message_id=message_id,
            author_id=author_id,
            author_display_name=display_name,
            content=content,
            created_at=created_at,
        )
