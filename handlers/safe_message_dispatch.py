"""Last-resort process boundary for natural Discord message handling."""

from __future__ import annotations

import logging
from typing import Protocol


logger = logging.getLogger(__name__)


class NaturalMessageHandler(Protocol):
    async def handle_message(self, message: object) -> None:
        """Process one Discord message."""


async def dispatch_natural_message_safely(
    handler: NaturalMessageHandler,
    message: object,
) -> None:
    """Keep an unexpected per-message failure from escaping Discord dispatch.

    Expected provider and validation errors remain handled by MessageChatHandler.
    This boundary deliberately logs identifiers and the exception type only, so
    message content, attachment URLs, and provider payloads cannot be emitted.
    """
    try:
        await handler.handle_message(message)
    except Exception as error:
        logger.error(
            "Unhandled Discord message processing failure message_id=%s error_type=%s.",
            getattr(message, "id", None),
            type(error).__name__,
        )
