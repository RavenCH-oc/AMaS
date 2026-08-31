"""Deterministic, conservative token-estimation utilities."""

from collections.abc import Sequence
from math import ceil
from typing import Protocol

from services.llm.base import ConversationMessage


class TokenEstimator(Protocol):
    """Interface for replaceable model-token estimators."""

    def estimate_text(self, text: str) -> int:
        """Estimate the number of tokens needed for text."""

    def estimate_messages(self, messages: Sequence[ConversationMessage]) -> int:
        """Estimate the number of tokens needed for chat messages."""


class ConservativeTokenEstimator:
    """Overestimate text without claiming to match a model's official tokenizer."""

    message_overhead_tokens = 4
    ascii_run_characters_per_token = 3

    def estimate_text(self, text: str) -> int:
        """Estimate CJK and symbols as one token, ASCII runs as one per three chars."""
        if not text:
            return 0

        total = 0
        ascii_run_length = 0
        for character in text:
            if character.isascii() and character.isalnum():
                ascii_run_length += 1
                continue

            total += self._estimate_ascii_run(ascii_run_length)
            ascii_run_length = 0
            total += 1

        return total + self._estimate_ascii_run(ascii_run_length)

    def estimate_messages(self, messages: Sequence[ConversationMessage]) -> int:
        """Estimate each message in order, including chat-format overhead."""
        return sum(
            self.message_overhead_tokens
            + self.estimate_text(message.role)
            + self.estimate_text(message.content)
            for message in messages
        )

    def _estimate_ascii_run(self, length: int) -> int:
        if not length:
            return 0
        return ceil(length / self.ascii_run_characters_per_token)
