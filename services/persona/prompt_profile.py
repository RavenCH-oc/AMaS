"""Explicit system-prompt profiles available to deterministic composition."""

from enum import StrEnum


class PromptProfile(StrEnum):
    """Operator-independent prompt identities; runtime selection is wired later."""

    ASSISTANT = "ASSISTANT"
    CHARACTER = "CHARACTER"


__all__ = ("PromptProfile",)
