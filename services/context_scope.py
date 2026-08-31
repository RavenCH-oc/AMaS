"""Supported, startup-configured conversation isolation scopes."""

from enum import Enum


class ContextScope(str, Enum):
    """The stable identifier fields used to isolate a conversation."""

    CHANNEL = "channel"
    GUILD = "guild"
    USER_CHANNEL = "user_channel"
