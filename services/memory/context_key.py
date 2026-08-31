"""Stable, versioned storage-key conversion for scope-aware conversation keys."""

from dataclasses import dataclass

from services.context_manager import ConversationKey
from services.context_scope import ContextScope


KEY_VERSION = 1


class PersistentContextKeyError(ValueError):
    """Raised when a storage key is malformed or cannot safely be parsed."""


@dataclass(frozen=True, slots=True)
class PersistentContextKey:
    """A versioned, deterministic representation independent of repr/hash values."""

    key_version: int
    scope: ContextScope
    guild_id: int | None
    channel_id: int | None
    user_id: int | None

    def __post_init__(self) -> None:
        if self.key_version != KEY_VERSION:
            raise PersistentContextKeyError("Unsupported persistent context key version.")
        if not isinstance(self.scope, ContextScope):
            raise PersistentContextKeyError("Persistent context scope is invalid.")
        if self.scope is ContextScope.GUILD:
            self._positive(self.guild_id)
            if self.channel_id is not None or self.user_id is not None:
                raise PersistentContextKeyError(
                    "Guild-scoped persistent keys must contain only guild_id."
                )
        elif self.scope is ContextScope.CHANNEL:
            self._positive(self.channel_id)
            if self.user_id is not None:
                raise PersistentContextKeyError(
                    "Channel-scoped persistent keys must not contain user_id."
                )
            if self.guild_id is not None:
                self._positive(self.guild_id)
        else:
            self._positive(self.channel_id)
            self._positive(self.user_id)
            if self.guild_id is not None:
                self._positive(self.guild_id)

    @classmethod
    def from_conversation_key(cls, key: ConversationKey) -> "PersistentContextKey":
        return cls(
            key_version=KEY_VERSION,
            scope=key.scope,
            guild_id=key.guild_id,
            channel_id=key.channel_id,
            user_id=key.user_id,
        )

    def to_conversation_key(self) -> ConversationKey:
        return ConversationKey(
            guild_id=self.guild_id,
            channel_id=self.channel_id,
            user_id=self.user_id,
            scope=self.scope,
        )

    @property
    def storage_key(self) -> str:
        """Return a compact explicit ID-only key safe for SQLite parameter binding."""
        if self.key_version != KEY_VERSION:
            raise PersistentContextKeyError("Unsupported persistent context key version.")
        if self.scope is ContextScope.GUILD:
            return f"v{KEY_VERSION}:guild:g{self._positive(self.guild_id)}"
        if self.scope is ContextScope.CHANNEL:
            return (
                f"v{KEY_VERSION}:channel:{self._guild_component()}:"
                f"c{self._positive(self.channel_id)}"
            )
        return (
            f"v{KEY_VERSION}:user_channel:{self._guild_component()}:"
            f"c{self._positive(self.channel_id)}:u{self._positive(self.user_id)}"
        )

    @classmethod
    def parse(cls, storage_key: str) -> "PersistentContextKey":
        if not isinstance(storage_key, str):
            raise PersistentContextKeyError("Persistent storage key must be a string.")
        parts = storage_key.split(":")
        if not parts or parts[0] != f"v{KEY_VERSION}":
            raise PersistentContextKeyError("Unsupported persistent storage key version.")
        try:
            if len(parts) == 3 and parts[1] == "guild":
                return cls(KEY_VERSION, ContextScope.GUILD, _parse_prefixed(parts[2], "g"), None, None)
            if len(parts) == 4 and parts[1] == "channel":
                return cls(
                    KEY_VERSION,
                    ContextScope.CHANNEL,
                    _parse_guild_component(parts[2]),
                    _parse_prefixed(parts[3], "c"),
                    None,
                )
            if len(parts) == 5 and parts[1] == "user_channel":
                return cls(
                    KEY_VERSION,
                    ContextScope.USER_CHANNEL,
                    _parse_guild_component(parts[2]),
                    _parse_prefixed(parts[3], "c"),
                    _parse_prefixed(parts[4], "u"),
                )
        except ValueError as error:
            raise PersistentContextKeyError("Persistent storage key contains invalid IDs.") from error
        raise PersistentContextKeyError("Persistent storage key has an unknown scope.")

    @staticmethod
    def _positive(value: int | None) -> int:
        if type(value) is not int or value <= 0:
            raise PersistentContextKeyError("Persistent context IDs must be positive integers.")
        return value

    def _guild_component(self) -> str:
        return "dm" if self.guild_id is None else f"g{self._positive(self.guild_id)}"


def _parse_prefixed(value: str, prefix: str) -> int:
    if not value.startswith(prefix):
        raise ValueError("invalid key component")
    identifier = int(value[len(prefix) :])
    if identifier <= 0:
        raise ValueError("identifier must be positive")
    return identifier


def _parse_guild_component(value: str) -> int | None:
    return None if value == "dm" else _parse_prefixed(value, "g")
