"""Minimal immutable Discord user identity used by conversation handling."""

from dataclasses import dataclass
from typing import Protocol


class DiscordUserLike(Protocol):
    """The small Discord user surface needed to derive an identity."""

    id: int


@dataclass(frozen=True, slots=True)
class DiscordUserIdentity:
    """A stable user ID plus display-only identity fields."""

    user_id: int
    display_name: str
    mention: str

    def __post_init__(self) -> None:
        if self.user_id <= 0:
            raise ValueError("Discord user_id must be positive.")
        if not self.display_name.strip():
            raise ValueError("Discord display_name must not be blank.")
        if "\n" in self.display_name or "\r" in self.display_name:
            raise ValueError("Discord display_name must be a single line.")
        if not self.mention.strip():
            raise ValueError("Discord mention must not be blank.")

    @classmethod
    def from_discord_user(cls, user: DiscordUserLike) -> "DiscordUserIdentity":
        """Build a minimal identity without retaining the Discord user object."""
        user_id = int(user.id)
        display_name = cls._first_non_blank(
            getattr(user, "display_name", None),
            getattr(user, "global_name", None),
            getattr(user, "name", None),
            getattr(user, "username", None),
        )
        if display_name is None:
            display_name = f"User {user_id}"

        # A mention is generated only by program logic; it is not model-supplied data.
        return cls(
            user_id=user_id,
            display_name=display_name,
            mention=f"<@{user_id}>",
        )

    @staticmethod
    def _first_non_blank(*values: object) -> str | None:
        for value in values:
            if isinstance(value, str) and value.strip():
                return " ".join(value.split())
        return None
