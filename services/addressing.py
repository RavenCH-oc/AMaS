"""Immutable, request-local identity and addressing metadata."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from services.transient_context import ReplyAuthorType, ReplyContext


class DiscordActorType(StrEnum):
    """Authoritative Discord actor categories used during one request."""

    HUMAN = "human"
    BOT_SELF = "bot_self"
    OTHER_BOT = "other_bot"


class TriggerSource(StrEnum):
    """Deterministic current-message reasons that can wake AMaS."""

    DIRECT_SELF_TEXT_ALIAS = "direct_self_text_alias"
    DIRECT_SELF_MENTION = "direct_self_mention"
    LEGACY_CONTAINS_SELF_ALIAS = "legacy_contains_self_alias"
    REPLY_TO_SELF = "reply_to_self"


@dataclass(frozen=True, slots=True)
class AddressingParticipant:
    """One Discord-ID-backed participant without retaining a Discord object."""

    user_id: int
    display_name: str
    actor_type: DiscordActorType

    def __post_init__(self) -> None:
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("Addressing participant user_id must be positive.")
        if not isinstance(self.display_name, str) or not self.display_name.strip():
            raise ValueError("Addressing participant display_name must not be blank.")
        if "\n" in self.display_name or "\r" in self.display_name:
            raise ValueError("Addressing participant display_name must be a single line.")
        if not isinstance(self.actor_type, DiscordActorType):
            raise TypeError("actor_type must be a DiscordActorType.")


@dataclass(frozen=True, slots=True)
class AddressingContext:
    """Provider-neutral addressing facts derived only from the current message."""

    requester: AddressingParticipant
    self_bot: AddressingParticipant
    trigger_sources: tuple[TriggerSource, ...]
    self_addressed: bool
    explicit_mentions: tuple[AddressingParticipant, ...] = ()
    reply_target: ReplyContext | None = None

    def __post_init__(self) -> None:
        if self.self_bot.actor_type is not DiscordActorType.BOT_SELF:
            raise ValueError("self_bot must have BOT_SELF actor type.")
        if not isinstance(self.trigger_sources, tuple) or not all(
            isinstance(source, TriggerSource) for source in self.trigger_sources
        ):
            raise TypeError("trigger_sources must contain TriggerSource values.")
        if len(self.trigger_sources) != len(set(self.trigger_sources)):
            raise ValueError("trigger_sources must not contain duplicates.")
        if type(self.self_addressed) is not bool:
            raise TypeError("self_addressed must be a bool.")
        direct_sources = {
            TriggerSource.DIRECT_SELF_TEXT_ALIAS,
            TriggerSource.DIRECT_SELF_MENTION,
            TriggerSource.REPLY_TO_SELF,
        }
        if not isinstance(self.explicit_mentions, tuple) or not all(
            isinstance(participant, AddressingParticipant)
            for participant in self.explicit_mentions
        ):
            raise TypeError("explicit_mentions must contain AddressingParticipant values.")
        mention_ids = tuple(participant.user_id for participant in self.explicit_mentions)
        if len(mention_ids) != len(set(mention_ids)):
            raise ValueError("explicit_mentions must be deduplicated by Discord user ID.")
        for participant in self.explicit_mentions:
            if participant.user_id == self.self_bot.user_id and participant != self.self_bot:
                raise ValueError("An explicit self mention must reuse the canonical self_bot.")
            if (
                participant.actor_type is DiscordActorType.BOT_SELF
                and participant.user_id != self.self_bot.user_id
            ):
                raise ValueError("Only self_bot may have BOT_SELF actor type.")
        if self.self_addressed != bool(
            direct_sources.intersection(self.trigger_sources)
            or self.explicit_self_mentioned
        ):
            raise ValueError(
                "self_addressed must match direct wake sources or explicit self metadata."
            )
        if self.reply_target is not None and not isinstance(self.reply_target, ReplyContext):
            raise TypeError("reply_target must be a ReplyContext or None.")
        if self.reply_target is not None:
            reply_is_self = self.reply_target.author_id == self.self_bot.user_id
            if reply_is_self != (
                self.reply_target.author_type is ReplyAuthorType.BOT_SELF
            ):
                raise ValueError("Reply self ID and author type must agree.")
        if TriggerSource.REPLY_TO_SELF in self.trigger_sources and (
            self.reply_target is None
            or self.reply_target.author_id != self.self_bot.user_id
        ):
            raise ValueError("REPLY_TO_SELF requires a canonical self reply target.")

    @property
    def direct_recipients(self) -> tuple[AddressingParticipant, ...]:
        """Only the current AMaS identity is a direct recipient."""
        return (self.self_bot,) if self.self_addressed else ()

    @property
    def explicit_self_mentioned(self) -> bool:
        """Whether authoritative Discord metadata mentions canonical self."""
        return self.self_bot in self.explicit_mentions

    @property
    def mentioned_users(self) -> tuple[AddressingParticipant, ...]:
        return tuple(
            participant
            for participant in self.explicit_mentions
            if participant.actor_type is DiscordActorType.HUMAN
        )

    @property
    def mentioned_bots(self) -> tuple[AddressingParticipant, ...]:
        return tuple(
            participant
            for participant in self.explicit_mentions
            if participant.actor_type
            in {DiscordActorType.BOT_SELF, DiscordActorType.OTHER_BOT}
        )

    @property
    def mentioned_other_bots(self) -> tuple[AddressingParticipant, ...]:
        return tuple(
            participant
            for participant in self.explicit_mentions
            if participant.actor_type is DiscordActorType.OTHER_BOT
        )
