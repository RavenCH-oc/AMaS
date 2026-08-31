"""Strict request-local adapter for the isolated context-relevance policy.

The adapter translates raw runtime context into stable, provider-neutral
selector inputs.  It does not execute the selector, format provider text,
mutate conversation state, or perform persistence or I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

from services.context_relevance import (
    AmbientContextCandidate,
    ContextRelevanceInput,
    ContextSelectionPlan,
    DirectReplyCandidate,
    FormalExchange,
)
from services.llm.base import ConversationMessage
from services.transient_context import AmbientMessage, ReplyContext


_DISCORD_MESSAGE_PREFIX: Final[str] = "discord-message:"
_FORMAL_ASSISTANT_PREFIX: Final[str] = "formal-assistant-for:"
_FORMAL_EXCHANGE_PREFIX: Final[str] = "formal-exchange:"


class FormalHistoryStatus(StrEnum):
    """Content-free availability state for one request's formal source."""

    AVAILABLE = "available"
    EMPTY = "empty"
    UNAVAILABLE_MALFORMED = "unavailable_malformed"
    UNAVAILABLE_MISSING_IDENTITY = "unavailable_missing_identity"
    UNAVAILABLE_DUPLICATE_IDENTITY = "unavailable_duplicate_identity"


@dataclass(frozen=True, slots=True)
class FormalExchangeBinding:
    """Bind one stable exchange identity to its untouched raw pair."""

    exchange_id: str
    user_message: ConversationMessage = field(repr=False)
    assistant_message: ConversationMessage = field(repr=False)


@dataclass(frozen=True, slots=True)
class AmbientCandidateBinding:
    """Bind one stable ambient identity to its untouched raw message."""

    candidate_id: str
    ambient_message: AmbientMessage = field(repr=False)


@dataclass(frozen=True, slots=True)
class ReplyCandidateBinding:
    """Bind one stable reply identity to its untouched raw reply context."""

    candidate_id: str
    reply_context: ReplyContext = field(repr=False)


class ContextPlanMappingError(ValueError):
    """Raised when a selector plan cannot map exactly to prepared raw context."""


@dataclass(frozen=True, slots=True)
class AppliedContextRelevance:
    """Only the raw request-local sources admitted by one validated plan."""

    formal_messages: tuple[ConversationMessage, ...] = field(repr=False)
    ambient_messages: tuple[AmbientMessage, ...] = field(repr=False)
    reply_context: ReplyContext | None = field(repr=False)
    include_summary: bool


@dataclass(frozen=True, slots=True)
class PreparedContextRelevance:
    """Immutable selector input plus request-local stable source bindings."""

    selector_input: ContextRelevanceInput
    formal_bindings: tuple[FormalExchangeBinding, ...]
    ambient_bindings: tuple[AmbientCandidateBinding, ...]
    reply_binding: ReplyCandidateBinding | None
    formal_history_status: FormalHistoryStatus
    formal_message_count: int
    ambient_input_count: int
    ambient_dropped_count: int
    reply_dropped: bool

    def formal_pair_for(
        self, exchange_id: str
    ) -> tuple[ConversationMessage, ConversationMessage] | None:
        """Resolve a selected exchange by stable ID without text comparison."""

        for binding in self.formal_bindings:
            if binding.exchange_id == exchange_id:
                return binding.user_message, binding.assistant_message
        return None

    def ambient_for(self, candidate_id: str) -> AmbientMessage | None:
        """Resolve a selected ambient candidate by stable ID."""

        for binding in self.ambient_bindings:
            if binding.candidate_id == candidate_id:
                return binding.ambient_message
        return None

    def reply_for(self, candidate_id: str) -> ReplyContext | None:
        """Resolve the prepared direct reply by stable ID."""

        if self.reply_binding is None or self.reply_binding.candidate_id != candidate_id:
            return None
        return self.reply_binding.reply_context

    def apply_plan(self, plan: ContextSelectionPlan) -> AppliedContextRelevance:
        """Map stable selected IDs back to exact raw objects or fail closed."""

        if not isinstance(plan, ContextSelectionPlan):
            raise TypeError("plan must be a ContextSelectionPlan.")
        _require_unique_plan_ids(
            plan.selected_formal_exchange_ids, "formal exchange"
        )
        _require_unique_plan_ids(
            plan.selected_ambient_candidate_ids, "ambient candidate"
        )

        selector_formal = {
            exchange.exchange_id: exchange
            for exchange in self.selector_input.formal_exchanges
        }
        raw_formal = {binding.exchange_id: binding for binding in self.formal_bindings}
        selected_formal: list[ConversationMessage] = []
        for exchange_id, expected_position in zip(
            plan.selected_formal_exchange_ids,
            plan.selected_formal_exchange_positions,
            strict=True,
        ):
            candidate = selector_formal.get(exchange_id)
            binding = raw_formal.get(exchange_id)
            if (
                candidate is None
                or binding is None
                or candidate.position != expected_position
            ):
                raise ContextPlanMappingError(
                    f"Unknown or mismatched formal exchange ID: {exchange_id}"
                )
            selected_formal.extend((binding.user_message, binding.assistant_message))

        selector_ambient = {
            candidate.candidate_id: candidate
            for candidate in self.selector_input.ambient_candidates
        }
        raw_ambient = {
            binding.candidate_id: binding for binding in self.ambient_bindings
        }
        selected_ambient: list[AmbientMessage] = []
        for candidate_id, expected_position in zip(
            plan.selected_ambient_candidate_ids,
            plan.selected_ambient_positions,
            strict=True,
        ):
            candidate = selector_ambient.get(candidate_id)
            binding = raw_ambient.get(candidate_id)
            if (
                candidate is None
                or binding is None
                or candidate.position != expected_position
            ):
                raise ContextPlanMappingError(
                    f"Unknown or mismatched ambient candidate ID: {candidate_id}"
                )
            selected_ambient.append(binding.ambient_message)

        selected_reply: ReplyContext | None = None
        if plan.include_reply:
            reply_candidate_id = plan.reply_candidate_id
            if reply_candidate_id is None:
                raise ContextPlanMappingError("Included reply has no candidate ID.")
            selected_reply = self.reply_for(reply_candidate_id)
            if selected_reply is None:
                raise ContextPlanMappingError(
                    f"Unknown reply candidate ID: {reply_candidate_id}"
                )

        if plan.include_summary and not self.selector_input.summary_available:
            raise ContextPlanMappingError(
                "Plan selected a summary that was unavailable during preparation."
            )

        return AppliedContextRelevance(
            formal_messages=tuple(selected_formal),
            ambient_messages=tuple(selected_ambient),
            reply_context=selected_reply,
            include_summary=plan.include_summary,
        )


class ContextRelevanceAdapter:
    """Synchronous, stateless raw-context to selector-input adapter."""

    __slots__ = ()

    def prepare(
        self,
        *,
        current_text: str,
        current_author_id: int,
        formal_messages: Sequence[ConversationMessage] = (),
        ambient_messages: Sequence[AmbientMessage] = (),
        reply_context: ReplyContext | None = None,
        summary_available: bool = False,
        creator_return_self_reference_allowed: bool = False,
    ) -> PreparedContextRelevance:
        """Prepare stable candidates while failing closed per optional source."""

        raw_formal = tuple(formal_messages)
        raw_ambient = tuple(ambient_messages)
        formal_exchanges, formal_bindings, formal_status = _prepare_formal(raw_formal)
        ambient_candidates, ambient_bindings = _prepare_ambient(raw_ambient)
        direct_reply, reply_binding = _prepare_reply(reply_context)

        return PreparedContextRelevance(
            selector_input=ContextRelevanceInput(
                current_text=current_text,
                current_author_id=current_author_id,
                formal_exchanges=formal_exchanges,
                ambient_candidates=ambient_candidates,
                direct_reply=direct_reply,
                summary_available=summary_available,
                creator_return_self_reference_allowed=(
                    creator_return_self_reference_allowed
                ),
            ),
            formal_bindings=formal_bindings,
            ambient_bindings=ambient_bindings,
            reply_binding=reply_binding,
            formal_history_status=formal_status,
            formal_message_count=len(raw_formal),
            ambient_input_count=len(raw_ambient),
            ambient_dropped_count=len(raw_ambient) - len(ambient_candidates),
            reply_dropped=reply_context is not None and direct_reply is None,
        )


def _prepare_formal(
    messages: tuple[ConversationMessage, ...],
) -> tuple[
    tuple[FormalExchange, ...],
    tuple[FormalExchangeBinding, ...],
    FormalHistoryStatus,
]:
    if not messages:
        return (), (), FormalHistoryStatus.EMPTY
    if len(messages) % 2 != 0 or not all(
        isinstance(message, ConversationMessage) for message in messages
    ):
        return (), (), FormalHistoryStatus.UNAVAILABLE_MALFORMED

    seen_source_ids: set[int] = set()
    exchanges: list[FormalExchange] = []
    bindings: list[FormalExchangeBinding] = []
    for offset in range(0, len(messages), 2):
        user_message = messages[offset]
        assistant_message = messages[offset + 1]
        if user_message.role != "user" or assistant_message.role != "assistant":
            return (), (), FormalHistoryStatus.UNAVAILABLE_MALFORMED
        if not _is_nonblank(user_message.content) or not _is_nonblank(
            assistant_message.content
        ):
            return (), (), FormalHistoryStatus.UNAVAILABLE_MALFORMED
        if not _is_positive_int(user_message.author_id) or not _is_positive_int(
            user_message.source_message_id
        ):
            return (), (), FormalHistoryStatus.UNAVAILABLE_MISSING_IDENTITY

        source_message_id = user_message.source_message_id
        if source_message_id in seen_source_ids:
            return (), (), FormalHistoryStatus.UNAVAILABLE_DUPLICATE_IDENTITY
        seen_source_ids.add(source_message_id)

        exchange_id = _formal_exchange_id(source_message_id)
        exchanges.append(
            FormalExchange(
                exchange_id=exchange_id,
                user_candidate_id=_discord_message_id(source_message_id),
                assistant_candidate_id=_formal_assistant_id(source_message_id),
                user_text=user_message.content,
                assistant_text=assistant_message.content,
                user_author_id=user_message.author_id,
                position=source_message_id,
            )
        )
        bindings.append(
            FormalExchangeBinding(
                exchange_id=exchange_id,
                user_message=user_message,
                assistant_message=assistant_message,
            )
        )

    return tuple(exchanges), tuple(bindings), FormalHistoryStatus.AVAILABLE


def _prepare_ambient(
    messages: tuple[AmbientMessage, ...],
) -> tuple[
    tuple[AmbientContextCandidate, ...], tuple[AmbientCandidateBinding, ...]
]:
    by_message_id: dict[int, AmbientMessage] = {}
    conflicted_ids: set[int] = set()
    for message in messages:
        if not _valid_ambient(message):
            continue
        message_id = message.message_id
        if message_id in conflicted_ids:
            continue
        existing = by_message_id.get(message_id)
        if existing is None:
            by_message_id[message_id] = message
        elif existing != message:
            del by_message_id[message_id]
            conflicted_ids.add(message_id)

    ordered = tuple(by_message_id[key] for key in sorted(by_message_id))
    candidates = tuple(
        AmbientContextCandidate(
            candidate_id=_discord_message_id(message.message_id),
            text=message.content,
            author_id=message.author_id,
            position=message.message_id,
        )
        for message in ordered
    )
    bindings = tuple(
        AmbientCandidateBinding(
            candidate_id=_discord_message_id(message.message_id),
            ambient_message=message,
        )
        for message in ordered
    )
    return candidates, bindings


def _prepare_reply(
    reply_context: ReplyContext | None,
) -> tuple[DirectReplyCandidate | None, ReplyCandidateBinding | None]:
    if not _valid_reply(reply_context):
        return None, None
    candidate_id = _discord_message_id(reply_context.message_id)
    return (
        DirectReplyCandidate(
            candidate_id=candidate_id,
            text=reply_context.content,
            author_id=reply_context.author_id,
        ),
        ReplyCandidateBinding(
            candidate_id=candidate_id,
            reply_context=reply_context,
        ),
    )


def _valid_ambient(message: object) -> bool:
    return (
        isinstance(message, AmbientMessage)
        and _is_positive_int(message.message_id)
        and _is_positive_int(message.author_id)
        and _is_nonblank(message.content)
    )


def _valid_reply(reply_context: object) -> bool:
    return (
        isinstance(reply_context, ReplyContext)
        and _is_positive_int(reply_context.message_id)
        and _is_positive_int(reply_context.author_id)
        and _is_nonblank(reply_context.content)
    )


def _is_positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def _is_nonblank(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _require_unique_plan_ids(values: tuple[str, ...], source: str) -> None:
    if len(values) != len(set(values)):
        raise ContextPlanMappingError(
            f"Plan contains duplicate selected {source} IDs."
        )


def _discord_message_id(source_message_id: int) -> str:
    return f"{_DISCORD_MESSAGE_PREFIX}{source_message_id}"


def _formal_assistant_id(source_message_id: int) -> str:
    return f"{_FORMAL_ASSISTANT_PREFIX}{source_message_id}"


def _formal_exchange_id(source_message_id: int) -> str:
    return f"{_FORMAL_EXCHANGE_PREFIX}{source_message_id}"


__all__ = (
    "AppliedContextRelevance",
    "AmbientCandidateBinding",
    "ContextPlanMappingError",
    "ContextRelevanceAdapter",
    "FormalExchangeBinding",
    "FormalHistoryStatus",
    "PreparedContextRelevance",
    "ReplyCandidateBinding",
)
