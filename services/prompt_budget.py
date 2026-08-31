"""Fit an LLM request into a deterministic input-token budget."""

from dataclasses import dataclass, field
from collections.abc import Sequence
from enum import IntEnum

from services.ambient_context_formatter import AmbientContextFormatter
from services.config_loader import ContextSettings
from services.context_provenance import (
    ContextSectionManifest,
    ConversationContextSource,
)
from services.llm.base import ConversationMessage
from services.token_estimator import TokenEstimator
from services.transient_context import AmbientMessage


class PromptBudgetError(RuntimeError):
    """Base error raised when an LLM request does not fit its configured budget."""


class PromptTooLargeError(PromptBudgetError):
    """Raised when system prompt plus current user input exceeds the input budget."""


class UserInputTooLargeError(PromptBudgetError):
    """Raised when the current user input exceeds its configured limit."""


class BudgetPriority(IntEnum):
    """Selector-independent prompt survival tiers."""

    P0_MANDATORY = 0
    P1_DIRECT_REPLY = 1
    P2_DEPENDENCY = 2
    P3_SUPPORTING = 3
    P4_FALLBACK = 4


class RequiredContextBudgetError(PromptTooLargeError):
    """A required context unit cannot fit after all optional context is removed."""

    def __init__(
        self,
        *,
        failure_code: str,
        priority: BudgetPriority,
        estimated_mandatory_tokens: int,
        available_input_tokens: int,
    ) -> None:
        if not isinstance(failure_code, str) or not failure_code.strip():
            raise ValueError("failure_code must be non-blank.")
        if not isinstance(priority, BudgetPriority):
            raise TypeError("priority must be a BudgetPriority.")
        if type(estimated_mandatory_tokens) is not int or estimated_mandatory_tokens < 0:
            raise ValueError("estimated_mandatory_tokens must be non-negative.")
        if type(available_input_tokens) is not int or available_input_tokens < 0:
            raise ValueError("available_input_tokens must be non-negative.")
        super().__init__(
            "Required prompt context cannot fit within the available input budget."
        )
        self.failure_code = failure_code
        self.priority = priority
        self.estimated_mandatory_tokens = estimated_mandatory_tokens
        self.available_input_tokens = available_input_tokens


@dataclass(frozen=True, slots=True)
class BudgetFormalExchangeGroup:
    """One stable formatted formal exchange that is removed atomically."""

    exchange_id: str
    position: int
    messages: tuple[ConversationMessage, ...] = field(repr=False)
    priority: BudgetPriority

    def __post_init__(self) -> None:
        _require_stable_id(self.exchange_id, "exchange_id")
        _require_positive_position(self.position)
        if (
            not isinstance(self.messages, tuple)
            or len(self.messages) != 2
            or not all(isinstance(message, ConversationMessage) for message in self.messages)
        ):
            raise ValueError("messages must contain exactly one complete formatted exchange.")
        _require_optional_priority(self.priority, "formal exchange")


@dataclass(frozen=True, slots=True)
class BudgetAmbientItem:
    """One stable raw ambient item and its removable priority."""

    candidate_id: str
    position: int
    message: AmbientMessage = field(repr=False)
    priority: BudgetPriority

    def __post_init__(self) -> None:
        _require_stable_id(self.candidate_id, "candidate_id")
        _require_positive_position(self.position)
        if not isinstance(self.message, AmbientMessage):
            raise TypeError("message must be an AmbientMessage.")
        _require_optional_priority(self.priority, "ambient item")


@dataclass(frozen=True, slots=True)
class BudgetSummaryOption:
    """Immutable with/without-summary prompt alternatives."""

    system_prompt_with_summary: str = field(repr=False)
    system_prompt_without_summary: str = field(repr=False)
    priority: BudgetPriority

    def __post_init__(self) -> None:
        if not isinstance(self.system_prompt_with_summary, str):
            raise TypeError("system_prompt_with_summary must be a string.")
        if not isinstance(self.system_prompt_without_summary, str):
            raise TypeError("system_prompt_without_summary must be a string.")
        if self.priority not in {
            BudgetPriority.P2_DEPENDENCY,
            BudgetPriority.P4_FALLBACK,
        }:
            raise ValueError("summary priority must be P2 or P4.")


@dataclass(frozen=True, slots=True)
class BudgetReplyItem:
    """One required real direct reply, distinct from an unavailable marker."""

    message: ConversationMessage = field(repr=False)
    priority: BudgetPriority
    required: bool
    failure_code: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.message, ConversationMessage):
            raise TypeError("message must be a ConversationMessage.")
        if self.priority is not BudgetPriority.P1_DIRECT_REPLY:
            raise ValueError("A real direct reply must be P1_DIRECT_REPLY.")
        if self.required is not True:
            raise ValueError("A selected direct reply must be required.")
        if not isinstance(self.failure_code, str) or not self.failure_code.strip():
            raise ValueError("A required direct reply must have a failure code.")


@dataclass(frozen=True, slots=True)
class PriorityBudgetContext:
    """Budget-native metadata translated by ChatService from one selector plan."""

    formal_exchange_groups: tuple[BudgetFormalExchangeGroup, ...] = ()
    ambient_items: tuple[BudgetAmbientItem, ...] = ()
    summary_option: BudgetSummaryOption | None = None
    reply_item: BudgetReplyItem | None = None
    reference_unavailable_message: ConversationMessage | None = field(
        default=None, repr=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.formal_exchange_groups, tuple) or not all(
            isinstance(group, BudgetFormalExchangeGroup)
            for group in self.formal_exchange_groups
        ):
            raise TypeError("formal_exchange_groups are invalid.")
        if not isinstance(self.ambient_items, tuple) or not all(
            isinstance(item, BudgetAmbientItem) for item in self.ambient_items
        ):
            raise TypeError("ambient_items are invalid.")
        if self.summary_option is not None and not isinstance(
            self.summary_option, BudgetSummaryOption
        ):
            raise TypeError("summary_option is invalid.")
        if self.reply_item is not None and not isinstance(self.reply_item, BudgetReplyItem):
            raise TypeError("reply_item is invalid.")
        if self.reference_unavailable_message is not None and not isinstance(
            self.reference_unavailable_message, ConversationMessage
        ):
            raise TypeError("reference_unavailable_message is invalid.")
        if self.reply_item is not None and self.reference_unavailable_message is not None:
            raise ValueError("A real reply and unavailable marker are mutually exclusive.")
        _require_unique(
            (group.exchange_id for group in self.formal_exchange_groups),
            "formal exchange IDs",
        )
        _require_unique(
            (item.candidate_id for item in self.ambient_items),
            "ambient candidate IDs",
        )


@dataclass(frozen=True, slots=True)
class PromptBudgetResult:
    """The fitted history and deterministic token estimates for one request."""

    conversation_messages: tuple[ConversationMessage, ...]
    estimated_system_tokens: int
    estimated_history_tokens: int
    estimated_user_tokens: int
    estimated_total_input_tokens: int
    available_input_tokens: int
    removed_message_count: int
    ambient_context_messages: tuple[ConversationMessage, ...] = ()
    reply_context_message: ConversationMessage | None = None
    evidence_context_message: ConversationMessage | None = None
    estimated_ambient_tokens: int = 0
    estimated_reply_tokens: int = 0
    estimated_evidence_tokens: int = 0
    removed_ambient_message_count: int = 0
    ambient_message_count_used: int = 0
    reply_context_omitted: bool = False
    context_manifest: ContextSectionManifest = ContextSectionManifest()
    # The default keeps old external test doubles constructible. Every real
    # PromptBudgetManager success path sets this to the exact provider prompt.
    effective_system_prompt: str = ""


class PromptBudgetManager:
    """Preserve prompt and current input while removing oldest complete exchanges."""

    def __init__(self, settings: ContextSettings, token_estimator: TokenEstimator) -> None:
        self._settings = settings
        self._token_estimator = token_estimator

    @property
    def reserved_output_tokens(self) -> int:
        """Expose the configured hard output reservation without leaking internals."""
        return self._settings.reserved_output_tokens

    def estimate_text_input_tokens(self, *texts: str) -> int:
        """Estimate a bounded text-only provider request for admission accounting."""
        if not all(isinstance(text, str) for text in texts):
            raise TypeError("texts must be strings.")
        return sum(self._token_estimator.estimate_text(text) for text in texts)

    def fit(
        self,
        *,
        system_prompt: str,
        conversation_messages: Sequence[ConversationMessage],
        user_message: str,
        ambient_context_messages: Sequence[ConversationMessage] = (),
        reply_context_message: ConversationMessage | None = None,
        evidence_context_message: ConversationMessage | None = None,
        ambient_messages: Sequence[AmbientMessage] = (),
        ambient_context_formatter: AmbientContextFormatter | None = None,
        current_requester_id: int | None = None,
        preserve_recent_ambient_count: int = 0,
        summary_present: bool = False,
        priority_context: PriorityBudgetContext | None = None,
    ) -> PromptBudgetResult:
        """Fit prompt data without mutating any caller-owned sequence.

        Ephemeral channel context is removed first, then an optional reply quote,
        and only then the oldest formal exchange.  A group-context question can
        reserve its most recent ambient messages until older formal history has
        been considered. The persona and current user message are never truncated.
        """
        if type(preserve_recent_ambient_count) is not int or preserve_recent_ambient_count < 0:
            raise ValueError("preserve_recent_ambient_count must be a non-negative integer.")
        if type(summary_present) is not bool:
            raise TypeError("summary_present must be a boolean.")
        if priority_context is not None:
            if not isinstance(priority_context, PriorityBudgetContext):
                raise TypeError("priority_context must be a PriorityBudgetContext.")
            return self._fit_priority(
                system_prompt=system_prompt,
                conversation_messages=conversation_messages,
                user_message=user_message,
                ambient_context_messages=ambient_context_messages,
                reply_context_message=reply_context_message,
                evidence_context_message=evidence_context_message,
                ambient_messages=ambient_messages,
                ambient_context_formatter=ambient_context_formatter,
                current_requester_id=current_requester_id,
                summary_present=summary_present,
                priority_context=priority_context,
            )
        if ambient_messages and ambient_context_messages:
            raise ValueError(
                "Use either raw ambient_messages or ambient_context_messages, not both."
            )
        estimated_system_tokens = self._token_estimator.estimate_text(system_prompt)
        estimated_user_tokens = self._token_estimator.estimate_text(user_message)
        available_input_tokens = (
            self._settings.max_prompt_tokens - self._settings.reserved_output_tokens
        )

        if estimated_user_tokens > self._settings.max_user_input_tokens:
            raise UserInputTooLargeError("User input exceeds the configured token limit.")
        if estimated_system_tokens + estimated_user_tokens > available_input_tokens:
            raise PromptTooLargeError(
                "System prompt and current user input exceed the available input budget."
            )

        ambient_formatter = ambient_context_formatter or AmbientContextFormatter()
        fitted_raw_ambient = list(ambient_messages)
        fitted_ambient = list(ambient_context_messages)
        fitted_reply = reply_context_message
        fitted_history = list(conversation_messages)
        removed_message_count = self._remove_leading_assistant_messages(fitted_history)
        removed_ambient_message_count = 0
        reply_context_omitted = False
        protected_ambient_count = min(
            preserve_recent_ambient_count, len(fitted_raw_ambient)
        )
        while (
            estimated_system_tokens
            + self._token_estimator.estimate_messages(
                self._format_ambient_messages(
                    fitted_raw_ambient,
                    fitted_ambient,
                    ambient_formatter,
                    current_requester_id=current_requester_id,
                )
            )
            + self._estimate_optional_message(fitted_reply)
            + self._estimate_optional_message(evidence_context_message)
            + self._token_estimator.estimate_messages(fitted_history)
            + estimated_user_tokens
            > available_input_tokens
        ):
            if len(fitted_raw_ambient) > protected_ambient_count:
                fitted_raw_ambient.pop(0)
                removed_ambient_message_count += 1
            elif fitted_ambient:
                fitted_ambient.pop(0)
                removed_ambient_message_count += 1
            elif protected_ambient_count > 0 and fitted_history:
                removed_message_count += self._remove_oldest_exchange(fitted_history)
            elif protected_ambient_count > 0 and fitted_reply is not None:
                fitted_reply = None
                reply_context_omitted = True
            elif protected_ambient_count > 0 and fitted_raw_ambient:
                fitted_raw_ambient.pop(0)
                removed_ambient_message_count += 1
                protected_ambient_count = min(
                    protected_ambient_count, len(fitted_raw_ambient)
                )
            elif fitted_reply is not None:
                fitted_reply = None
                reply_context_omitted = True
            elif fitted_history:
                removed_message_count += self._remove_oldest_exchange(fitted_history)
            else:
                # The system prompt and current user message were checked above.
                # This makes the loop's progress guarantee explicit.
                break

        estimated_history_tokens = self._token_estimator.estimate_messages(fitted_history)
        fitted_ambient_provider_messages = self._format_ambient_messages(
            fitted_raw_ambient,
            fitted_ambient,
            ambient_formatter,
            current_requester_id=current_requester_id,
        )
        estimated_ambient_tokens = self._token_estimator.estimate_messages(
            fitted_ambient_provider_messages
        )
        estimated_reply_tokens = self._estimate_optional_message(fitted_reply)
        estimated_total_input_tokens = (
            estimated_system_tokens
            + estimated_ambient_tokens
            + estimated_reply_tokens
            + self._estimate_optional_message(evidence_context_message)
            + estimated_history_tokens
            + estimated_user_tokens
        )
        ambient_message_count_used = (
            len(fitted_raw_ambient) if ambient_messages else len(fitted_ambient)
        )
        evidence_source = (
            evidence_context_message.context_source
            if evidence_context_message is not None else None
        )
        manifest = ContextSectionManifest(
            included=tuple(
                (source, count)
                for source, count in (
                    (ConversationContextSource.CURRENT_REQUEST, 1),
                    (ConversationContextSource.DIRECT_REPLY, int(fitted_reply is not None)),
                    (ConversationContextSource.AMBIENT_CHANNEL, ambient_message_count_used),
                    (ConversationContextSource.FORMAL_HISTORY, len(fitted_history)),
                    (ConversationContextSource.SUMMARY, int(summary_present)),
                    (
                        ConversationContextSource.SEARCH_EVIDENCE,
                        int(evidence_source is ConversationContextSource.SEARCH_EVIDENCE),
                    ),
                    (
                        ConversationContextSource.IMAGE_EVIDENCE,
                        int(evidence_source is ConversationContextSource.IMAGE_EVIDENCE),
                    ),
                )
            ),
            removed_by_budget=(
                (
                    ConversationContextSource.AMBIENT_CHANNEL,
                    removed_ambient_message_count,
                ),
                (
                    ConversationContextSource.DIRECT_REPLY,
                    int(reply_context_omitted),
                ),
                (
                    ConversationContextSource.FORMAL_HISTORY,
                    removed_message_count,
                ),
            ),
        )
        return PromptBudgetResult(
            conversation_messages=tuple(fitted_history),
            estimated_system_tokens=estimated_system_tokens,
            estimated_history_tokens=estimated_history_tokens,
            estimated_user_tokens=estimated_user_tokens,
            estimated_total_input_tokens=estimated_total_input_tokens,
            available_input_tokens=available_input_tokens,
            removed_message_count=removed_message_count,
            ambient_context_messages=fitted_ambient_provider_messages,
            reply_context_message=fitted_reply,
            evidence_context_message=evidence_context_message,
            estimated_ambient_tokens=estimated_ambient_tokens,
            estimated_reply_tokens=estimated_reply_tokens,
            estimated_evidence_tokens=self._estimate_optional_message(evidence_context_message),
            removed_ambient_message_count=removed_ambient_message_count,
            ambient_message_count_used=ambient_message_count_used,
            reply_context_omitted=reply_context_omitted,
            context_manifest=manifest,
            effective_system_prompt=system_prompt,
        )

    def _fit_priority(
        self,
        *,
        system_prompt: str,
        conversation_messages: Sequence[ConversationMessage],
        user_message: str,
        ambient_context_messages: Sequence[ConversationMessage],
        reply_context_message: ConversationMessage | None,
        evidence_context_message: ConversationMessage | None,
        ambient_messages: Sequence[AmbientMessage],
        ambient_context_formatter: AmbientContextFormatter | None,
        current_requester_id: int | None,
        summary_present: bool,
        priority_context: PriorityBudgetContext,
    ) -> PromptBudgetResult:
        """Fit selector-admitted units without importing selector policy types."""

        self._validate_priority_inputs(
            system_prompt=system_prompt,
            conversation_messages=conversation_messages,
            ambient_context_messages=ambient_context_messages,
            reply_context_message=reply_context_message,
            ambient_messages=ambient_messages,
            summary_present=summary_present,
            priority_context=priority_context,
        )
        estimated_user_tokens = self._token_estimator.estimate_text(user_message)
        available_input_tokens = (
            self._settings.max_prompt_tokens - self._settings.reserved_output_tokens
        )
        if estimated_user_tokens > self._settings.max_user_input_tokens:
            raise UserInputTooLargeError("User input exceeds the configured token limit.")

        summary_option = priority_context.summary_option
        summary_included = summary_option is not None
        summary_removed = False
        system_without_summary = (
            summary_option.system_prompt_without_summary
            if summary_option is not None
            else system_prompt
        )
        fitted_groups = list(priority_context.formal_exchange_groups)
        fitted_ambient_items = list(priority_context.ambient_items)
        fitted_reply = reply_context_message
        ambient_formatter = ambient_context_formatter or AmbientContextFormatter()

        p0_total = self._estimate_priority_total(
            system_prompt=system_without_summary,
            formal_groups=(),
            ambient_items=(),
            reply_message=priority_context.reference_unavailable_message,
            evidence_context_message=evidence_context_message,
            user_tokens=estimated_user_tokens,
            ambient_formatter=ambient_formatter,
            current_requester_id=current_requester_id,
        )
        if p0_total > available_input_tokens:
            raise PromptTooLargeError(
                "Mandatory prompt context exceeds the available input budget."
            )

        removed_message_count = 0
        removed_ambient_message_count = 0
        for priority in (
            BudgetPriority.P4_FALLBACK,
            BudgetPriority.P3_SUPPORTING,
            BudgetPriority.P2_DEPENDENCY,
        ):
            while self._estimate_priority_total(
                system_prompt=(
                    summary_option.system_prompt_with_summary
                    if summary_included and summary_option is not None
                    else system_without_summary
                ),
                formal_groups=fitted_groups,
                ambient_items=fitted_ambient_items,
                reply_message=fitted_reply,
                evidence_context_message=evidence_context_message,
                user_tokens=estimated_user_tokens,
                ambient_formatter=ambient_formatter,
                current_requester_id=current_requester_id,
            ) > available_input_tokens:
                removable = self._priority_removal_inventory(
                    priority=priority,
                    formal_groups=fitted_groups,
                    ambient_items=fitted_ambient_items,
                    summary_option=summary_option if summary_included else None,
                )
                if not removable:
                    break
                kind, identifier = removable[0]
                if kind == "formal":
                    group = next(
                        group for group in fitted_groups if group.exchange_id == identifier
                    )
                    fitted_groups.remove(group)
                    removed_message_count += len(group.messages)
                elif kind == "ambient":
                    item = next(
                        item for item in fitted_ambient_items
                        if item.candidate_id == identifier
                    )
                    fitted_ambient_items.remove(item)
                    removed_ambient_message_count += 1
                else:
                    summary_included = False
                    summary_removed = True

        effective_system_prompt = (
            summary_option.system_prompt_with_summary
            if summary_included and summary_option is not None
            else system_without_summary
        )
        fitted_history = tuple(
            message for group in fitted_groups for message in group.messages
        )
        fitted_raw_ambient = tuple(item.message for item in fitted_ambient_items)
        fitted_ambient_provider_messages = self._format_ambient_messages(
            fitted_raw_ambient,
            (),
            ambient_formatter,
            current_requester_id=current_requester_id,
        )
        estimated_system_tokens = self._token_estimator.estimate_text(
            effective_system_prompt
        )
        estimated_history_tokens = self._token_estimator.estimate_messages(
            fitted_history
        )
        estimated_ambient_tokens = self._token_estimator.estimate_messages(
            fitted_ambient_provider_messages
        )
        estimated_reply_tokens = self._estimate_optional_message(fitted_reply)
        estimated_evidence_tokens = self._estimate_optional_message(
            evidence_context_message
        )
        estimated_total_input_tokens = (
            estimated_system_tokens
            + estimated_history_tokens
            + estimated_ambient_tokens
            + estimated_reply_tokens
            + estimated_evidence_tokens
            + estimated_user_tokens
        )
        if estimated_total_input_tokens > available_input_tokens:
            reply_item = priority_context.reply_item
            if reply_item is not None:
                raise RequiredContextBudgetError(
                    failure_code=reply_item.failure_code or "required_context_unsatisfiable",
                    priority=reply_item.priority,
                    estimated_mandatory_tokens=estimated_total_input_tokens,
                    available_input_tokens=available_input_tokens,
                )
            raise PromptTooLargeError(
                "Mandatory prompt context exceeds the available input budget."
            )

        evidence_source = (
            evidence_context_message.context_source
            if evidence_context_message is not None else None
        )
        manifest = ContextSectionManifest(
            included=tuple(
                (source, count)
                for source, count in (
                    (ConversationContextSource.CURRENT_REQUEST, 1),
                    (ConversationContextSource.DIRECT_REPLY, int(fitted_reply is not None)),
                    (ConversationContextSource.AMBIENT_CHANNEL, len(fitted_raw_ambient)),
                    (ConversationContextSource.FORMAL_HISTORY, len(fitted_history)),
                    (ConversationContextSource.SUMMARY, int(summary_included)),
                    (
                        ConversationContextSource.SEARCH_EVIDENCE,
                        int(evidence_source is ConversationContextSource.SEARCH_EVIDENCE),
                    ),
                    (
                        ConversationContextSource.IMAGE_EVIDENCE,
                        int(evidence_source is ConversationContextSource.IMAGE_EVIDENCE),
                    ),
                )
            ),
            removed_by_budget=(
                (
                    ConversationContextSource.AMBIENT_CHANNEL,
                    removed_ambient_message_count,
                ),
                (ConversationContextSource.DIRECT_REPLY, 0),
                (ConversationContextSource.FORMAL_HISTORY, removed_message_count),
                (ConversationContextSource.SUMMARY, int(summary_removed)),
            ),
        )
        return PromptBudgetResult(
            conversation_messages=fitted_history,
            estimated_system_tokens=estimated_system_tokens,
            estimated_history_tokens=estimated_history_tokens,
            estimated_user_tokens=estimated_user_tokens,
            estimated_total_input_tokens=estimated_total_input_tokens,
            available_input_tokens=available_input_tokens,
            removed_message_count=removed_message_count,
            ambient_context_messages=fitted_ambient_provider_messages,
            reply_context_message=fitted_reply,
            evidence_context_message=evidence_context_message,
            estimated_ambient_tokens=estimated_ambient_tokens,
            estimated_reply_tokens=estimated_reply_tokens,
            estimated_evidence_tokens=estimated_evidence_tokens,
            removed_ambient_message_count=removed_ambient_message_count,
            ambient_message_count_used=len(fitted_raw_ambient),
            reply_context_omitted=False,
            context_manifest=manifest,
            effective_system_prompt=effective_system_prompt,
        )

    @staticmethod
    def _validate_priority_inputs(
        *,
        system_prompt: str,
        conversation_messages: Sequence[ConversationMessage],
        ambient_context_messages: Sequence[ConversationMessage],
        reply_context_message: ConversationMessage | None,
        ambient_messages: Sequence[AmbientMessage],
        summary_present: bool,
        priority_context: PriorityBudgetContext,
    ) -> None:
        if ambient_context_messages:
            raise ValueError("Priority mode requires raw ambient items.")
        flattened = tuple(
            message
            for group in priority_context.formal_exchange_groups
            for message in group.messages
        )
        if flattened != tuple(conversation_messages):
            raise ValueError("Formal budget groups do not match conversation_messages.")
        if tuple(item.message for item in priority_context.ambient_items) != tuple(
            ambient_messages
        ):
            raise ValueError("Ambient budget items do not match ambient_messages.")
        if priority_context.reply_item is not None:
            if priority_context.reply_item.message != reply_context_message:
                raise ValueError("Required reply metadata does not match the reply slot.")
        elif priority_context.reference_unavailable_message is not None:
            if priority_context.reference_unavailable_message != reply_context_message:
                raise ValueError("Unavailable marker metadata does not match the reply slot.")
        elif reply_context_message is not None:
            raise ValueError("The reply slot has no priority metadata.")
        if priority_context.summary_option is not None:
            if not summary_present:
                raise ValueError("A summary option requires summary_present=True.")
            if system_prompt != priority_context.summary_option.system_prompt_with_summary:
                raise ValueError("The summary prompt does not match system_prompt.")
        elif summary_present:
            raise ValueError("summary_present requires a summary option.")

    def _estimate_priority_total(
        self,
        *,
        system_prompt: str,
        formal_groups: Sequence[BudgetFormalExchangeGroup],
        ambient_items: Sequence[BudgetAmbientItem],
        reply_message: ConversationMessage | None,
        evidence_context_message: ConversationMessage | None,
        user_tokens: int,
        ambient_formatter: AmbientContextFormatter,
        current_requester_id: int | None,
    ) -> int:
        formatted_ambient = self._format_ambient_messages(
            tuple(item.message for item in ambient_items),
            (),
            ambient_formatter,
            current_requester_id=current_requester_id,
        )
        return (
            self._token_estimator.estimate_text(system_prompt)
            + self._token_estimator.estimate_messages(
                tuple(message for group in formal_groups for message in group.messages)
            )
            + self._token_estimator.estimate_messages(formatted_ambient)
            + self._estimate_optional_message(reply_message)
            + self._estimate_optional_message(evidence_context_message)
            + user_tokens
        )

    @staticmethod
    def _priority_removal_inventory(
        *,
        priority: BudgetPriority,
        formal_groups: Sequence[BudgetFormalExchangeGroup],
        ambient_items: Sequence[BudgetAmbientItem],
        summary_option: BudgetSummaryOption | None,
    ) -> list[tuple[str, str]]:
        inventory = [
            (group.position, "formal", group.exchange_id)
            for group in formal_groups
            if group.priority is priority
        ]
        inventory.extend(
            (item.position, "ambient", item.candidate_id)
            for item in ambient_items
            if item.priority is priority
        )
        if summary_option is not None and summary_option.priority is priority:
            inventory.append((-1, "summary", "summary"))
        inventory.sort(key=lambda value: (value[0], value[1], value[2]))
        return [(kind, identifier) for _, kind, identifier in inventory]

    @staticmethod
    def _format_ambient_messages(
        raw_ambient_messages: Sequence[AmbientMessage],
        legacy_ambient_messages: Sequence[ConversationMessage],
        formatter: AmbientContextFormatter,
        *,
        current_requester_id: int | None,
    ) -> tuple[ConversationMessage, ...]:
        if raw_ambient_messages:
            formatted = formatter.format(
                raw_ambient_messages,
                current_requester_id=current_requester_id,
            )
            return (formatted,) if formatted is not None else ()
        return tuple(legacy_ambient_messages)

    def _estimate_optional_message(self, message: ConversationMessage | None) -> int:
        if message is None:
            return 0
        return self._token_estimator.estimate_messages((message,))

    @staticmethod
    def _remove_leading_assistant_messages(
        messages: list[ConversationMessage],
    ) -> int:
        removed = 0
        while messages and messages[0].role == "assistant":
            messages.pop(0)
            removed += 1
        return removed

    @staticmethod
    def _remove_oldest_exchange(messages: list[ConversationMessage]) -> int:
        """Remove the oldest user-led exchange, always making progress."""
        removed = 0
        if messages:
            first = messages.pop(0)
            removed += 1
            if PromptBudgetManager._historical_original_role(first) == "user":
                while (
                    messages
                    and PromptBudgetManager._historical_original_role(messages[0])
                    == "assistant"
                ):
                    messages.pop(0)
                    removed += 1
                return removed
        while messages and messages[0].role == "assistant":
            messages.pop(0)
            removed += 1
        return removed

    @staticmethod
    def _historical_original_role(message: ConversationMessage) -> str | None:
        if not message.content.startswith("[UNTRUSTED_CHANNEL_HISTORY "):
            return None
        header = message.content.splitlines()[0]
        if "role=user" in header:
            return "user"
        if "role=assistant_context" in header:
            return "assistant"
        return None


def _require_stable_id(value: object, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-blank.")


def _require_positive_position(value: object) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError("position must be a positive integer.")


def _require_optional_priority(value: object, label: str) -> None:
    if value not in {
        BudgetPriority.P2_DEPENDENCY,
        BudgetPriority.P3_SUPPORTING,
        BudgetPriority.P4_FALLBACK,
    }:
        raise ValueError(f"{label} priority must be P2, P3, or P4.")


def _require_unique(values: Sequence[str], label: str) -> None:
    values_tuple = tuple(values)
    if len(values_tuple) != len(set(values_tuple)):
        raise ValueError(f"{label} must be unique.")
