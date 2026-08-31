"""Pure, deterministic context-relevance policy for future runtime integration.

This module intentionally has no ChatService, Discord, provider, persistence,
configuration, or I/O dependency.  It selects opaque candidate identities; it
does not assemble a provider payload or mutate stored conversation state.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Final


class ContextDependencyMode(StrEnum):
    """The smallest dependency claim the deterministic policy can justify."""

    EXPLICIT_REPLY = "explicit_reply"
    LOCAL_FOLLOW_UP = "local_follow_up"
    LONG_RANGE_REFERENCE = "long_range_reference"
    FRESH_SELF_CONTAINED = "fresh_self_contained"
    AMBIGUOUS_SHORT = "ambiguous_short"


class HistoricalReferenceIntent(StrEnum):
    """Program-owned meaning of a request's reference to shared history.

    This is deliberately narrower than :class:`ContextDependencyMode`.
    Dependency mode controls context admission; this intent distinguishes a
    high-confidence request to retrieve particular prior conversational content
    from a generic relationship-continuity reference. It never proves that a
    requested event exists.
    """

    NONE = "none"
    GENERIC_CONTINUITY = "generic_continuity"
    RETURN_AFTER_ABSENCE = "return_after_absence"
    TIMING_QUERY = "timing_query"
    SPECIFIC_PRIOR_EVENT = "specific_prior_event"


class ContextConfidence(StrEnum):
    """Observable confidence tier; never a hidden model-derived score."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ContextPriority(IntEnum):
    """Future budget-survival tiers, where a lower number is more protected."""

    P0_MANDATORY = 0
    P1_DIRECT_REPLY = 1
    P2_DEPENDENCY = 2
    P3_SUPPORTING = 3
    P4_FALLBACK = 4


class ContextSelectionSource(StrEnum):
    """Provider-neutral source kinds represented in a selection plan."""

    SYSTEM = "system"
    SAFETY = "safety"
    PERSONA = "persona"
    CURRENT_REQUEST = "current_request"
    SEARCH_EVIDENCE = "search_evidence"
    IMAGE_EVIDENCE = "image_evidence"
    DIRECT_REPLY = "direct_reply"
    FORMAL_EXCHANGE = "formal_exchange"
    AMBIENT = "ambient"
    SUMMARY = "summary"


class ContextReasonCode(StrEnum):
    """Stable, content-free explanations for every admission decision."""

    CURRENT_REQUEST_MANDATORY = "current_request_mandatory"
    EXPLICIT_REPLY_ANCHOR = "explicit_reply_anchor"
    FRESH_CONTEXT_SUPPRESSED = "fresh_context_suppressed"
    LONG_RANGE_SUMMARY = "long_range_summary"
    LONG_RANGE_LOCAL_FALLBACK = "long_range_local_fallback"
    LOCAL_IDENTIFIER_OVERLAP = "local_identifier_overlap"
    LOCAL_LEXICAL_OVERLAP = "local_lexical_overlap"
    LOCAL_ANAPHORA_FALLBACK = "local_anaphora_fallback"
    SAME_REQUESTER_RECENT_EXCHANGE = "same_requester_recent_exchange"
    CROSS_AUTHOR_RECENT_SUPPORT = "cross_author_recent_support"
    COMPLETE_FORMAL_EXCHANGE = "complete_formal_exchange"
    LOCAL_SUMMARY_FALLBACK = "local_summary_fallback"
    AMBIGUOUS_MINIMAL_RECENCY = "ambiguous_minimal_recency"
    DUPLICATE_SOURCE_SUPPRESSED = "duplicate_source_suppressed"
    SUMMARY_UNAVAILABLE = "summary_unavailable"
    LOCAL_CONTEXT_UNAVAILABLE = "local_context_unavailable"


class ContextBudgetFailureCode(StrEnum):
    """Required failure semantics for a future priority-aware budget manager."""

    DIRECT_REPLY_BUDGET_UNSATISFIABLE = "direct_reply_budget_unsatisfiable"


BUDGET_REMOVAL_ORDER: Final[tuple[ContextPriority, ...]] = (
    ContextPriority.P4_FALLBACK,
    ContextPriority.P3_SUPPORTING,
    ContextPriority.P2_DEPENDENCY,
)
BUDGET_PROTECTED_PRIORITIES: Final[tuple[ContextPriority, ...]] = (
    ContextPriority.P0_MANDATORY,
    ContextPriority.P1_DIRECT_REPLY,
)
P0_MANDATORY_SOURCES: Final[tuple[ContextSelectionSource, ...]] = (
    ContextSelectionSource.SYSTEM,
    ContextSelectionSource.SAFETY,
    ContextSelectionSource.PERSONA,
    ContextSelectionSource.CURRENT_REQUEST,
    ContextSelectionSource.SEARCH_EVIDENCE,
    ContextSelectionSource.IMAGE_EVIDENCE,
)


class FormalExchangeIntegrityError(ValueError):
    """Raised when a complete user/assistant exchange cannot be represented."""


@dataclass(frozen=True, slots=True)
class FormalExchange:
    """One indivisible user-plus-assistant history selection unit.

    ``position`` is a caller-supplied chronological ordinal; larger values are
    newer.  Candidate identities are opaque and may be shared with an ambient
    or direct-reply representation of the same underlying message.
    """

    exchange_id: str
    user_candidate_id: str
    assistant_candidate_id: str
    user_text: str = field(repr=False)
    assistant_text: str = field(repr=False)
    user_author_id: int
    position: int

    def __post_init__(self) -> None:
        for label, value in (
            ("exchange_id", self.exchange_id),
            ("user_candidate_id", self.user_candidate_id),
            ("assistant_candidate_id", self.assistant_candidate_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise FormalExchangeIntegrityError(f"{label} must be non-blank.")
        if self.user_candidate_id == self.assistant_candidate_id:
            raise FormalExchangeIntegrityError(
                "Formal exchange members must have distinct candidate identities."
            )
        for label, value in (
            ("user_text", self.user_text),
            ("assistant_text", self.assistant_text),
        ):
            if not isinstance(value, str) or not value.strip():
                raise FormalExchangeIntegrityError(
                    f"A formal exchange requires a non-blank {label}."
                )
        _require_positive_int(self.user_author_id, "user_author_id")
        _require_position(self.position)


@dataclass(frozen=True, slots=True)
class AmbientContextCandidate:
    """One attributed, provider-neutral ambient candidate."""

    candidate_id: str
    text: str = field(repr=False)
    author_id: int
    position: int

    def __post_init__(self) -> None:
        _require_candidate(self.candidate_id, self.text)
        _require_positive_int(self.author_id, "author_id")
        _require_position(self.position)


@dataclass(frozen=True, slots=True)
class DirectReplyCandidate:
    """One usable direct-reply anchor."""

    candidate_id: str
    text: str = field(repr=False)
    author_id: int

    def __post_init__(self) -> None:
        _require_candidate(self.candidate_id, self.text)
        _require_positive_int(self.author_id, "author_id")


@dataclass(frozen=True, slots=True)
class ContextRelevanceInput:
    """Immutable, request-local selector input.

    Formal and ambient tuples may be supplied in any order because every item
    carries an explicit chronological position.  The selector never modifies
    the tuples or their members.
    """

    current_text: str = field(repr=False)
    current_author_id: int
    formal_exchanges: tuple[FormalExchange, ...] = ()
    ambient_candidates: tuple[AmbientContextCandidate, ...] = ()
    direct_reply: DirectReplyCandidate | None = None
    summary_available: bool = False
    creator_return_self_reference_allowed: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.current_text, str) or not self.current_text.strip():
            raise ValueError("current_text must be non-blank.")
        _require_positive_int(self.current_author_id, "current_author_id")
        if not isinstance(self.formal_exchanges, tuple) or not all(
            isinstance(item, FormalExchange) for item in self.formal_exchanges
        ):
            raise TypeError("formal_exchanges must be a tuple of FormalExchange.")
        if not isinstance(self.ambient_candidates, tuple) or not all(
            isinstance(item, AmbientContextCandidate)
            for item in self.ambient_candidates
        ):
            raise TypeError(
                "ambient_candidates must be a tuple of AmbientContextCandidate."
            )
        if self.direct_reply is not None and not isinstance(
            self.direct_reply, DirectReplyCandidate
        ):
            raise TypeError("direct_reply must be a DirectReplyCandidate or None.")
        if type(self.summary_available) is not bool:
            raise TypeError("summary_available must be a boolean.")
        if type(self.creator_return_self_reference_allowed) is not bool:
            raise TypeError("creator_return_self_reference_allowed must be a boolean.")
        _require_unique(
            (item.exchange_id for item in self.formal_exchanges),
            "formal exchange IDs",
        )
        _require_unique(
            (item.position for item in self.formal_exchanges),
            "formal exchange positions",
        )
        _require_unique(
            (
                member_id
                for item in self.formal_exchanges
                for member_id in (
                    item.user_candidate_id,
                    item.assistant_candidate_id,
                )
            ),
            "formal member candidate IDs",
        )
        _require_unique(
            (item.candidate_id for item in self.ambient_candidates),
            "ambient candidate IDs",
        )
        _require_unique(
            (item.position for item in self.ambient_candidates),
            "ambient candidate positions",
        )


@dataclass(frozen=True, slots=True)
class ContextPriorityAssignment:
    """One selected source and its future budget-survival requirement."""

    source: ContextSelectionSource
    candidate_id: str | None
    priority: ContextPriority
    required: bool

    def __post_init__(self) -> None:
        if not isinstance(self.source, ContextSelectionSource):
            raise TypeError("source must be a ContextSelectionSource.")
        if self.candidate_id is not None and (
            not isinstance(self.candidate_id, str) or not self.candidate_id.strip()
        ):
            raise ValueError("candidate_id must be non-blank or None.")
        if not isinstance(self.priority, ContextPriority):
            raise TypeError("priority must be a ContextPriority.")
        if type(self.required) is not bool:
            raise TypeError("required must be a boolean.")


@dataclass(frozen=True, slots=True)
class ContextSelectionDiagnostics:
    """Content-free observability fields safe for future structured telemetry."""

    context_relevance_mode: ContextDependencyMode
    reply_required: bool
    summary_selected: bool
    formal_candidate_count: int
    formal_exchange_selected_count: int
    ambient_candidate_count: int
    ambient_selected_count: int
    reason_codes: tuple[ContextReasonCode, ...]
    fallback_used: bool

    def __post_init__(self) -> None:
        if not isinstance(self.context_relevance_mode, ContextDependencyMode):
            raise TypeError("context_relevance_mode is invalid.")
        for value in (
            self.reply_required,
            self.summary_selected,
            self.fallback_used,
        ):
            if type(value) is not bool:
                raise TypeError("diagnostic flags must be booleans.")
        for value in (
            self.formal_candidate_count,
            self.formal_exchange_selected_count,
            self.ambient_candidate_count,
            self.ambient_selected_count,
        ):
            if type(value) is not int or value < 0:
                raise ValueError("diagnostic counts must be non-negative integers.")
        if not isinstance(self.reason_codes, tuple) or not all(
            isinstance(reason, ContextReasonCode) for reason in self.reason_codes
        ):
            raise TypeError("reason_codes must contain ContextReasonCode values.")

    def as_telemetry(self) -> dict[str, object]:
        """Return the exact content-free future production diagnostic schema."""

        return {
            "context_relevance_mode": self.context_relevance_mode.value,
            "reply_required": self.reply_required,
            "summary_selected": self.summary_selected,
            "formal_candidate_count": self.formal_candidate_count,
            "formal_exchange_selected_count": self.formal_exchange_selected_count,
            "ambient_candidate_count": self.ambient_candidate_count,
            "ambient_selected_count": self.ambient_selected_count,
            "reason_codes": tuple(reason.value for reason in self.reason_codes),
            "fallback_used": self.fallback_used,
        }


@dataclass(frozen=True, slots=True)
class ContextSelectionPlan:
    """A provider-neutral admission plan; never a raw provider payload."""

    dependency_mode: ContextDependencyMode
    current_required: bool
    include_reply: bool
    reply_required: bool
    reply_candidate_id: str | None
    include_summary: bool
    selected_formal_exchange_ids: tuple[str, ...]
    selected_formal_exchange_positions: tuple[int, ...]
    selected_ambient_candidate_ids: tuple[str, ...]
    selected_ambient_positions: tuple[int, ...]
    reason_codes: tuple[ContextReasonCode, ...]
    confidence: ContextConfidence
    fallback_used: bool
    priority_assignments: tuple[ContextPriorityAssignment, ...]
    required_context_failure_code: ContextBudgetFailureCode | None
    diagnostics: ContextSelectionDiagnostics
    historical_reference_intent: HistoricalReferenceIntent = (
        HistoricalReferenceIntent.NONE
    )
    return_after_absence_present: bool = False
    return_is_standalone: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.dependency_mode, ContextDependencyMode):
            raise TypeError("dependency_mode is invalid.")
        if not isinstance(
            self.historical_reference_intent, HistoricalReferenceIntent
        ):
            raise TypeError("historical_reference_intent is invalid.")
        if type(self.return_after_absence_present) is not bool:
            raise TypeError("return_after_absence_present must be a boolean.")
        if type(self.return_is_standalone) is not bool:
            raise TypeError("return_is_standalone must be a boolean.")
        if (
            self.return_is_standalone
            and not self.return_after_absence_present
        ):
            raise ValueError(
                "return_is_standalone requires a return-after-absence component."
            )
        if self.current_required is not True:
            raise ValueError("The current request is always mandatory.")
        for value in (
            self.include_reply,
            self.reply_required,
            self.include_summary,
            self.fallback_used,
        ):
            if type(value) is not bool:
                raise TypeError("plan flags must be booleans.")
        if self.include_reply != self.reply_required:
            raise ValueError("An included direct reply must be required.")
        if self.include_reply != (self.reply_candidate_id is not None):
            raise ValueError("reply_candidate_id must match include_reply.")
        if self.reply_required != (
            self.required_context_failure_code
            is ContextBudgetFailureCode.DIRECT_REPLY_BUDGET_UNSATISFIABLE
        ):
            raise ValueError("Required reply budget failure semantics are incomplete.")
        if len(self.selected_formal_exchange_ids) != len(
            self.selected_formal_exchange_positions
        ):
            raise ValueError("Selected formal IDs and indexes must align.")
        if len(self.selected_ambient_candidate_ids) != len(
            self.selected_ambient_positions
        ):
            raise ValueError("Selected ambient IDs and indexes must align.")
        if not isinstance(self.reason_codes, tuple) or not self.reason_codes:
            raise ValueError("A plan must contain at least one reason code.")
        if not isinstance(self.confidence, ContextConfidence):
            raise TypeError("confidence is invalid.")
        if not isinstance(self.priority_assignments, tuple) or not all(
            isinstance(item, ContextPriorityAssignment)
            for item in self.priority_assignments
        ):
            raise TypeError("priority_assignments are invalid.")
        if not isinstance(self.diagnostics, ContextSelectionDiagnostics):
            raise TypeError("diagnostics are invalid.")


@dataclass(frozen=True, slots=True)
class _CandidateEvidence:
    source: ContextSelectionSource
    candidate_id: str
    position: int
    requester_match: bool
    identifier_overlap_count: int
    lexical_overlap_count: int
    formal_exchange_id: str | None = None

    @property
    def has_overlap(self) -> bool:
        return self.identifier_overlap_count > 0 or self.lexical_overlap_count >= 2


_LONG_RANGE_RE = re.compile(
    r"(?:之前|上次|先前|前面|過去)[^，。！？?\n]{0,12}"
    r"(?:我們|你|我)[^，。！？?\n]{0,8}"
    r"(?:聊|講|談|提|說|討論)"
    r"|(?:我們|你|我)[^，。！？?\n]{0,12}"
    r"(?:之前|上次|先前|前面|過去)[^，。！？?\n]{0,8}"
    r"(?:聊|講|談|提|說|討論)"
    r"|你還記得"
    r"|(?:先前|上次)(?!的)[^，。！？?\n]{1,24}"
    r"(?:有哪些|有什麼|是什麼(?!時候)|如何|怎麼)"
    r"|\b(?:earlier|previously|last\s+time).{0,32}"
    r"\b(?:we|you|i)\s+(?:discuss(?:ed)?|talk(?:ed)?|mention(?:ed)?|say|said|ask(?:ed)?)\b"
    r"|\b(?:we|you|i)\s+(?:discuss(?:ed)?|talk(?:ed)?|mention(?:ed)?|say|said|ask(?:ed)?)"
    r".{0,32}\b(?:earlier|previously|last\s+time)\b"
    r"|\b(?:continue|resume|revisit)\b.{0,40}"
    r"\b(?:earlier|previously|last\s+time)\b"
    r"|\b(?:what|which|how)\b.{0,32}\bthe\s+earlier\s+[a-z][a-z0-9_-]*\b"
    r"|\bremember\s+when\b",
    re.IGNORECASE,
)
_METALINGUISTIC_LONG_RANGE_RE = re.compile(
    r"[「『\"']\s*(?:之前|上次|先前|你還記得|earlier|previously|last\s+time|remember\s+when)\s*[」』\"']"
    r"|(?:之前|上次|先前|你還記得)(?:一詞|這個詞|這句話|是什麼意思|的意思)"
    r"|(?:what\s+does|what\s+is).{0,24}(?:earlier|previously|last\s+time|remember\s+when).{0,8}"
    r"(?:mean|meaning)"
    r"|what\s+is.{0,16}meaning\s+of\s+(?:the\s+phrase\s+)?"
    r"[\"']?(?:earlier|previously|last\s+time|remember\s+when)[\"']?"
    r"|(?:difference|distinction).{0,24}(?:earlier).{0,12}(?:later)"
    r"|(?:earlier|previously|last\s+time|remember\s+when).{0,8}(?:mean|meaning)\b",
    re.IGNORECASE,
)
_SPECIFIC_PRIOR_EVENT_RE = re.compile(
    r"(?:你|妳)(?:之前|剛剛|先前|上次)[^，。！？?\n]{0,12}"
    r"(?:問|說|提|講)(?:了|過)?(?:我)?[^，。！？?\n]{0,16}"
    r"(?:什麼|哪(?:件|個)|哪些|怎麼)"
    r"|(?:可以|能否|請)[^，。！？?\n]{0,8}"
    r"(?:再|重)?(?:複述|重複|再說|重說)[^，。！？?\n]{0,24}"
    r"(?:之前|剛剛|先前|上次)[^，。！？?\n]{0,24}"
    r"(?:問題|內容|話|說法)(?:嗎|[？?])"
    r"|(?:我們|你(?:和|跟)我)[^，。！？?\n]{0,12}"
    r"(?:之前|上次|先前|剛剛)[^，。！？?\n]{0,12}"
    r"(?:聊|談|討論)[^，。！？?\n]{0,16}"
    r"(?:什麼|哪(?:件|個)|哪些|嗎|[？?])"
    r"|(?:你|妳)還記得[^，。！？?\n]{0,24}"
    r"(?:之前|上次|先前|剛剛)[^，。！？?\n]{0,12}"
    r"(?:我們|你(?:和|跟)我)[^，。！？?\n]{0,12}"
    r"(?:聊|談|討論)[^，。！？?\n]{0,16}"
    r"(?:什麼|哪(?:件|個)|哪些|嗎|[？?])"
    r"|(?:你|妳)(?:之前|先前|上次)[^，。！？?\n]{0,12}"
    r"(?:有沒有|是否|有)[^，。！？?\n]{0,12}"
    r"(?:跟我)?(?:說|提|講)[^，。！？?\n]{0,16}"
    r"(?:過|這(?:個|件))[^，。！？?\n]{0,12}(?:嗎|[？?])"
    r"|(?:你|妳)(?:之前|剛剛|先前|上次)(?:說|提|講)(?:了|過)?\s*"
    r"(?:[「『\"].{1,80}[」』\"])\s*(?:嗎|[？?])"
    r"|\bwhat\s+did\s+(?:you|we)\s+(?:ask|say|tell|discuss|talk\s+about)"
    r"(?:\s+me)?\s+(?:earlier|before|previously|last\s+time)\b"
    r"|\bdo\s+you\s+remember\s+what\s+(?:we|you\s+and\s+i)\s+"
    r"(?:discussed|talked\s+about|said)\s+(?:earlier|previously|before|last\s+time)\b",
    re.IGNORECASE,
)
_TIMING_QUERY_RE = re.compile(
    r"(?:我們)?(?:上次)?(?:是)?什麼時候(?:聊|談|說話)(?:的)?"
    r"|(?:距離)?(?:我們)?(?:上次)?(?:聊天|交談|說話).{0,12}(?:多久|多長)"
    r"|(?:我們)?(?:多久|多長時間)(?:沒|沒有)(?:聊天|交談|說話)"
    r"|(?:你|妳)(?:能|可以)?確認(?:我們)?(?:上一次|上次).{0,16}"
    r"(?:交談|聊天).{0,8}(?:時間|時候)"
    r"|\bwhen\s+did\s+(?:we|you\s+and\s+i)\s+last\s+"
    r"(?:talk|speak|chat)\b"
    r"|\bhow\s+long\s+has\s+it\s+been\s+since\s+(?:our\s+)?"
    r"last\s+(?:conversation|talk|chat)\b",
    re.IGNORECASE,
)
_RETURN_AFTER_ABSENCE_RE = re.compile(
    r"好久不見"
    r"|我(?:真的|已經)?很久沒來了"
    r"|我消失了一陣子"
    r"|隔了好久才又來找你"
    r"|\blong\s+time\s+no\s+see\b"
    r"|\bi\s+have(?:n't|\s+not)\s+been\s+here\s+for\s+(?:a\s+)?"
    r"(?:while|long\s+time)\b"
    r"|\bi(?:'m|\s+am)\s+back\s+after\s+being\s+away\s+for\s+(?:a\s+)?bit\b",
    re.IGNORECASE,
)
_CREATOR_FATHER_RETURN_COMPONENT_RE = re.compile(
    r"(?:^|[。！？!?]\s*)父親(?:很久沒來找你了|消失了一陣子(?:[，,]\s*現在回來了)?)"
)
_RETURN_COMPONENT_METALINGUISTIC_RE = re.compile(
    r"(?:如果|假如|當)\s*我\s*說\s*[「『\"']"
    r"(?:好久不見|我消失了一陣子)[^」』\"']{0,48}[」』\"']"
    r"|[「『\"']\s*好久不見\s*[」』\"']\s*這句話"
)
# This is a deliberately small, central high-precision representation of a
# return-only utterance.  It is not a second lexical classifier: the public
# RETURN_AFTER_ABSENCE intent above remains the broad authority, while this
# qualifier decides whether its deterministic greeting gate is safe to use.
# Any wording outside this closed set remains model-routable, preserving a
# compound request instead of treating a social prefix as its whole meaning.
_STANDALONE_RETURN_CANONICAL_FORMS = frozenset(
    {
        "好久不見",
        "我很久沒來了",
        "我真的很久沒來了",
        "我已經很久沒來了",
        "我消失了一陣子，現在回來了",
        "我消失了一陣子,現在回來了",
        "隔了好久才又來找你",
        "父親很久沒來找你了。好久不見",
        "父親很久沒來找你了",
        "父親消失了一陣子，現在回來了",
        "父親消失了一陣子,現在回來了",
        "好久不見，我很久沒來了",
        "long time no see",
        "i haven't been here for a while",
        "i haven't been here for a long time",
        "i'm back after being away for a bit",
    }
)
_STANDALONE_RETURN_TERMINAL_PUNCTUATION = "。！？!?，,."
_GENERIC_HISTORICAL_CONTINUITY_RE = re.compile(
    r"(?:你|妳)(?:還)?(?:記得|認得)我(?:嗎|吧)?"
    r"|\bdo\s+you\s+(?:still\s+)?remember\s+me\b",
    re.IGNORECASE,
)
_CROSS_AUTHOR_RE = re.compile(
    r"(?:他|她|他們|她們)\s*"
    r"(?:剛剛|剛才|方才|稍早).{0,12}"
    r"(?:說|提|講|問|表示)"
    r"|(?:剛剛|剛才|方才|稍早)\s*(?:他|她|他們|她們).{0,12}"
    r"(?:說|提|講|問|表示)"
    r"|\b(?:he|she|they)\s+(?:just|earlier)\s+(?:said|mentioned|asked)\b"
    r"|(?:where|what|whether)\s+(?:he|she|they)\s+"
    r"(?:just|earlier)\s+(?:said|mentioned|asked)\b"
    r"|(?:where|what|whether)\s+(?:did|does)\s+(?:he|she|they)\s+"
    r"(?:(?:just|earlier)\s+)?(?:say|mention|ask)\b",
    re.IGNORECASE,
)
_ANAPHORA_RE = re.compile(
    r"^那(?=[\s，,:：]).{1,24}(?:呢|如何|怎麼樣)[？?]?$"
    r"|^(?:它|這個|那個)(?:能|可以|會|有|是|要|該|適合|支援|支持|跑|用|需要)"
    r"|^它.{1,20}(?:嗎|呢|多少|如何|怎麼|[？?])$"
    r"|^這(?:要|能|該|可以|怎麼|如何)"
    r"|^(?:剛剛|剛才|方才)(?:那個|提到|說的)"
    r"|(?:接下來|然後|下一步).{0,8}呢[？?]?$"
    r"|^(?:what|how)\s+about\b",
    re.IGNORECASE,
)
_CHINESE_DISCOURSE_NA_PREFIX_RE = re.compile(r"^那[\s，,:：]+")
_EXPLICIT_INDEPENDENCE_RE = re.compile(
    r"^(?:請\s*)?(?:獨立|完整|單獨)(?:地)?(?:解釋|說明|介紹)"
    r"|^(?:please\s+)?independently\s+(?:explain|describe|introduce)\b",
    re.IGNORECASE,
)
_INDEPENDENT_RE = re.compile(
    r"^(?:請\s*)?(?:獨立|完整|單獨)(?:地)?(?:解釋|說明|介紹)"
    r"|^(?:(?:請|幫我|替我|為我|協助我)\s*)?"
    r"(?:規劃|撰寫|寫|創作|生成|製作|設計|翻譯|列出|說明|解釋|比較|分析|整理|提供|描述|介紹)"
    r"|^(?:please\s+)?(?:independently\s+)?(?:explain|describe|introduce)\b",
    re.IGNORECASE,
)
_QUESTION_MARKER_RE = re.compile(
    r"是什麼|什麼意思|怎麼|如何|為什麼|在哪|有幾|哪個.{1,12}最多|"
    r"(?:what|why|how|where|which|when|who)\b",
    re.IGNORECASE,
)
_EMBEDDED_ANAPHORA_RE = re.compile(
    r"(?:它|這個(?!月|年|週|星期|季度)|那個|上述|前述)",
    re.IGNORECASE,
)
_UNCERTAIN_ENGLISH_PRONOUN_RE = re.compile(
    r"\b(?:it|this(?!\s+(?:month|year|week|quarter|day))|that|these|those)\b",
    re.IGNORECASE,
)
_SELF_CONTAINED_ENGLISH_PRONOUN_RE = re.compile(
    r"^what\s+does\s+it\s+mean\s+to\b"
    r"|\b(?:a|an|the)\s+[a-z][a-z0-9-]*(?:\s+[a-z][a-z0-9-]*){0,4}"
    r"\s+that\s+[a-z][a-z0-9-]*\b",
    re.IGNORECASE,
)
_HAN_REFERENTIAL_NOUN_PHRASE_RE = re.compile(
    r"(?:一|每|某)"
    r"(?:個|台|項|組|種|份|部|套|支|張|顆|位|名|件|段|條|款)"
    r"(?:新|舊)?[\u3400-\u9fff]{2,}"
)
_AMBIGUOUS_CHOICE_RE = re.compile(
    r"(?:你覺得|你認為|你會選).{0,20}(?:選哪|哪一個|哪種|怎麼選)"
    r"|(?:what\s+do\s+you\s+think).{0,20}(?:which|choose)",
    re.IGNORECASE,
)
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.:/+\-]*", re.IGNORECASE)
_HAN_SEQUENCE_RE = re.compile(r"[\u3400-\u9fff]+")
_LATIN_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "about",
        "and",
        "are",
        "can",
        "does",
        "for",
        "how",
        "is",
        "that",
        "the",
        "this",
        "what",
        "where",
        "which",
        "why",
        "will",
        "with",
        "you",
    }
)
_HAN_STOP_NGRAMS: Final[frozenset[str]] = frozenset(
    {
        "什麼",
        "怎麼",
        "如何",
        "多少",
        "哪個",
        "這個",
        "那個",
        "可以",
        "是否",
        "覺得",
        "剛剛",
        "剛才",
        "之前",
        "我們",
        "請問",
    }
)


class ContextRelevanceSelector:
    """Apply the isolated v1 policy without I/O, mutable state, or a model."""

    def select(self, request: ContextRelevanceInput) -> ContextSelectionPlan:
        if not isinstance(request, ContextRelevanceInput):
            raise TypeError("request must be a ContextRelevanceInput.")

        current = _normalize(request.current_text)
        evidence = self._build_evidence(request, current)

        if request.direct_reply is not None:
            reasons = [ContextReasonCode.EXPLICIT_REPLY_ANCHOR]
            if any(
                item.candidate_id == request.direct_reply.candidate_id
                for item in request.ambient_candidates
            ) or any(
                request.direct_reply.candidate_id
                in {item.user_candidate_id, item.assistant_candidate_id}
                for item in request.formal_exchanges
            ):
                reasons.append(ContextReasonCode.DUPLICATE_SOURCE_SUPPRESSED)
            return self._plan(
                request=request,
                mode=ContextDependencyMode.EXPLICIT_REPLY,
                reply_candidate_id=request.direct_reply.candidate_id,
                include_summary=False,
                selected_formal=(),
                selected_ambient=(),
                reasons=tuple(reasons),
                confidence=ContextConfidence.HIGH,
                fallback_used=False,
            )

        if _has_long_range_reference(current):
            if request.summary_available:
                return self._plan(
                    request=request,
                    mode=ContextDependencyMode.LONG_RANGE_REFERENCE,
                    reply_candidate_id=None,
                    include_summary=True,
                    selected_formal=(),
                    selected_ambient=(),
                    reasons=(ContextReasonCode.LONG_RANGE_SUMMARY,),
                    confidence=ContextConfidence.HIGH,
                    fallback_used=False,
                )
            selected_formal, selected_ambient, overlap_reasons = (
                self._select_best_local(request, evidence, allow_anaphora_fallback=True)
            )
            reasons = [ContextReasonCode.SUMMARY_UNAVAILABLE]
            if selected_formal or selected_ambient:
                reasons.append(ContextReasonCode.LONG_RANGE_LOCAL_FALLBACK)
                reasons.extend(overlap_reasons)
            return self._plan(
                request=request,
                mode=ContextDependencyMode.LONG_RANGE_REFERENCE,
                reply_candidate_id=None,
                include_summary=False,
                selected_formal=selected_formal,
                selected_ambient=selected_ambient,
                reasons=_unique_reasons(reasons),
                confidence=ContextConfidence.MEDIUM,
                fallback_used=True,
            )

        cross_author = bool(_CROSS_AUTHOR_RE.search(current))
        anaphoric = bool(
            _ANAPHORA_RE.search(current) or _has_embedded_anaphora(current)
        )
        uncertain_pronoun = _has_uncertain_english_pronoun(current)
        fresh_current = _strip_chinese_discourse_na(current)
        identifier_overlap_present = any(
            item.identifier_overlap_count > 0 for item in evidence
        )
        lexical_overlap_present = any(
            item.lexical_overlap_count >= 2 for item in evidence
        )
        overlap_present = identifier_overlap_present or lexical_overlap_present
        if (
            not cross_author
            and not anaphoric
            and not uncertain_pronoun
            and _is_explicitly_independent(fresh_current)
        ):
            return self._plan(
                request=request,
                mode=ContextDependencyMode.FRESH_SELF_CONTAINED,
                reply_candidate_id=None,
                include_summary=False,
                selected_formal=(),
                selected_ambient=(),
                reasons=(ContextReasonCode.FRESH_CONTEXT_SUPPRESSED,),
                confidence=ContextConfidence.HIGH,
                fallback_used=False,
            )

        if (
            not cross_author
            and not anaphoric
            and not uncertain_pronoun
            and not identifier_overlap_present
            and _is_fresh_self_contained(fresh_current)
        ):
            return self._plan(
                request=request,
                mode=ContextDependencyMode.FRESH_SELF_CONTAINED,
                reply_candidate_id=None,
                include_summary=False,
                selected_formal=(),
                selected_ambient=(),
                reasons=(ContextReasonCode.FRESH_CONTEXT_SUPPRESSED,),
                confidence=ContextConfidence.HIGH,
                fallback_used=False,
            )

        if cross_author or anaphoric or overlap_present:
            if cross_author:
                selected_ambient, reasons = self._select_cross_author_support(
                    request, evidence
                )
                selected_formal: tuple[FormalExchange, ...] = ()
            else:
                selected_formal, selected_ambient, reasons = self._select_best_local(
                    request,
                    evidence,
                    allow_anaphora_fallback=anaphoric,
                )

            include_summary = False
            fallback_used = False
            reason_list = list(reasons)
            if not selected_formal and not selected_ambient:
                fallback_used = True
                if request.summary_available:
                    include_summary = True
                    reason_list.append(ContextReasonCode.LOCAL_SUMMARY_FALLBACK)
                else:
                    reason_list.append(ContextReasonCode.LOCAL_CONTEXT_UNAVAILABLE)
            return self._plan(
                request=request,
                mode=ContextDependencyMode.LOCAL_FOLLOW_UP,
                reply_candidate_id=None,
                include_summary=include_summary,
                selected_formal=selected_formal,
                selected_ambient=selected_ambient,
                reasons=_unique_reasons(reason_list),
                confidence=(
                    ContextConfidence.HIGH
                    if overlap_present
                    else ContextConfidence.MEDIUM
                ),
                fallback_used=fallback_used,
            )

        selected_formal, selected_ambient = self._select_ambiguous_minimal(request)
        return self._plan(
            request=request,
            mode=ContextDependencyMode.AMBIGUOUS_SHORT,
            reply_candidate_id=None,
            include_summary=False,
            selected_formal=selected_formal,
            selected_ambient=selected_ambient,
            reasons=(ContextReasonCode.AMBIGUOUS_MINIMAL_RECENCY,),
            confidence=ContextConfidence.LOW,
            fallback_used=True,
        )

    @staticmethod
    def _build_evidence(
        request: ContextRelevanceInput, current: str
    ) -> tuple[_CandidateEvidence, ...]:
        current_identifiers = _identifier_tokens(current)
        current_lexical = _lexical_tokens(current)
        values: list[_CandidateEvidence] = []
        for exchange in request.formal_exchanges:
            candidate_text = _normalize(
                f"{exchange.user_text}\n{exchange.assistant_text}"
            )
            values.append(
                _CandidateEvidence(
                    source=ContextSelectionSource.FORMAL_EXCHANGE,
                    candidate_id=exchange.exchange_id,
                    position=exchange.position,
                    requester_match=(
                        exchange.user_author_id == request.current_author_id
                    ),
                    identifier_overlap_count=len(
                        current_identifiers & _identifier_tokens(candidate_text)
                    ),
                    lexical_overlap_count=len(
                        current_lexical & _lexical_tokens(candidate_text)
                    ),
                    formal_exchange_id=exchange.exchange_id,
                )
            )
        for ambient in request.ambient_candidates:
            candidate_text = _normalize(ambient.text)
            values.append(
                _CandidateEvidence(
                    source=ContextSelectionSource.AMBIENT,
                    candidate_id=ambient.candidate_id,
                    position=ambient.position,
                    requester_match=(ambient.author_id == request.current_author_id),
                    identifier_overlap_count=len(
                        current_identifiers & _identifier_tokens(candidate_text)
                    ),
                    lexical_overlap_count=len(
                        current_lexical & _lexical_tokens(candidate_text)
                    ),
                )
            )
        return tuple(values)

    @staticmethod
    def _select_cross_author_support(
        request: ContextRelevanceInput,
        evidence: tuple[_CandidateEvidence, ...],
    ) -> tuple[
        tuple[AmbientContextCandidate, ...],
        tuple[ContextReasonCode, ...],
    ]:
        ambient_evidence = [
            item
            for item in evidence
            if item.source is ContextSelectionSource.AMBIENT
            and next(
                candidate.author_id
                for candidate in request.ambient_candidates
                if candidate.candidate_id == item.candidate_id
            )
            != request.current_author_id
        ]
        overlapping = [
            item
            for item in ambient_evidence
            if item.identifier_overlap_count > 0 or item.lexical_overlap_count > 0
        ]
        reasons = [ContextReasonCode.CROSS_AUTHOR_RECENT_SUPPORT]
        if not overlapping:
            selected = sorted(
                (
                    item
                    for item in request.ambient_candidates
                    if item.author_id != request.current_author_id
                ),
                key=lambda item: (item.position, item.candidate_id),
                reverse=True,
            )[:2]
            return (
                tuple(
                    sorted(selected, key=lambda item: (item.position, item.candidate_id))
                ),
                tuple(reasons),
            )

        primary_evidence = max(overlapping, key=_evidence_rank)
        primary = next(
            item
            for item in request.ambient_candidates
            if item.candidate_id == primary_evidence.candidate_id
        )
        if primary_evidence.identifier_overlap_count:
            reasons.append(ContextReasonCode.LOCAL_IDENTIFIER_OVERLAP)
        if primary_evidence.lexical_overlap_count:
            reasons.append(ContextReasonCode.LOCAL_LEXICAL_OVERLAP)

        primary_identifiers = _identifier_tokens(primary.text)
        primary_lexical = _lexical_tokens(primary.text)
        supporting: list[tuple[int, int, int, str, AmbientContextCandidate]] = []
        for candidate in request.ambient_candidates:
            if (
                candidate.candidate_id == primary.candidate_id
                or candidate.author_id == request.current_author_id
            ):
                continue
            shared_identifiers = len(
                primary_identifiers & _identifier_tokens(candidate.text)
            )
            shared_lexical = len(primary_lexical & _lexical_tokens(candidate.text))
            if shared_identifiers or shared_lexical:
                supporting.append(
                    (
                        shared_identifiers,
                        shared_lexical,
                        candidate.position,
                        candidate.candidate_id,
                        candidate,
                    )
                )
        selected = [primary]
        if supporting:
            selected.append(max(supporting, key=lambda item: item[:4])[4])
        return (
            tuple(sorted(selected, key=lambda item: (item.position, item.candidate_id))),
            _unique_reasons(reasons),
        )

    def _select_best_local(
        self,
        request: ContextRelevanceInput,
        evidence: tuple[_CandidateEvidence, ...],
        *,
        allow_anaphora_fallback: bool,
    ) -> tuple[
        tuple[FormalExchange, ...],
        tuple[AmbientContextCandidate, ...],
        tuple[ContextReasonCode, ...],
    ]:
        evidence = _without_exact_formal_member_duplicates(request, evidence)
        overlapping = [item for item in evidence if item.has_overlap]
        if overlapping:
            ranked = sorted(overlapping, key=_evidence_rank, reverse=True)
            primary = ranked[0]
            reasons: list[ContextReasonCode] = []
            if primary.identifier_overlap_count:
                reasons.append(ContextReasonCode.LOCAL_IDENTIFIER_OVERLAP)
            if primary.lexical_overlap_count:
                reasons.append(ContextReasonCode.LOCAL_LEXICAL_OVERLAP)
            if primary.source is ContextSelectionSource.FORMAL_EXCHANGE:
                exchange = next(
                    item
                    for item in request.formal_exchanges
                    if item.exchange_id == primary.formal_exchange_id
                )
                reasons.append(ContextReasonCode.COMPLETE_FORMAL_EXCHANGE)
                duplicate_ids = {
                    exchange.user_candidate_id,
                    exchange.assistant_candidate_id,
                }
                if any(
                    item.candidate_id in duplicate_ids
                    for item in request.ambient_candidates
                ):
                    reasons.append(ContextReasonCode.DUPLICATE_SOURCE_SUPPRESSED)
                return (exchange,), (), _unique_reasons(reasons)

            primary_ambient = next(
                item
                for item in request.ambient_candidates
                if item.candidate_id == primary.candidate_id
            )
            selected = [primary_ambient]
            if primary.identifier_overlap_count:
                supporting_evidence = [
                    item
                    for item in ranked[1:]
                    if item.source is ContextSelectionSource.AMBIENT
                    and item.identifier_overlap_count > 0
                ]
                if supporting_evidence:
                    support = supporting_evidence[0]
                    selected.append(
                        next(
                            item
                            for item in request.ambient_candidates
                            if item.candidate_id == support.candidate_id
                        )
                    )
            return (
                (),
                tuple(
                    sorted(selected, key=lambda item: (item.position, item.candidate_id))
                ),
                _unique_reasons(reasons),
            )

        if not allow_anaphora_fallback:
            return (), (), ()

        candidates = sorted(
            evidence,
            key=lambda item: (
                item.position,
                item.requester_match,
                item.source is ContextSelectionSource.FORMAL_EXCHANGE,
                item.candidate_id,
            ),
            reverse=True,
        )
        if not candidates:
            return (), (), ()
        primary = candidates[0]
        reasons = [ContextReasonCode.LOCAL_ANAPHORA_FALLBACK]
        if primary.requester_match:
            reasons.append(ContextReasonCode.SAME_REQUESTER_RECENT_EXCHANGE)
        if primary.source is ContextSelectionSource.FORMAL_EXCHANGE:
            exchange = next(
                item
                for item in request.formal_exchanges
                if item.exchange_id == primary.formal_exchange_id
            )
            reasons.append(ContextReasonCode.COMPLETE_FORMAL_EXCHANGE)
            if any(
                item.candidate_id
                in {exchange.user_candidate_id, exchange.assistant_candidate_id}
                for item in request.ambient_candidates
            ):
                reasons.append(ContextReasonCode.DUPLICATE_SOURCE_SUPPRESSED)
            return (exchange,), (), _unique_reasons(reasons)
        ambient = next(
            item
            for item in request.ambient_candidates
            if item.candidate_id == primary.candidate_id
        )
        return (), (ambient,), _unique_reasons(reasons)

    @staticmethod
    def _select_ambiguous_minimal(
        request: ContextRelevanceInput,
    ) -> tuple[tuple[FormalExchange, ...], tuple[AmbientContextCandidate, ...]]:
        values: list[tuple[int, int, str, object]] = []
        for exchange in request.formal_exchanges:
            values.append((exchange.position, 1, exchange.exchange_id, exchange))
        for ambient in request.ambient_candidates:
            values.append((ambient.position, 0, ambient.candidate_id, ambient))
        if not values:
            return (), ()
        selected = max(values, key=lambda item: (item[0], item[1], item[2]))[3]
        if isinstance(selected, FormalExchange):
            return (selected,), ()
        if isinstance(selected, AmbientContextCandidate):
            return (), (selected,)
        raise TypeError("Unexpected context candidate type.")

    @staticmethod
    def _plan(
        *,
        request: ContextRelevanceInput,
        mode: ContextDependencyMode,
        reply_candidate_id: str | None,
        include_summary: bool,
        selected_formal: tuple[FormalExchange, ...],
        selected_ambient: tuple[AmbientContextCandidate, ...],
        reasons: tuple[ContextReasonCode, ...],
        confidence: ContextConfidence,
        fallback_used: bool,
    ) -> ContextSelectionPlan:
        selected_formal = tuple(
            sorted(selected_formal, key=lambda item: (item.position, item.exchange_id))
        )
        selected_ambient = tuple(
            sorted(selected_ambient, key=lambda item: (item.position, item.candidate_id))
        )
        dependency_ambient_id: str | None = None
        if mode is ContextDependencyMode.LOCAL_FOLLOW_UP and selected_ambient:
            selected_ids = {item.candidate_id for item in selected_ambient}
            selected_evidence = [
                item
                for item in ContextRelevanceSelector._build_evidence(
                    request, _normalize(request.current_text)
                )
                if item.source is ContextSelectionSource.AMBIENT
                and item.candidate_id in selected_ids
            ]
            dependency_ambient_id = max(
                selected_evidence, key=_evidence_rank
            ).candidate_id
        include_reply = reply_candidate_id is not None
        assignments: list[ContextPriorityAssignment] = [
            ContextPriorityAssignment(
                source=ContextSelectionSource.CURRENT_REQUEST,
                candidate_id=None,
                priority=ContextPriority.P0_MANDATORY,
                required=True,
            )
        ]
        if include_reply:
            assignments.append(
                ContextPriorityAssignment(
                    source=ContextSelectionSource.DIRECT_REPLY,
                    candidate_id=reply_candidate_id,
                    priority=ContextPriority.P1_DIRECT_REPLY,
                    required=True,
                )
            )
        selected_priority = (
            ContextPriority.P4_FALLBACK
            if mode is ContextDependencyMode.AMBIGUOUS_SHORT
            else ContextPriority.P2_DEPENDENCY
        )
        for exchange in selected_formal:
            assignments.append(
                ContextPriorityAssignment(
                    source=ContextSelectionSource.FORMAL_EXCHANGE,
                    candidate_id=exchange.exchange_id,
                    priority=selected_priority,
                    required=False,
                )
            )
        for ambient in selected_ambient:
            ambient_priority = selected_priority
            if (
                mode is ContextDependencyMode.LOCAL_FOLLOW_UP
                and len(selected_ambient) > 1
                and ambient.candidate_id != dependency_ambient_id
            ):
                ambient_priority = ContextPriority.P3_SUPPORTING
            assignments.append(
                ContextPriorityAssignment(
                    source=ContextSelectionSource.AMBIENT,
                    candidate_id=ambient.candidate_id,
                    priority=ambient_priority,
                    required=False,
                )
            )
        if include_summary:
            assignments.append(
                ContextPriorityAssignment(
                    source=ContextSelectionSource.SUMMARY,
                    candidate_id=None,
                    priority=(
                        ContextPriority.P2_DEPENDENCY
                        if mode is ContextDependencyMode.LONG_RANGE_REFERENCE
                        else ContextPriority.P4_FALLBACK
                    ),
                    required=False,
                )
            )
        diagnostics = ContextSelectionDiagnostics(
            context_relevance_mode=mode,
            reply_required=include_reply,
            summary_selected=include_summary,
            formal_candidate_count=len(request.formal_exchanges),
            formal_exchange_selected_count=len(selected_formal),
            ambient_candidate_count=len(request.ambient_candidates),
            ambient_selected_count=len(selected_ambient),
            reason_codes=reasons,
            fallback_used=fallback_used,
        )
        normalized_current = _normalize(request.current_text)
        historical_reference_intent = _historical_reference_intent_for(
            normalized_current
        )
        return_after_absence_present = _return_after_absence_component_present_for(
            normalized_current,
            creator_return_self_reference_allowed=(
                request.creator_return_self_reference_allowed
            ),
        )
        return ContextSelectionPlan(
            dependency_mode=mode,
            current_required=True,
            include_reply=include_reply,
            reply_required=include_reply,
            reply_candidate_id=reply_candidate_id,
            include_summary=include_summary,
            selected_formal_exchange_ids=tuple(
                item.exchange_id for item in selected_formal
            ),
            selected_formal_exchange_positions=tuple(
                item.position for item in selected_formal
            ),
            selected_ambient_candidate_ids=tuple(
                item.candidate_id for item in selected_ambient
            ),
            selected_ambient_positions=tuple(item.position for item in selected_ambient),
            reason_codes=reasons,
            confidence=confidence,
            fallback_used=fallback_used,
            priority_assignments=tuple(assignments),
            required_context_failure_code=(
                ContextBudgetFailureCode.DIRECT_REPLY_BUDGET_UNSATISFIABLE
                if include_reply
                else None
            ),
            diagnostics=diagnostics,
            historical_reference_intent=historical_reference_intent,
            return_after_absence_present=return_after_absence_present,
            return_is_standalone=(
                return_after_absence_present
                and _return_is_standalone_for(normalized_current)
            ),
        )


def _require_positive_int(value: object, label: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer.")


def _require_position(value: object) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("position must be a non-negative integer.")


def _require_candidate(candidate_id: object, text: object) -> None:
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("candidate_id must be non-blank.")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("candidate text must be non-blank.")


def _require_unique(values: object, label: str) -> None:
    realized = tuple(values)  # type: ignore[arg-type]
    if len(realized) != len(set(realized)):
        raise ValueError(f"{label} must be unique.")


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _identifier_tokens(text: str) -> frozenset[str]:
    tokens = set()
    for token in _ASCII_TOKEN_RE.findall(_normalize(text)):
        normalized = token.strip("._:/+-")
        if len(normalized) < 2:
            continue
        if (
            any(character.isdigit() for character in normalized)
            or "_" in token
            or "-" in token
        ):
            tokens.add(normalized)
    return frozenset(tokens)


def _lexical_tokens(text: str) -> frozenset[str]:
    normalized = _normalize(text)
    tokens = set()
    for raw_token in _ASCII_TOKEN_RE.findall(normalized):
        token = raw_token.strip("._:/+-")
        if token.isalpha() and len(token) >= 3 and token not in _LATIN_STOPWORDS:
            tokens.add(token)
    for sequence in _HAN_SEQUENCE_RE.findall(normalized):
        for width in (2, 3):
            for offset in range(0, len(sequence) - width + 1):
                token = sequence[offset : offset + width]
                if token not in _HAN_STOP_NGRAMS:
                    tokens.add(token)
    return frozenset(tokens)


def _is_explicitly_independent(text: str) -> bool:
    return bool(_EXPLICIT_INDEPENDENCE_RE.search(text)) and not _has_embedded_anaphora(
        text
    )


def _strip_chinese_discourse_na(text: str) -> str:
    return _CHINESE_DISCOURSE_NA_PREFIX_RE.sub("", text, count=1)


def _has_long_range_reference(text: str) -> bool:
    return bool(_LONG_RANGE_RE.search(text)) and not bool(
        _METALINGUISTIC_LONG_RANGE_RE.search(text)
    )


def _historical_reference_intent_for(text: str) -> HistoricalReferenceIntent:
    """Classify high-confidence, program-owned continuity request meanings.

    The classifier is independent from long-range context admission. The
    value is intentionally independent from old relevance selection and
    distinguishes requested content, memory status, return language, and an
    explicit timing question without changing context-admission behavior.
    """

    if _TIMING_QUERY_RE.search(text):
        return HistoricalReferenceIntent.TIMING_QUERY
    if _SPECIFIC_PRIOR_EVENT_RE.search(text):
        return HistoricalReferenceIntent.SPECIFIC_PRIOR_EVENT
    if _GENERIC_HISTORICAL_CONTINUITY_RE.search(text):
        return HistoricalReferenceIntent.GENERIC_CONTINUITY
    if _RETURN_AFTER_ABSENCE_RE.search(text):
        return HistoricalReferenceIntent.RETURN_AFTER_ABSENCE
    return HistoricalReferenceIntent.NONE


def _return_after_absence_component_present_for(
    normalized_text: str,
    *,
    creator_return_self_reference_allowed: bool,
) -> bool:
    """Classify one additive return component without replacing primary intent.

    The lexical forms remain central to ContextRelevanceSelector.  A narrow
    ``父親`` form is usable only after ChatService has passed trusted Creator
    relationship authority; this function never receives a raw user ID.
    """

    if not isinstance(normalized_text, str):
        raise TypeError("normalized_text must be a string.")
    if type(creator_return_self_reference_allowed) is not bool:
        raise TypeError("creator_return_self_reference_allowed must be a boolean.")
    if _RETURN_COMPONENT_METALINGUISTIC_RE.search(normalized_text):
        return False
    if _RETURN_AFTER_ABSENCE_RE.search(normalized_text):
        return True
    return bool(
        creator_return_self_reference_allowed
        and _CREATOR_FATHER_RETURN_COMPONENT_RE.search(normalized_text)
    )


def _return_is_standalone_for(normalized_text: str) -> bool:
    """Return whether a broad return intent has no additional request.

    ``normalized_text`` is owned by :func:`_normalize`; this qualifier never
    reaches ChatService and deliberately recognizes only reviewed return-only
    forms.  It therefore cannot consume an attached coding, search, vision,
    or historical-question request.
    """

    if not isinstance(normalized_text, str):
        raise TypeError("normalized_text must be a string.")
    return (
        normalized_text.rstrip(_STANDALONE_RETURN_TERMINAL_PUNCTUATION).strip()
        in _STANDALONE_RETURN_CANONICAL_FORMS
    )


def _is_fresh_self_contained(text: str) -> bool:
    if _INDEPENDENT_RE.search(text) and not _has_embedded_anaphora(text):
        return True
    if _AMBIGUOUS_CHOICE_RE.search(text):
        return False
    compact = re.sub(r"[\s，,。.!！？?：:；;]", "", text)
    return len(compact) >= 6 and (
        bool(re.search(r"[？?]$", text))
        or bool(_QUESTION_MARKER_RE.search(text))
    )


def _has_embedded_anaphora(text: str) -> bool:
    matches = tuple(_EMBEDDED_ANAPHORA_RE.finditer(text))
    if not matches:
        return False
    prior_clause_ends = tuple(
        boundary
        for boundary in re.finditer(r"[。！？.!?]", text)
        if boundary.end() <= matches[-1].start()
    )
    if prior_clause_ends:
        final_clause_start = prior_clause_ends[-1].end()
        matches = tuple(
            match for match in matches if match.start() >= final_clause_start
        )
    return any(
        not _has_prior_clause_antecedent(text, match.start())
        for match in matches
    )


def _has_uncertain_english_pronoun(text: str) -> bool:
    if _SELF_CONTAINED_ENGLISH_PRONOUN_RE.search(text):
        return False
    return any(
        not _has_prior_clause_antecedent(text, match.start())
        for match in _UNCERTAIN_ENGLISH_PRONOUN_RE.finditer(text)
    )


def _has_prior_clause_antecedent(text: str, pronoun_offset: int) -> bool:
    prefix = text[:pronoun_offset]
    clause_ends = tuple(re.finditer(r"[。！？.!?]", prefix))
    if not clause_ends:
        return False
    prior_clause = prefix[: clause_ends[-1].start()].strip()
    if not prior_clause:
        return False
    if _identifier_tokens(prior_clause):
        return True
    if _HAN_REFERENTIAL_NOUN_PHRASE_RE.search(prior_clause):
        return True
    return bool(
        re.search(
            r"\b(?:a|an|the|my|your|our|his|her|their)\s+"
            r"[a-z][a-z0-9_-]{2,}\b",
            prior_clause,
            flags=re.I,
        )
    )


def _evidence_rank(item: _CandidateEvidence) -> tuple[object, ...]:
    """Rank by explicit evidence gates, never by an opaque weighted score."""

    return (
        item.identifier_overlap_count > 0,
        item.identifier_overlap_count,
        item.lexical_overlap_count > 0,
        item.lexical_overlap_count,
        item.requester_match,
        item.position,
        item.source is ContextSelectionSource.FORMAL_EXCHANGE,
        item.candidate_id,
    )


def _without_exact_formal_member_duplicates(
    request: ContextRelevanceInput,
    evidence: tuple[_CandidateEvidence, ...],
) -> tuple[_CandidateEvidence, ...]:
    """Exclude ambient copies with an exact formal-member identity."""

    formal_member_ids = {
        member_id
        for exchange in request.formal_exchanges
        for member_id in (
            exchange.user_candidate_id,
            exchange.assistant_candidate_id,
        )
    }
    return tuple(
        item
        for item in evidence
        if not (
            item.source is ContextSelectionSource.AMBIENT
            and item.candidate_id in formal_member_ids
        )
    )


def _unique_reasons(
    reasons: list[ContextReasonCode] | tuple[ContextReasonCode, ...],
) -> tuple[ContextReasonCode, ...]:
    return tuple(dict.fromkeys(reasons))
