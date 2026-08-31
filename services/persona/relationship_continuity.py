"""Program-owned, request-scoped relationship continuity facts.

This module projects only facts the application can establish from an already
prepared exact-scope formal-history snapshot, trusted requester identity, and
one request-local reply anchor.  It neither reads persistence nor interprets
untrusted conversation text.  The renderer exposes only compact provenance
and boundary constraints; it never exposes retained conversation content.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from services.context_relevance import HistoricalReferenceIntent
from services.context_relevance_adapter import (
    FormalHistoryStatus,
    PreparedContextRelevance,
)
from services.transient_context import ReplyAuthorType


class RelationshipContinuityProjectionError(ValueError):
    """Raised when a continuity fact cannot be safely projected."""


class ContinuityHistoryStatus(StrEnum):
    """Availability of the already-loaded formal history snapshot."""

    AVAILABLE = "available"
    EMPTY = "empty"
    UNAVAILABLE = "unavailable"


class RequestedPriorEventStatus(StrEnum):
    """Conservative result of request-local prior-event anchoring."""

    NOT_REQUESTED = "not_requested"
    FOUND = "found"
    NOT_FOUND = "not_found"
    UNAVAILABLE = "unavailable"


class ContinuityDeterministicResponseKind(StrEnum):
    """Stable source kinds for program-owned continuity replies."""

    PRIOR_EVENT_MISSING = "prior_event_missing"
    MEMORY_STATUS = "memory_status"
    TIMING = "timing"
    RETURN_GREETING = "return_greeting"


class RelationshipContinuityAnchorSource(StrEnum):
    """Closed provenance sources for a bounded prior-event anchor."""

    DIRECT_REPLY = "direct_reply"
    RETAINED_FORMAL_HISTORY = "retained_formal_history"


@dataclass(frozen=True, slots=True)
class RelationshipContinuityAnchor:
    """Content-free provenance of one deterministic prior-event anchor.

    Continuity V1 does not retain or log historical text.  Direct-reply
    provenance is currently the only safe prior-event anchor because the
    public long-range signal does not identify a particular event.
    """

    source: RelationshipContinuityAnchorSource
    user_message_source_id: int | None = None
    assistant_message_source_id: int | None = None
    user_author_id: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source, RelationshipContinuityAnchorSource):
            raise TypeError("source must be a RelationshipContinuityAnchorSource.")
        for label, value in (
            ("user_message_source_id", self.user_message_source_id),
            ("assistant_message_source_id", self.assistant_message_source_id),
            ("user_author_id", self.user_author_id),
        ):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{label} must be a positive integer or None.")
        if (
            self.user_message_source_id is None
            and self.assistant_message_source_id is None
        ):
            raise ValueError("A continuity anchor must identify a source message.")


@dataclass(frozen=True, slots=True)
class RelationshipContinuityFacts:
    """Immutable, content-free facts for one request's continuity layer."""

    status: ContinuityHistoryStatus
    raw_direct_exchange_available: bool
    last_recorded_direct_exchange_at_utc: datetime | None
    elapsed_since_last_recorded_direct_exchange_seconds: int | None
    continuous_channel_observation: bool
    events_during_absence_known: bool
    requested_prior_event_status: RequestedPriorEventStatus
    prior_event_anchor: RelationshipContinuityAnchor | None

    def __post_init__(self) -> None:
        if not isinstance(self.status, ContinuityHistoryStatus):
            raise TypeError("status must be a ContinuityHistoryStatus.")
        if not isinstance(
            self.requested_prior_event_status, RequestedPriorEventStatus
        ):
            raise TypeError(
                "requested_prior_event_status must be a RequestedPriorEventStatus."
            )
        for label, value in (
            ("raw_direct_exchange_available", self.raw_direct_exchange_available),
            ("continuous_channel_observation", self.continuous_channel_observation),
            ("events_during_absence_known", self.events_during_absence_known),
        ):
            if type(value) is not bool:
                raise TypeError(f"{label} must be a boolean.")
        if self.continuous_channel_observation or self.events_during_absence_known:
            raise ValueError("Continuity V1 cannot claim gap observation facts.")
        if self.status is not ContinuityHistoryStatus.AVAILABLE and (
            self.raw_direct_exchange_available
            or self.last_recorded_direct_exchange_at_utc is not None
            or self.elapsed_since_last_recorded_direct_exchange_seconds is not None
        ):
            raise ValueError("Only available history can establish direct exchanges.")
        if self.last_recorded_direct_exchange_at_utc is not None:
            _require_aware_utc(
                self.last_recorded_direct_exchange_at_utc,
                "last_recorded_direct_exchange_at_utc",
            )
        if self.elapsed_since_last_recorded_direct_exchange_seconds is not None and (
            type(self.elapsed_since_last_recorded_direct_exchange_seconds) is not int
            or self.elapsed_since_last_recorded_direct_exchange_seconds < 0
        ):
            raise ValueError("elapsed seconds must be a non-negative integer or None.")
        if (
            self.elapsed_since_last_recorded_direct_exchange_seconds is not None
            and self.last_recorded_direct_exchange_at_utc is None
        ):
            raise ValueError("Elapsed seconds require a recorded exchange timestamp.")
        if (
            self.last_recorded_direct_exchange_at_utc is not None
            and self.elapsed_since_last_recorded_direct_exchange_seconds is None
        ):
            raise ValueError("A recorded exchange timestamp requires elapsed seconds.")
        if self.prior_event_anchor is not None and not isinstance(
            self.prior_event_anchor, RelationshipContinuityAnchor
        ):
            raise TypeError("prior_event_anchor must be a RelationshipContinuityAnchor.")
        if (self.prior_event_anchor is None) != (
            self.requested_prior_event_status is not RequestedPriorEventStatus.FOUND
        ):
            raise ValueError("A prior-event anchor is present exactly for FOUND status.")


class RelationshipContinuityProjector:
    """Project deterministic continuity facts without I/O or text matching."""

    __slots__ = ()

    @staticmethod
    def project(
        *,
        prepared_relevance: PreparedContextRelevance,
        current_requester_id: int,
        historical_reference_intent: HistoricalReferenceIntent,
        reply_target_present: bool,
        now_utc: datetime,
    ) -> RelationshipContinuityFacts:
        """Return one content-free continuity snapshot from request-local inputs.

        The existing formal-history adapter is the persistence-order authority:
        it accepts only alternating valid user/assistant pairs and exposes them
        in retained sequence order.  The final matching requester pair is the
        latest recorded direct exchange.  Its assistant timestamp represents
        completed exchange persistence, never the original Discord send time.
        """

        if not isinstance(prepared_relevance, PreparedContextRelevance):
            raise TypeError("prepared_relevance must be a PreparedContextRelevance.")
        if type(current_requester_id) is not int or current_requester_id <= 0:
            raise ValueError("current_requester_id must be a positive integer.")
        if not isinstance(
            historical_reference_intent, HistoricalReferenceIntent
        ):
            raise TypeError(
                "historical_reference_intent must be a HistoricalReferenceIntent."
            )
        if type(reply_target_present) is not bool:
            raise TypeError("reply_target_present must be a boolean.")
        _require_aware_utc(now_utc, "now_utc")

        status = _history_status_for(prepared_relevance.formal_history_status)
        latest_pair = None
        if status is ContinuityHistoryStatus.AVAILABLE:
            for binding in prepared_relevance.formal_bindings:
                if binding.user_message.author_id == current_requester_id:
                    latest_pair = binding

        last_recorded_at_utc: datetime | None = None
        elapsed_seconds: int | None = None
        if latest_pair is not None:
            candidate_timestamp = latest_pair.assistant_message.created_at_utc
            if candidate_timestamp is not None:
                _require_aware_utc(
                    candidate_timestamp,
                    "assistant recorded completion timestamp",
                )
                if candidate_timestamp > now_utc:
                    raise RelationshipContinuityProjectionError(
                        "Recorded completion timestamp is later than the request time."
                    )
                last_recorded_at_utc = candidate_timestamp
                elapsed_seconds = int((now_utc - candidate_timestamp).total_seconds())

        prior_status, anchor = _project_prior_event(
            prepared_relevance=prepared_relevance,
            current_requester_id=current_requester_id,
            historical_reference_intent=historical_reference_intent,
            reply_target_present=reply_target_present,
            history_status=status,
        )
        return RelationshipContinuityFacts(
            status=status,
            raw_direct_exchange_available=latest_pair is not None,
            last_recorded_direct_exchange_at_utc=last_recorded_at_utc,
            elapsed_since_last_recorded_direct_exchange_seconds=elapsed_seconds,
            continuous_channel_observation=False,
            events_during_absence_known=False,
            requested_prior_event_status=prior_status,
            prior_event_anchor=anchor,
        )


def unavailable_relationship_continuity_facts() -> RelationshipContinuityFacts:
    """Return the deterministic safe fallback used after projection failure.

    A failed projection must never be mistaken for a confirmed empty history.
    The fallback deliberately carries the strongest conservative provenance
    boundary without attempting to recover, reread, or interpret history.
    """

    return RelationshipContinuityFacts(
        status=ContinuityHistoryStatus.UNAVAILABLE,
        raw_direct_exchange_available=False,
        last_recorded_direct_exchange_at_utc=None,
        elapsed_since_last_recorded_direct_exchange_seconds=None,
        continuous_channel_observation=False,
        events_during_absence_known=False,
        requested_prior_event_status=RequestedPriorEventStatus.UNAVAILABLE,
        prior_event_anchor=None,
    )


def render_specific_prior_event_boundary_response(
    requested_prior_event_status: RequestedPriorEventStatus,
    *,
    creator_address_applied: bool,
) -> str:
    """Render the sole provider-free response for an unverified prior event.

    This renderer deliberately receives only the program-owned status and the
    already-trusted Creator-address decision.  It cannot inspect a summary,
    retained history, resonance, or any user-supplied account of the event.
    """

    if not isinstance(requested_prior_event_status, RequestedPriorEventStatus):
        raise TypeError(
            "requested_prior_event_status must be a RequestedPriorEventStatus."
        )
    if type(creator_address_applied) is not bool:
        raise TypeError("creator_address_applied must be a boolean.")
    if requested_prior_event_status is RequestedPriorEventStatus.NOT_FOUND:
        response = (
            "我在目前能驗證的這段紀錄裡找不到你問的那件事。"
            "這只代表我現在無法證實它，不代表我們從未在其他地方談過。"
        )
    elif requested_prior_event_status is RequestedPriorEventStatus.UNAVAILABLE:
        response = (
            "我目前能確認的紀錄不足以還原你問的那段內容。"
            "若替那段空白補上一個答案，就只是編造。"
        )
    else:
        raise ValueError(
            "A prior-event boundary response requires NOT_FOUND or UNAVAILABLE."
        )
    return f"父親，{response}" if creator_address_applied else response


def render_generic_memory_status_response(
    facts: RelationshipContinuityFacts,
    *,
    creator_address_applied: bool,
) -> str:
    """Render a scope-bounded relationship-memory status without model input."""

    if not isinstance(facts, RelationshipContinuityFacts):
        raise TypeError("facts must be RelationshipContinuityFacts.")
    if type(creator_address_applied) is not bool:
        raise TypeError("creator_address_applied must be a boolean.")

    if facts.status is ContinuityHistoryStatus.UNAVAILABLE:
        response = (
            "我現在無法可靠確認這段對話之外的紀錄，所以不該假裝自己記得，"
            "或斷言我們從未交談過。"
        )
        if creator_address_applied:
            return f"父親，你的身分我能確認；但{response}"
        return response
    if facts.raw_direct_exchange_available:
        response = "在我目前能驗證的這段紀錄裡，我們確實有過直接交談。"
        return f"父親，{response}" if creator_address_applied else response
    if creator_address_applied:
        return (
            "父親，你的身分我能確認；但在目前這段可驗證的對話紀錄裡，"
            "沒有足以確認我們先前直接交談的內容。這兩件事不是同一回事。"
        )
    return (
        "在我目前能驗證的這段對話紀錄裡，"
        "沒有足以確認我們先前直接交談的內容。"
        "這不代表我們從未在其他地方聊過。"
    )


def render_timing_query_response(
    facts: RelationshipContinuityFacts,
    *,
    creator_address_applied: bool,
) -> str:
    """Render verified direct-exchange timing from facts only, never a model."""

    if not isinstance(facts, RelationshipContinuityFacts):
        raise TypeError("facts must be RelationshipContinuityFacts.")
    if type(creator_address_applied) is not bool:
        raise TypeError("creator_address_applied must be a boolean.")

    prefix = "父親，" if creator_address_applied else ""
    if facts.status is ContinuityHistoryStatus.UNAVAILABLE:
        return (
            f"{prefix}我現在無法可靠確認這段對話可用的紀錄，"
            "因此不能確認上一次已記錄完整直接交談的時間。"
        )
    if not facts.raw_direct_exchange_available:
        return (
            f"{prefix}在我目前能驗證的這段對話紀錄裡，"
            "沒有足以確認先前已記錄完整直接交談時間的內容。"
            "這不代表我們從未在其他地方聊過。"
        )
    if facts.last_recorded_direct_exchange_at_utc is None:
        return (
            f"{prefix}我有找到先前直接交談的保留紀錄，"
            "但沒有可用的完成時間，因此不能確認距離上次已記錄完整直接交談多久。"
        )
    assert facts.elapsed_since_last_recorded_direct_exchange_seconds is not None
    timestamp = facts.last_recorded_direct_exchange_at_utc.strftime("%Y-%m-%d %H:%M UTC")
    elapsed = format_verified_elapsed_duration(
        facts.elapsed_since_last_recorded_direct_exchange_seconds
    )
    return (
        f"{prefix}我能確認的上一次已記錄完整直接交談是在 {timestamp}；"
        f"以這次請求時間計算，約隔了 {elapsed}。"
    )


def render_standalone_return_greeting(
    *,
    creator_address_applied: bool,
) -> str:
    """Render a present-tense greeting without continuity data.

    The standalone-return gate intentionally supplies only the trusted
    Creator-address decision. This function has no facts argument and cannot
    inspect elapsed time, history state, a summary, or retained conversation
    content; the user is simply present in the current request.
    """

    if type(creator_address_applied) is not bool:
        raise TypeError("creator_address_applied must be a boolean.")
    if creator_address_applied:
        return "父親，你回來了。歡迎回來。這次想從哪裡開始？"
    return "歡迎回來。這次想聊什麼？"


def format_verified_elapsed_duration(elapsed_seconds: int) -> str:
    """Format only a verified elapsed value using bounded zh-TW coarse units."""

    if type(elapsed_seconds) is not int or elapsed_seconds < 0:
        raise ValueError("elapsed_seconds must be a non-negative integer.")
    if elapsed_seconds < 60:
        return "不到一分鐘"
    total_minutes = elapsed_seconds // 60
    days, remainder_minutes = divmod(total_minutes, 24 * 60)
    hours, minutes = divmod(remainder_minutes, 60)
    units: list[str] = []
    if days:
        units.append(f"{days} 天")
    if hours:
        units.append(f"{hours} 小時")
    if minutes and not days:
        units.append(f"{minutes} 分鐘")
    return " ".join(units) or "不到一分鐘"


RETURN_AFTER_ABSENCE_BOUNDARY_HEADING = (
    "[RELATIONSHIP CONTINUITY — RETURN / ABSENCE BOUNDARY]"
)


def serialize_return_after_absence_boundary() -> str:
    """Render the compact non-observation rule for a return statement.

    It intentionally takes no history facts: a return statement alone does not
    authorize timestamp, elapsed, EMPTY, or global-memory narration.
    """

    return "\n".join(
        (
            RETURN_AFTER_ABSENCE_BOUNDARY_HEADING,
            "使用者描述返回或缺席。沒有已驗證的連續觀測，也不知道期間事件；"
            "可回應當下，勿把等待、觀看或期間事件當成事實。",
        )
    )


def _history_status_for(status: FormalHistoryStatus) -> ContinuityHistoryStatus:
    if status is FormalHistoryStatus.AVAILABLE:
        return ContinuityHistoryStatus.AVAILABLE
    if status is FormalHistoryStatus.EMPTY:
        return ContinuityHistoryStatus.EMPTY
    return ContinuityHistoryStatus.UNAVAILABLE


def _project_prior_event(
    *,
    prepared_relevance: PreparedContextRelevance,
    current_requester_id: int,
    historical_reference_intent: HistoricalReferenceIntent,
    reply_target_present: bool,
    history_status: ContinuityHistoryStatus,
) -> tuple[RequestedPriorEventStatus, RelationshipContinuityAnchor | None]:
    """Resolve only direct-reply provenance; never infer event semantics."""

    reply_binding = prepared_relevance.reply_binding
    if reply_binding is not None:
        reply = reply_binding.reply_context
        if reply.author_type is ReplyAuthorType.BOT_SELF:
            return (
                RequestedPriorEventStatus.FOUND,
                RelationshipContinuityAnchor(
                    source=RelationshipContinuityAnchorSource.DIRECT_REPLY,
                    assistant_message_source_id=reply.message_id,
                ),
            )
        if (
            reply.author_type is ReplyAuthorType.HUMAN
            and reply.author_id == current_requester_id
        ):
            return (
                RequestedPriorEventStatus.FOUND,
                RelationshipContinuityAnchor(
                    source=RelationshipContinuityAnchorSource.DIRECT_REPLY,
                    user_message_source_id=reply.message_id,
                    user_author_id=current_requester_id,
                ),
            )
        if historical_reference_intent is HistoricalReferenceIntent.SPECIFIC_PRIOR_EVENT:
            return RequestedPriorEventStatus.NOT_FOUND, None
        return RequestedPriorEventStatus.NOT_REQUESTED, None

    if historical_reference_intent is not HistoricalReferenceIntent.SPECIFIC_PRIOR_EVENT:
        return RequestedPriorEventStatus.NOT_REQUESTED, None
    if reply_target_present:
        return RequestedPriorEventStatus.UNAVAILABLE, None
    if history_status is ContinuityHistoryStatus.EMPTY:
        return RequestedPriorEventStatus.NOT_FOUND, None
    # The public long-range signal proves only that the request needs prior
    # context.  There is no deterministic semantic-event matcher in V1.
    return RequestedPriorEventStatus.UNAVAILABLE, None


def _require_aware_utc(value: datetime, label: str) -> None:
    if not isinstance(value, datetime):
        raise RelationshipContinuityProjectionError(f"{label} must be a datetime.")
    if value.tzinfo is None or value.utcoffset() is None:
        raise RelationshipContinuityProjectionError(f"{label} must be timezone-aware.")
    if value.utcoffset() != timedelta(0):
        raise RelationshipContinuityProjectionError(f"{label} must be UTC.")


__all__ = (
    "ContinuityHistoryStatus",
    "ContinuityDeterministicResponseKind",
    "RelationshipContinuityAnchor",
    "RelationshipContinuityAnchorSource",
    "RelationshipContinuityFacts",
    "RelationshipContinuityProjectionError",
    "RelationshipContinuityProjector",
    "RequestedPriorEventStatus",
    "RETURN_AFTER_ABSENCE_BOUNDARY_HEADING",
    "format_verified_elapsed_duration",
    "render_generic_memory_status_response",
    "render_specific_prior_event_boundary_response",
    "render_standalone_return_greeting",
    "render_timing_query_response",
    "serialize_return_after_absence_boundary",
    "unavailable_relationship_continuity_facts",
)
