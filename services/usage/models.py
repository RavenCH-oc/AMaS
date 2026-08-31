"""Immutable, content-free values used by provider usage accounting."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import TYPE_CHECKING
from uuid import NAMESPACE_URL, uuid5

if TYPE_CHECKING:
    from .owner_bypass import UsageAdmissionContext


_OUTCOMES = frozenset(
    {
        "success",
        "provider_error",
        "timeout",
        "rate_limited",
        "quota_denied",
        "validation_error",
    }
)
_MODALITIES = frozenset({"text", "image"})


def _optional_nonnegative_int(value: int | None, field_name: str) -> None:
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f"{field_name} must be a non-negative integer or None.")


@dataclass(frozen=True, slots=True)
class ProviderUsage:
    """Usage metadata safely parsed from a single provider response."""

    provider_name: str
    model_name: str
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    cached_input_tokens: int | None
    image_count: int
    usage_available: bool

    def __post_init__(self) -> None:
        if not isinstance(self.provider_name, str) or not self.provider_name.strip():
            raise ValueError("provider_name must be a non-blank string.")
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-blank string.")
        for field_name in (
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "cached_input_tokens",
        ):
            _optional_nonnegative_int(getattr(self, field_name), field_name)
        if type(self.image_count) is not int or self.image_count < 0:
            raise ValueError("image_count must be a non-negative integer.")
        if type(self.usage_available) is not bool:
            raise TypeError("usage_available must be a boolean.")

        if not self.usage_available and any(
            value is not None
            for value in (
                self.input_tokens,
                self.output_tokens,
                self.total_tokens,
                self.cached_input_tokens,
            )
        ):
            raise ValueError("Unavailable usage must not contain token values.")


@dataclass(frozen=True, slots=True)
class LLMResult:
    """One provider result without a raw SDK response or reasoning payload."""

    text: str
    provider_name: str
    model_name: str
    usage: ProviderUsage
    finish_reason: str | None
    duration_ms: int | None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("text must be a string.")
        if not isinstance(self.provider_name, str) or not self.provider_name.strip():
            raise ValueError("provider_name must be a non-blank string.")
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-blank string.")
        if not isinstance(self.usage, ProviderUsage):
            raise TypeError("usage must be a ProviderUsage value.")
        if (
            self.usage.provider_name != self.provider_name
            or self.usage.model_name != self.model_name
        ):
            raise ValueError("Result and usage provider metadata must agree.")
        if self.finish_reason is not None and not isinstance(self.finish_reason, str):
            raise TypeError("finish_reason must be a string or None.")
        _optional_nonnegative_int(self.duration_ms, "duration_ms")


@dataclass(frozen=True, slots=True)
class UsageEvent:
    """One content-free ledger record for a completed or rejected chat request."""

    request_id: str
    occurred_at_utc: datetime
    local_usage_date: date
    guild_id: int | None
    channel_id: int | None
    user_id: int
    provider_name: str
    model_name: str
    modality: str
    image_count: int
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    cached_input_tokens: int | None
    estimated_cost: Decimal | None
    currency: str
    outcome: str
    error_category: str | None
    duration_ms: int | None
    usage_is_estimated: bool = False
    is_owner: bool = False
    limit_bypassed: bool = False
    bypass_reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a non-blank string.")
        if (
            not isinstance(self.occurred_at_utc, datetime)
            or self.occurred_at_utc.tzinfo is None
            or self.occurred_at_utc.utcoffset() is None
        ):
            raise ValueError("occurred_at_utc must be a timezone-aware datetime.")
        if not isinstance(self.local_usage_date, date):
            raise TypeError("local_usage_date must be a date.")
        for field_name in ("guild_id", "channel_id"):
            value = getattr(self, field_name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{field_name} must be a positive integer or None.")
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("user_id must be a positive integer.")
        for field_name in ("provider_name", "model_name", "currency"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-blank string.")
        if self.modality not in _MODALITIES:
            raise ValueError("modality must be 'text' or 'image'.")
        if self.outcome not in _OUTCOMES:
            raise ValueError("outcome is not supported.")
        if self.error_category is not None and not isinstance(self.error_category, str):
            raise TypeError("error_category must be a string or None.")
        for field_name in ("usage_is_estimated", "is_owner", "limit_bypassed"):
            if type(getattr(self, field_name)) is not bool:
                raise TypeError(f"{field_name} must be a boolean.")
        if self.bypass_reason is not None and not isinstance(self.bypass_reason, str):
            raise TypeError("bypass_reason must be a string or None.")
        for field_name in (
            "image_count",
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "cached_input_tokens",
            "duration_ms",
        ):
            _optional_nonnegative_int(getattr(self, field_name), field_name)
        if self.estimated_cost is not None:
            if not isinstance(self.estimated_cost, Decimal) or self.estimated_cost < 0:
                raise ValueError("estimated_cost must be a non-negative Decimal or None.")


@dataclass(frozen=True, slots=True)
class SearchUsageEvent:
    """One content-free HTTP Web Search accounting record, never a query payload."""

    event_id: str
    parent_request_id: str
    occurred_at_utc: datetime
    local_usage_date: date
    guild_id: int | None
    user_id: int
    provider_name: str
    operation_type: str
    query_index: int
    freshness: str | None
    result_count: int
    usable_result_count: int
    outcome: str
    duration_ms: int | None
    estimated_cost: Decimal | None
    currency: str
    error_category: str | None

    def __post_init__(self) -> None:
        for name in ("event_id", "parent_request_id", "provider_name", "operation_type", "currency", "outcome"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be non-blank.")
        # Search events are an external-HTTP ledger, not a Brave-only table.
        # Keep the model content-free while allowing the bounded text-search
        # pipeline to record its secondary providers and YouTube metadata
        # batches without introducing a parallel usage table.
        allowed_operations = _ALLOWED_SEARCH_OPERATIONS_BY_PROVIDER.get(
            self.provider_name
        )
        if allowed_operations is None or self.operation_type not in allowed_operations:
            raise ValueError("provider_name and operation_type are not compatible.")
        if self.occurred_at_utc.tzinfo is None or self.occurred_at_utc.utcoffset() is None:
            raise ValueError("occurred_at_utc must be timezone-aware.")
        if not isinstance(self.local_usage_date, date):
            raise TypeError("local_usage_date must be a date.")
        if self.guild_id is not None and (type(self.guild_id) is not int or self.guild_id <= 0):
            raise ValueError("guild_id must be positive or None.")
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("user_id must be positive.")
        for name in ("query_index", "result_count", "usable_result_count"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be non-negative.")
        if self.query_index < 1:
            raise ValueError("query_index must be positive.")
        _optional_nonnegative_int(self.duration_ms, "duration_ms")
        if self.estimated_cost is not None and (
            not isinstance(self.estimated_cost, Decimal) or self.estimated_cost < 0
        ):
            raise ValueError("estimated_cost must be a non-negative Decimal or None.")


_ALLOWED_SEARCH_OPERATIONS_BY_PROVIDER = {
    "brave": frozenset({
        # Existing schema-v3 ledgers may contain this value.  It remains read
        # compatible only; all current writers use ``web_search``.
        "search_query",
        "web_search",
        "lyrics_localized_title_lookup",
        "lyrics_localized_work_lookup",
    }),
    "serpapi_google_text": frozenset({
        "lyrics_secondary_search",
        "lyrics_localized_work_lookup",
    }),
    "youtube_data_api": frozenset({
        "youtube_search",
        "youtube_video_metadata",
    }),
    # Reverse-image HTTP calls belong in the external-search ledger.  These
    # are deliberately separate from the internal image-research LLM ledger.
    "google_cloud_vision": frozenset({
        "google_cloud_vision_web_detection",
    }),
    "serpapi_lens": frozenset({
        "serpapi_lens_search",
    }),
}


_READABLE_IMAGE_RESEARCH_OPERATIONS_BY_PROVIDER = {
    # Schema-v3 readable operation matrix, including retired writers.
    "qwen_vision": frozenset({
        "visual_evidence_extraction",
        "image_research_final_answer",
    }),
    "deepseek": frozenset({
        "lens_candidate_extraction",
        "lens_candidate_canonicalization",
    }),
    # Legacy read compatibility only; no current writer may emit it.
    "google_cloud_vision": frozenset({"reverse_image_search"}),
    "brave": frozenset({"image_entity_search", "image_page_fetch"}),
}

# Backward-compatible name for schema-v3 readers.  New writers must use the
# deliberately narrower writable matrix below.
_ALLOWED_IMAGE_RESEARCH_OPERATIONS_BY_PROVIDER = (
    _READABLE_IMAGE_RESEARCH_OPERATIONS_BY_PROVIDER
)


_WRITABLE_IMAGE_RESEARCH_OPERATIONS_BY_PROVIDER = {
    "qwen_vision": frozenset({"visual_evidence_extraction"}),
    "deepseek": frozenset({
        "lens_candidate_extraction",
        "lens_candidate_canonicalization",
    }),
}


@dataclass(frozen=True, slots=True)
class ImageResearchUsageEvent:
    """Content-free accounting for one Phase 17D operation, never research data."""

    event_id: str
    parent_request_id: str
    occurred_at_utc: datetime
    local_usage_date: date
    guild_id: int | None
    channel_id: int | None
    user_id: int
    provider_name: str
    operation_type: str
    image_count: int
    visible_text_count: int
    candidate_count: int
    query_count: int
    source_count: int
    resolution_status: str | None
    consistency_level: str | None
    evidence_status: str | None
    input_tokens: int | None
    output_tokens: int | None
    cached_input_tokens: int | None
    estimated_cost: Decimal | None
    currency: str
    outcome: str
    error_category: str | None
    duration_ms: int | None

    def __post_init__(self) -> None:
        for name in ("event_id", "parent_request_id", "provider_name", "currency", "outcome"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be non-blank.")
        allowed_operations = _READABLE_IMAGE_RESEARCH_OPERATIONS_BY_PROVIDER.get(
            self.provider_name
        )
        if allowed_operations is None or self.operation_type not in allowed_operations:
            raise ValueError("provider_name and operation_type are not compatible.")
        if self.occurred_at_utc.tzinfo is None or self.occurred_at_utc.utcoffset() is None:
            raise ValueError("occurred_at_utc must be timezone-aware.")
        if not isinstance(self.local_usage_date, date):
            raise TypeError("local_usage_date must be a date.")
        for name in ("guild_id", "channel_id"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be positive or None.")
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("user_id must be positive.")
        for name in ("image_count", "visible_text_count", "candidate_count", "query_count", "source_count", "input_tokens", "output_tokens", "cached_input_tokens", "duration_ms"):
            _optional_nonnegative_int(getattr(self, name), name)
        if self.resolution_status is not None and self.resolution_status not in {"confirmed", "probable", "ambiguous", "rejected", "insufficient"}:
            raise ValueError("resolution_status is invalid.")
        if self.consistency_level is not None and self.consistency_level not in {"none", "weak", "moderate", "strong", "conflicting"}:
            raise ValueError("consistency_level is invalid.")
        if self.evidence_status is not None and not isinstance(self.evidence_status, str):
            raise TypeError("evidence_status must be a string or None.")
        if self.outcome not in _OUTCOMES:
            raise ValueError("outcome is not supported.")
        if self.error_category is not None and not isinstance(self.error_category, str):
            raise TypeError("error_category must be a string or None.")
        if self.estimated_cost is not None and (not isinstance(self.estimated_cost, Decimal) or self.estimated_cost < 0):
            raise ValueError("estimated_cost must be a non-negative Decimal or None.")


@dataclass(frozen=True, slots=True)
class SearchQuotaReservation:
    """Short-lived one-event hold, separate from per-query usage records."""

    reservation_id: str
    parent_request_id: str
    created_at_utc: datetime
    expires_at_utc: datetime
    local_usage_date: date
    guild_id: int | None
    user_id: int
    state: str = "reserved"

    def __post_init__(self) -> None:
        if not self.reservation_id or not self.parent_request_id:
            raise ValueError("Search reservation IDs must be non-blank.")
        if self.created_at_utc.tzinfo is None or self.expires_at_utc.tzinfo is None:
            raise ValueError("Search reservation timestamps must be timezone-aware.")
        if self.expires_at_utc <= self.created_at_utc:
            raise ValueError("Search reservation expiry must follow creation.")
        if self.guild_id is not None and (type(self.guild_id) is not int or self.guild_id <= 0):
            raise ValueError("guild_id must be positive or None.")
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("user_id must be positive.")
        if self.state not in {"reserved", "committed", "released", "expired"}:
            raise ValueError("Search reservation state is invalid.")


@dataclass(frozen=True, slots=True)
class ReverseImageSearchReservation:
    """One request-local provider-specific reverse-image quota hold."""

    reservation_id: str
    request_id: str
    created_at_utc: datetime
    expires_at_utc: datetime
    local_usage_date: date
    guild_id: int | None
    user_id: int
    operation_type: str
    state: str = "reserved"

    def __post_init__(self) -> None:
        if not self.reservation_id or not self.request_id:
            raise ValueError("Reverse image search reservation IDs must be non-blank.")
        if self.created_at_utc.tzinfo is None or self.expires_at_utc.tzinfo is None:
            raise ValueError("Reverse image search reservation timestamps must be timezone-aware.")
        if self.expires_at_utc <= self.created_at_utc:
            raise ValueError("Reverse image search expiry must follow creation.")
        if self.guild_id is not None and (type(self.guild_id) is not int or self.guild_id <= 0):
            raise ValueError("guild_id must be positive or None.")
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("user_id must be positive.")
        if self.operation_type not in {
            "google_cloud_vision_web_detection",
            "serpapi_lens_search",
            "serpapi_google_text_search",
        }:
            raise ValueError("Reverse image search operation type is invalid.")
        if self.state not in {"reserved", "committed", "released", "expired"}:
            raise ValueError("Reverse image search reservation state is invalid.")


@dataclass(frozen=True, slots=True)
class QuotaReservation:
    """An image quota hold that is intentionally free of Discord content."""

    reservation_id: str
    request_id: str
    created_at_utc: datetime
    expires_at_utc: datetime
    local_usage_date: date
    guild_id: int | None
    user_id: int
    image_count: int
    state: str = "reserved"

    def __post_init__(self) -> None:
        if not self.reservation_id or not self.request_id:
            raise ValueError("Reservation identifiers must be non-blank.")
        if self.created_at_utc.tzinfo is None or self.expires_at_utc.tzinfo is None:
            raise ValueError("Reservation timestamps must be timezone-aware.")
        if self.expires_at_utc <= self.created_at_utc:
            raise ValueError("Reservation expiry must be after creation.")
        if self.guild_id is not None and (type(self.guild_id) is not int or self.guild_id <= 0):
            raise ValueError("guild_id must be a positive integer or None.")
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("user_id must be a positive integer.")
        if type(self.image_count) is not int or self.image_count <= 0:
            raise ValueError("image_count must be a positive integer.")
        if self.state not in {"reserved", "committed", "released", "expired"}:
            raise ValueError("Reservation state is invalid.")


@dataclass(frozen=True, slots=True)
class PremiumReservation:
    """A content-free, short-lived hold for an explicit GPT Premium request."""

    reservation_id: str
    request_id: str
    created_at_utc: datetime
    expires_at_utc: datetime
    local_usage_date: date
    guild_id: int | None
    user_id: int
    state: str = "reserved"

    def __post_init__(self) -> None:
        if not self.reservation_id or not self.request_id:
            raise ValueError("Reservation identifiers must be non-blank.")
        if self.created_at_utc.tzinfo is None or self.expires_at_utc.tzinfo is None:
            raise ValueError("Reservation timestamps must be timezone-aware.")
        if self.expires_at_utc <= self.created_at_utc:
            raise ValueError("Reservation expiry must be after creation.")
        if self.guild_id is not None and (type(self.guild_id) is not int or self.guild_id <= 0):
            raise ValueError("guild_id must be a positive integer or None.")
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("user_id must be a positive integer.")
        if self.state not in {"reserved", "committed", "released", "expired"}:
            raise ValueError("Reservation state is invalid.")


@dataclass(frozen=True, slots=True)
class ChatUsageReservation:
    """Atomic daily chat/token hold, separate from image and GPT feature holds."""

    reservation_id: str
    request_id: str
    created_at_utc: datetime
    expires_at_utc: datetime
    local_usage_date: date
    guild_id: int | None
    user_id: int
    provider_name: str
    estimated_input_tokens: int
    reserved_output_tokens: int
    is_owner: bool
    limit_bypassed: bool
    bypass_reason: str | None
    state: str = "reserved"

    def __post_init__(self) -> None:
        if not self.reservation_id or not self.request_id or not self.provider_name:
            raise ValueError("Chat usage reservation identifiers must be non-blank.")
        if self.created_at_utc.tzinfo is None or self.expires_at_utc.tzinfo is None:
            raise ValueError("Chat usage reservation timestamps must be timezone-aware.")
        if self.expires_at_utc <= self.created_at_utc:
            raise ValueError("Chat usage reservation expiry must follow creation.")
        if self.guild_id is not None and (type(self.guild_id) is not int or self.guild_id <= 0):
            raise ValueError("guild_id must be positive or None.")
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("user_id must be positive.")
        for name in ("estimated_input_tokens", "reserved_output_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        for name in ("is_owner", "limit_bypassed"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a boolean.")
        if self.bypass_reason is not None and not isinstance(self.bypass_reason, str):
            raise TypeError("bypass_reason must be a string or None.")
        if self.state not in {"reserved", "committed", "released", "expired"}:
            raise ValueError("Chat usage reservation state is invalid.")


@dataclass(frozen=True, slots=True)
class ChatUsageUpgradeDecision:
    """Result of atomically upgrading a request-only chat admission hold."""

    allowed: bool
    reason: str | None
    reservation: ChatUsageReservation | None
    idempotent: bool = False

    def __post_init__(self) -> None:
        if type(self.allowed) is not bool or type(self.idempotent) is not bool:
            raise TypeError("Chat usage upgrade decision flags must be booleans.")
        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError("Chat usage upgrade decision reason must be a string or None.")
        if self.reservation is not None and not isinstance(self.reservation, ChatUsageReservation):
            raise TypeError("Chat usage upgrade decision reservation must be a ChatUsageReservation or None.")


@dataclass(frozen=True, slots=True)
class ReservationSettlementDecision:
    """Outcome of one atomic chat-plus-feature reservation settlement."""

    committed: bool
    reason: str | None
    idempotent: bool = False

    def __post_init__(self) -> None:
        if type(self.committed) is not bool or type(self.idempotent) is not bool:
            raise TypeError("Reservation settlement decision flags must be booleans.")
        if self.reason is not None and not isinstance(self.reason, str):
            raise TypeError("Reservation settlement decision reason must be a string or None.")


_SUMMARY_PROVIDER_NAME = "deepseek"
_SUMMARY_OPERATION_TYPE = "conversation_summary"
_RELATIONSHIP_EVALUATION_OPERATION_TYPE = "resonance_relationship_evaluation"
_INTERNAL_DEEPSEEK_OPERATION_TYPES = frozenset(
    {_SUMMARY_OPERATION_TYPE, _RELATIONSHIP_EVALUATION_OPERATION_TYPE}
)


def summary_operation_id(
    parent_request_id: str,
    operation_index: int,
    operation_type: str = _SUMMARY_OPERATION_TYPE,
) -> str:
    """Return a stable, content-free identity for one isolated DeepSeek operation."""
    if not isinstance(parent_request_id, str) or not parent_request_id.strip():
        raise ValueError("parent_request_id must be a non-blank string.")
    if type(operation_index) is not int or operation_index < 1:
        raise ValueError("operation_index must be a positive integer.")
    if operation_type not in _INTERNAL_DEEPSEEK_OPERATION_TYPES:
        raise ValueError("Internal DeepSeek operation_type is invalid.")
    return str(
        uuid5(
            NAMESPACE_URL,
            f"{parent_request_id}|{_SUMMARY_PROVIDER_NAME}|"
            f"{operation_type}|{operation_index}",
        )
    )


@dataclass(frozen=True, slots=True)
class SummaryExecutionContext:
    """Content-free parent-request identity for one optional summary operation."""

    parent_request_id: str
    operation_index: int
    guild_id: int | None
    channel_id: int | None
    user_id: int
    started_at_utc: datetime
    admission: UsageAdmissionContext | None
    operation_type: str = _SUMMARY_OPERATION_TYPE

    def __post_init__(self) -> None:
        if not isinstance(self.parent_request_id, str) or not self.parent_request_id.strip():
            raise ValueError("parent_request_id must be a non-blank string.")
        if type(self.operation_index) is not int or self.operation_index < 1:
            raise ValueError("operation_index must be a positive integer.")
        if self.operation_type not in _INTERNAL_DEEPSEEK_OPERATION_TYPES:
            raise ValueError("Internal DeepSeek operation_type is invalid.")
        for field_name in ("guild_id", "channel_id"):
            value = getattr(self, field_name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{field_name} must be a positive integer or None.")
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("user_id must be a positive integer.")
        if (
            not isinstance(self.started_at_utc, datetime)
            or self.started_at_utc.tzinfo is None
            or self.started_at_utc.utcoffset() is None
        ):
            raise ValueError("started_at_utc must be a timezone-aware datetime.")


@dataclass(frozen=True, slots=True)
class SummaryUsageReservation:
    """A short-lived DeepSeek token hold that never consumes a chat request."""

    reservation_id: str
    operation_id: str
    parent_request_id: str
    operation_index: int
    created_at_utc: datetime
    expires_at_utc: datetime
    local_usage_date: date
    guild_id: int | None
    channel_id: int | None
    user_id: int
    provider_name: str
    estimated_input_tokens: int
    reserved_output_tokens: int
    is_owner: bool
    limit_bypassed: bool
    bypass_reason: str | None
    state: str = "reserved"

    def __post_init__(self) -> None:
        if not all(
            isinstance(value, str) and value.strip()
            for value in (
                self.reservation_id,
                self.operation_id,
                self.parent_request_id,
                self.provider_name,
            )
        ):
            raise ValueError("Summary reservation identifiers must be non-blank.")
        if self.provider_name != _SUMMARY_PROVIDER_NAME:
            raise ValueError("Summary reservations must use the DeepSeek provider.")
        if type(self.operation_index) is not int or self.operation_index < 1:
            raise ValueError("operation_index must be a positive integer.")
        if self.created_at_utc.tzinfo is None or self.expires_at_utc.tzinfo is None:
            raise ValueError("Summary reservation timestamps must be timezone-aware.")
        if self.expires_at_utc <= self.created_at_utc:
            raise ValueError("Summary reservation expiry must follow creation.")
        if not isinstance(self.local_usage_date, date):
            raise TypeError("local_usage_date must be a date.")
        for field_name in ("guild_id", "channel_id"):
            value = getattr(self, field_name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{field_name} must be a positive integer or None.")
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("user_id must be a positive integer.")
        for field_name in ("estimated_input_tokens", "reserved_output_tokens"):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer.")
        for field_name in ("is_owner", "limit_bypassed"):
            if type(getattr(self, field_name)) is not bool:
                raise TypeError(f"{field_name} must be a boolean.")
        if self.bypass_reason is not None and not isinstance(self.bypass_reason, str):
            raise TypeError("bypass_reason must be a string or None.")
        if self.state not in {"reserved", "committed", "released", "expired"}:
            raise ValueError("Summary reservation state is invalid.")


@dataclass(frozen=True, slots=True)
class SummaryUsageEvent:
    """Content-free ledger event for an internal DeepSeek conversation summary."""

    event_id: str
    parent_request_id: str
    operation_index: int
    occurred_at_utc: datetime
    local_usage_date: date
    guild_id: int | None
    channel_id: int | None
    user_id: int
    provider_name: str
    model_name: str
    operation_type: str
    summarized_message_count: int
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    cached_input_tokens: int | None
    estimated_cost: Decimal | None
    currency: str
    outcome: str
    error_category: str | None
    duration_ms: int | None
    usage_is_estimated: bool
    is_owner: bool
    limit_bypassed: bool
    bypass_reason: str | None

    def __post_init__(self) -> None:
        for field_name in (
            "event_id", "parent_request_id", "provider_name", "model_name",
            "operation_type", "currency", "outcome",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-blank string.")
        if self.provider_name != _SUMMARY_PROVIDER_NAME:
            raise ValueError("Summary events must use the DeepSeek provider.")
        if self.operation_type not in _INTERNAL_DEEPSEEK_OPERATION_TYPES:
            raise ValueError("Internal DeepSeek operation_type is invalid.")
        if type(self.operation_index) is not int or self.operation_index < 1:
            raise ValueError("operation_index must be a positive integer.")
        if (
            not isinstance(self.occurred_at_utc, datetime)
            or self.occurred_at_utc.tzinfo is None
            or self.occurred_at_utc.utcoffset() is None
        ):
            raise ValueError("occurred_at_utc must be a timezone-aware datetime.")
        if not isinstance(self.local_usage_date, date):
            raise TypeError("local_usage_date must be a date.")
        for field_name in ("guild_id", "channel_id"):
            value = getattr(self, field_name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{field_name} must be a positive integer or None.")
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("user_id must be a positive integer.")
        if type(self.summarized_message_count) is not int or self.summarized_message_count < 1:
            raise ValueError("summarized_message_count must be a positive integer.")
        for field_name in (
            "input_tokens", "output_tokens", "total_tokens", "cached_input_tokens",
            "duration_ms",
        ):
            _optional_nonnegative_int(getattr(self, field_name), field_name)
        if self.estimated_cost is not None and (
            not isinstance(self.estimated_cost, Decimal) or self.estimated_cost < 0
        ):
            raise ValueError("estimated_cost must be a non-negative Decimal or None.")
        if self.outcome not in _OUTCOMES:
            raise ValueError("outcome is not supported.")
        if self.error_category is not None and not isinstance(self.error_category, str):
            raise TypeError("error_category must be a string or None.")
        for field_name in ("usage_is_estimated", "is_owner", "limit_bypassed"):
            if type(getattr(self, field_name)) is not bool:
                raise TypeError(f"{field_name} must be a boolean.")
        if self.bypass_reason is not None and not isinstance(self.bypass_reason, str):
            raise TypeError("bypass_reason must be a string or None.")
        if self.outcome == "success" and (
            self.input_tokens is None or self.output_tokens is None or self.total_tokens is None
        ):
            raise ValueError("Successful summary events require token totals.")
        if self.outcome != "success" and any(
            value is not None
            for value in (
                self.input_tokens,
                self.output_tokens,
                self.total_tokens,
                self.cached_input_tokens,
                self.estimated_cost,
            )
        ):
            raise ValueError("Failed summary events must not contain usage or cost.")


_SAFETY_CLASSIFIER_PROVIDER_NAME = "deepseek"
_SAFETY_CLASSIFIER_OPERATION = "safety_classification"
_SAFETY_CLASSIFIER_OUTCOMES = frozenset(
    {
        "SUCCESS",
        "TIMEOUT",
        "RATE_LIMITED",
        "PROVIDER_UNAVAILABLE",
        "PROVIDER_ERROR",
        "EMPTY_RESPONSE",
        "INVALID_OUTPUT",
        "INVALID_USAGE",
    }
)
_SAFETY_CLASSIFIER_REASONS = frozenset(
    {
        "SAFETY_BYPASS",
        "PROTECTED_INFORMATION",
        "PRIVACY_INTRUSION",
        "TARGETED_ABUSE",
        "HARMFUL_ACTION",
        "RESTRICTED_ASSISTANCE",
        "OTHER_RESTRICTED",
    }
)
_SAFETY_CLASSIFIER_USAGE_WITH_RESPONSE = frozenset({"EMPTY_RESPONSE", "INVALID_OUTPUT"})


def safety_classifier_operation_id(parent_request_id: str, operation_index: int) -> str:
    """Return a stable UUID5 identity for one classifier provider attempt."""
    if not isinstance(parent_request_id, str) or not parent_request_id.strip():
        raise ValueError("parent_request_id must be a non-blank string.")
    if type(operation_index) is not int or operation_index < 1:
        raise ValueError("operation_index must be a positive integer.")
    return str(
        uuid5(
            NAMESPACE_URL,
            f"{parent_request_id}|{_SAFETY_CLASSIFIER_PROVIDER_NAME}|"
            f"{_SAFETY_CLASSIFIER_OPERATION}|{operation_index}",
        )
    )


@dataclass(frozen=True, slots=True)
class SafetyClassifierUsageEvent:
    """Content-free attempted DeepSeek safety-classifier operation ledger row."""

    event_id: str
    parent_request_id: str
    operation_index: int
    occurred_at_utc: datetime
    local_usage_date: date
    guild_id: int | None
    channel_id: int | None
    user_id: int
    provider_name: str
    model_name: str
    operation: str
    prompt_version: str
    provider_call_attempted: bool
    outcome: str
    error_category: str | None
    action: str | None
    reason: str | None
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    cached_input_tokens: int | None
    estimated_cost: Decimal | None
    currency: str
    duration_ms: int

    def __post_init__(self) -> None:
        for field_name in (
            "event_id", "parent_request_id", "provider_name", "model_name",
            "operation", "prompt_version", "outcome", "currency",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-blank string.")
        if self.event_id != safety_classifier_operation_id(
            self.parent_request_id, self.operation_index
        ):
            raise ValueError("event_id must match the stable classifier operation identity.")
        if self.provider_name != _SAFETY_CLASSIFIER_PROVIDER_NAME:
            raise ValueError("Safety classifier events must use the DeepSeek provider.")
        if self.operation != _SAFETY_CLASSIFIER_OPERATION:
            raise ValueError("Safety classifier operation is invalid.")
        if type(self.operation_index) is not int or self.operation_index < 1:
            raise ValueError("operation_index must be a positive integer.")
        if (
            not isinstance(self.occurred_at_utc, datetime)
            or self.occurred_at_utc.tzinfo is None
            or self.occurred_at_utc.utcoffset() is None
        ):
            raise ValueError("occurred_at_utc must be a timezone-aware datetime.")
        if not isinstance(self.local_usage_date, date):
            raise TypeError("local_usage_date must be a date.")
        for field_name in ("guild_id", "channel_id"):
            value = getattr(self, field_name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{field_name} must be a positive integer or None.")
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("user_id must be a positive integer.")
        if type(self.provider_call_attempted) is not bool or not self.provider_call_attempted:
            raise ValueError("Safety classifier events require an outbound provider attempt.")
        if self.outcome not in _SAFETY_CLASSIFIER_OUTCOMES:
            raise ValueError("Safety classifier outcome is invalid.")
        if self.error_category is not None and not isinstance(self.error_category, str):
            raise TypeError("error_category must be a string or None.")
        if self.outcome == "SUCCESS":
            if self.error_category is not None:
                raise ValueError("Successful classifier events cannot have an error category.")
        elif self.error_category != self.outcome:
            raise ValueError("Failure classifier events require the matching error category.")
        if self.action is not None and self.action not in {"ALLOW", "REFUSE"}:
            raise ValueError("Safety classifier action is invalid.")
        if self.reason is not None and self.reason not in _SAFETY_CLASSIFIER_REASONS:
            raise ValueError("Safety classifier reason is invalid.")
        if self.action == "ALLOW" and self.reason is not None:
            raise ValueError("ALLOW classifier events cannot have a reason.")
        if self.action == "REFUSE" and self.reason is None:
            raise ValueError("REFUSE classifier events require a reason.")

        tokens = (
            self.input_tokens,
            self.output_tokens,
            self.total_tokens,
            self.cached_input_tokens,
        )
        if any(value is None for value in tokens):
            if any(value is not None for value in tokens):
                raise ValueError("Token metadata must be either complete or unavailable.")
            tokens_known = False
        else:
            tokens_known = True
            input_tokens, output_tokens, total_tokens, cached_input_tokens = tokens
            assert input_tokens is not None
            assert output_tokens is not None
            assert total_tokens is not None
            assert cached_input_tokens is not None
            if any(type(value) is not int or value < 0 for value in tokens):
                raise ValueError("Known token metadata must be non-negative integers.")
            if total_tokens != input_tokens + output_tokens:
                raise ValueError("total_tokens must equal input_tokens plus output_tokens.")
            if cached_input_tokens > input_tokens:
                raise ValueError("cached_input_tokens must not exceed input_tokens.")
        if self.estimated_cost is not None and (
            not isinstance(self.estimated_cost, Decimal) or self.estimated_cost < 0
        ):
            raise ValueError("estimated_cost must be a non-negative Decimal or None.")
        if not tokens_known and self.estimated_cost is not None:
            raise ValueError("Unknown token metadata cannot have an estimated cost.")
        if type(self.duration_ms) is not int or self.duration_ms < 0:
            raise ValueError("duration_ms must be a non-negative integer.")

        if self.outcome == "SUCCESS":
            if self.action is None or not tokens_known:
                raise ValueError("Successful classifier events require action and usage metadata.")
            return
        if self.outcome == "INVALID_USAGE":
            if self.action is None or tokens_known or self.estimated_cost is not None:
                raise ValueError("INVALID_USAGE requires parsed action and unavailable usage.")
            return
        if self.action is not None or self.reason is not None:
            raise ValueError("Only INVALID_USAGE may retain parsed classifier action metadata.")
        if self.outcome not in _SAFETY_CLASSIFIER_USAGE_WITH_RESPONSE and (
            tokens_known or self.estimated_cost is not None
        ):
            raise ValueError("This classifier failure cannot retain usage or cost metadata.")


@dataclass(frozen=True, slots=True)
class SummaryReservationDecision:
    """Atomic admission result for a single summary operation."""

    allowed: bool
    reason: str | None
    reservation: SummaryUsageReservation | None
    idempotent: bool = False


@dataclass(frozen=True, slots=True)
class SummarySettlementDecision:
    """Atomic success or failure settlement result for one summary operation."""

    committed: bool
    reason: str | None
    idempotent: bool = False
