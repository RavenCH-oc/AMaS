"""Immutable, provider-neutral values for deterministic search decisions.

These values retain only request-local research state.  They are deliberately
not ConversationMessage values and must never be written to durable memory.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from types import MappingProxyType
from urllib.parse import urlparse

from services.image_input import ImageInput
from .temporal_types import DateConfidence, TemporalStatus
from .page_models import (
    EvidencePassage,
    ExtractedDocument,
    FetchedPage,
    InjectionAssessment,
    PageQualityAssessment,
)


class SearchMode(str, Enum):
    NONE = "none"
    AUTO = "auto"
    REQUIRED = "required"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class SearchOverride(str, Enum):
    DEFAULT = "default"
    FORCE_SEARCH = "force_search"
    DISABLE_SEARCH = "disable_search"


class ImageResearchIntent(str, Enum):
    """Deterministic intent for image turns; it is never a model decision."""

    VISIBLE_DESCRIPTION = "visible_description"
    TEXT_READING = "text_reading"
    COMPONENT_INSPECTION = "component_inspection"
    EXTERNAL_IDENTIFICATION = "external_identification"
    CURRENT_ENTITY_RESEARCH = "current_entity_research"
    VERIFICATION = "verification"
    COMPARISON = "comparison"
    INSUFFICIENT = "insufficient"


class ImageClueExtractionStatus(str, Enum):
    SUFFICIENT = "sufficient"
    INSUFFICIENT = "insufficient"
    NO_SEARCH_NEEDED = "no_search_needed"


class AnswerEvidenceStatus(str, Enum):
    DIRECT_NO_SEARCH = "direct_no_search"
    SEARCH_VERIFIED_PAGES = "search_verified_pages"
    SEARCH_GROUNDED_SNIPPETS = "search_grounded_snippets"
    SEARCH_PARTIAL = "search_partial"
    SEARCH_FAILED = "search_failed"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNVERIFIED_DIRECT_ANSWER = "unverified_direct_answer"


class SearchFreshness(str, Enum):
    """A validated age filter; custom ranges remain explicit on ``SearchQuery``."""

    DAY = "day"
    WEEK = "week"
    MONTH = "month"
    YEAR = "year"
    CUSTOM = "custom"

    def brave_value(self, *, start_date: date | None = None, end_date: date | None = None) -> str:
        values = {
            SearchFreshness.DAY: "pd",
            SearchFreshness.WEEK: "pw",
            SearchFreshness.MONTH: "pm",
            SearchFreshness.YEAR: "py",
        }
        if self is not SearchFreshness.CUSTOM:
            return values[self]
        if start_date is None or end_date is None or start_date > end_date:
            raise ValueError("Custom search freshness requires an ordered date range.")
        return f"{start_date.isoformat()}to{end_date.isoformat()}"


class SourceType(str, Enum):
    OFFICIAL = "official"
    GOVERNMENT = "government"
    PRIMARY = "primary"
    NEWS = "news"
    DOCUMENTATION = "documentation"
    ACADEMIC = "academic"
    COMMUNITY = "community"
    COMMERCIAL = "commercial"
    UNKNOWN = "unknown"


class EvidenceLevel(str, Enum):
    NONE = "none"
    WEAK = "weak"
    MODERATE = "moderate"
    STRONG = "strong"


def _aware(value: datetime, name: str) -> None:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware datetime.")


def _nonblank(value: str, name: str, *, maximum: int | None = None) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-blank string.")
    if maximum is not None and len(value) > maximum:
        raise ValueError(f"{name} exceeds its maximum length.")


@dataclass(frozen=True, slots=True)
class SearchDecision:
    mode: SearchMode
    reason_codes: tuple[str, ...]
    matched_signals: tuple[str, ...]
    confidence: str
    image_clue_extraction_required: bool
    user_explicitly_requested_search: bool
    image_research_intent: ImageResearchIntent | None = None
    generated_at_utc: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if not isinstance(self.mode, SearchMode):
            raise TypeError("mode must be a SearchMode.")
        for name, values in (("reason_codes", self.reason_codes), ("matched_signals", self.matched_signals)):
            if not isinstance(values, tuple) or not all(isinstance(item, str) and item for item in values):
                raise TypeError(f"{name} must be a tuple of non-blank strings.")
        if self.confidence not in {"high", "medium", "low"}:
            raise ValueError("confidence must be high, medium, or low.")
        if type(self.image_clue_extraction_required) is not bool or type(self.user_explicitly_requested_search) is not bool:
            raise TypeError("SearchDecision flags must be booleans.")
        if self.image_research_intent is not None and not isinstance(self.image_research_intent, ImageResearchIntent):
            raise TypeError("image_research_intent must be ImageResearchIntent or None.")
        _aware(self.generated_at_utc, "generated_at_utc")


@dataclass(frozen=True, slots=True)
class SearchPolicyInput:
    user_text: str
    has_images: bool = False
    image_count: int = 0
    is_explicit_search_command: bool = False
    is_reply_to_previous_assistant: bool = False
    previous_assistant_answer_exists: bool = False
    user_requested_verification: bool = False
    user_claims_information_is_new: bool = False
    provider_intent: object | None = None
    locale: str | None = None

    def __post_init__(self) -> None:
        _nonblank(self.user_text, "user_text", maximum=20_000)
        if type(self.has_images) is not bool or type(self.is_explicit_search_command) is not bool:
            raise TypeError("SearchPolicyInput flags must be booleans.")
        if type(self.image_count) is not int or self.image_count < 0:
            raise ValueError("image_count must be a non-negative integer.")
        if bool(self.image_count) != self.has_images:
            raise ValueError("has_images and image_count must agree.")
        for name in ("is_reply_to_previous_assistant", "previous_assistant_answer_exists", "user_requested_verification", "user_claims_information_is_new"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a boolean.")
        if self.locale is not None and (not isinstance(self.locale, str) or not self.locale.strip()):
            raise ValueError("locale must be a non-blank string or None.")


@dataclass(frozen=True, slots=True)
class ImageSearchClue:
    clue_type: str
    text: str
    confidence: str
    source_image_index: int
    directly_visible: bool

    def __post_init__(self) -> None:
        if self.clue_type not in {
            "brand", "product_name", "model_number", "version", "date", "person_name",
            "organization", "headline", "ui_title", "error_code", "location_text",
            "distinctive_phrase", "other",
        }:
            raise ValueError("clue_type is invalid.")
        _nonblank(self.text, "text", maximum=2_000)
        if self.confidence not in {"high", "medium", "low"}:
            raise ValueError("confidence must be high, medium, or low.")
        if type(self.source_image_index) is not int or self.source_image_index < 0:
            raise ValueError("source_image_index must be a non-negative integer.")
        if type(self.directly_visible) is not bool:
            raise TypeError("directly_visible must be a boolean.")


@dataclass(frozen=True, slots=True)
class ImageClueExtractionRequest:
    images: tuple[ImageInput, ...]
    max_clue_characters: int

    def __post_init__(self) -> None:
        if not isinstance(self.images, tuple) or not self.images:
            raise ValueError("images must be a non-empty tuple.")
        if not all(isinstance(image, ImageInput) for image in self.images):
            raise TypeError("images must contain ImageInput values.")
        if type(self.max_clue_characters) is not int or self.max_clue_characters <= 0:
            raise ValueError("max_clue_characters must be positive.")


@dataclass(frozen=True, slots=True)
class ImageClueExtractionResult:
    status: ImageClueExtractionStatus
    clues: tuple[ImageSearchClue, ...]
    suggested_queries: tuple[str, ...]
    visible_evidence_summary: str
    insufficient_reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, ImageClueExtractionStatus):
            raise TypeError("status must be an ImageClueExtractionStatus.")
        if not isinstance(self.clues, tuple) or not all(isinstance(item, ImageSearchClue) for item in self.clues):
            raise TypeError("clues must be a tuple of ImageSearchClue values.")
        if not isinstance(self.suggested_queries, tuple) or not all(isinstance(item, str) and item.strip() for item in self.suggested_queries):
            raise TypeError("suggested_queries must be a tuple of non-blank strings.")
        if not isinstance(self.visible_evidence_summary, str):
            raise TypeError("visible_evidence_summary must be a string.")
        if self.insufficient_reason is not None and not isinstance(self.insufficient_reason, str):
            raise TypeError("insufficient_reason must be a string or None.")
        if self.status is ImageClueExtractionStatus.SUFFICIENT and not self.clues:
            raise ValueError("A sufficient result must contain visible clues.")
        if self.status is ImageClueExtractionStatus.INSUFFICIENT and not self.insufficient_reason:
            raise ValueError("An insufficient result must contain a reason.")


@dataclass(frozen=True, slots=True)
class SearchQuery:
    query_id: str
    text: str
    source: str
    priority: int
    language: str | None = None
    freshness: SearchFreshness | None = None
    freshness_start_date: date | None = None
    freshness_end_date: date | None = None

    def __post_init__(self) -> None:
        _nonblank(self.query_id, "query_id", maximum=128)
        _nonblank(self.text, "text", maximum=500)
        if self.source not in {
            "user_explicit", "policy_generated", "temporal_followup",
            "image_visible_clue", "correction_verification", "fake_test",
            "lyric_exact", "lyric_exact_with_keyword", "lyric_relaxed",
            "lyric_localized_title", "lyric_localized_work",
        }:
            raise ValueError("SearchQuery source is invalid.")
        if type(self.priority) is not int or self.priority < 0:
            raise ValueError("priority must be a non-negative integer.")
        if self.language is not None and (not isinstance(self.language, str) or not self.language.strip()):
            raise ValueError("language must be a non-blank string or None.")
        if self.freshness is not None and not isinstance(self.freshness, SearchFreshness):
            raise TypeError("freshness must be a SearchFreshness or None.")
        if self.freshness is SearchFreshness.CUSTOM:
            if (
                type(self.freshness_start_date) is not date
                or type(self.freshness_end_date) is not date
            ):
                raise TypeError("Custom freshness dates must be date values.")
            self.freshness.brave_value(
                start_date=self.freshness_start_date, end_date=self.freshness_end_date
            )
        elif self.freshness_start_date is not None or self.freshness_end_date is not None:
            raise ValueError("Freshness dates are only allowed for custom freshness.")


@dataclass(frozen=True, slots=True)
class SearchPlan:
    decision: SearchDecision
    queries: tuple[SearchQuery, ...]
    requires_multiple_sources: bool
    preferred_source_types: tuple[str, ...]
    allow_direct_answer_on_failure: bool

    def __post_init__(self) -> None:
        if not isinstance(self.decision, SearchDecision):
            raise TypeError("decision must be a SearchDecision.")
        if not isinstance(self.queries, tuple) or not all(isinstance(item, SearchQuery) for item in self.queries):
            raise TypeError("queries must be a tuple of SearchQuery values.")
        if self.decision.mode is SearchMode.REQUIRED and not self.queries:
            raise ValueError("A required search plan needs at least one query.")
        if type(self.requires_multiple_sources) is not bool or type(self.allow_direct_answer_on_failure) is not bool:
            raise TypeError("SearchPlan flags must be booleans.")
        if not isinstance(self.preferred_source_types, tuple) or not all(isinstance(item, str) and item for item in self.preferred_source_types):
            raise TypeError("preferred_source_types must be a tuple of strings.")


@dataclass(frozen=True, slots=True)
class SearchExecutionContext:
    request_id: str
    guild_id: int | None
    channel_id: int | None
    user_id: int
    started_at_utc: datetime
    query_index: int = 1
    query_count_total: int = 1
    current_local_date: date | None = None

    def __post_init__(self) -> None:
        _nonblank(self.request_id, "request_id", maximum=128)
        for field_name in ("guild_id", "channel_id"):
            value = getattr(self, field_name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{field_name} must be positive or None.")
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("user_id must be a positive integer.")
        if type(self.query_index) is not int or self.query_index <= 0:
            raise ValueError("query_index must be a positive integer.")
        if type(self.query_count_total) is not int or self.query_count_total <= 0:
            raise ValueError("query_count_total must be a positive integer.")
        if self.query_index > self.query_count_total:
            raise ValueError("query_index cannot exceed query_count_total.")
        if self.current_local_date is not None and type(self.current_local_date) is not date:
            raise TypeError("current_local_date must be a date or None.")
        _aware(self.started_at_utc, "started_at_utc")


@dataclass(frozen=True, slots=True)
class SearchResultItem:
    result_id: str
    title: str
    url: str
    snippet: str
    source_domain: str
    published_at: datetime | None
    retrieved_at_utc: datetime
    rank: int
    source_type: SourceType | str
    provider_name: str
    originating_query_index: int = 1
    updated_at: datetime | None = None
    result_type: str = "organic"

    def __post_init__(self) -> None:
        for name in ("result_id", "title", "url", "source_domain", "provider_name"):
            _nonblank(getattr(self, name), name, maximum=2_000)
        source_type = self.source_type
        if isinstance(source_type, str):
            try:
                source_type = SourceType(source_type.casefold())
            except ValueError:
                source_type = SourceType.UNKNOWN
            object.__setattr__(self, "source_type", source_type)
        if not isinstance(source_type, SourceType):
            raise TypeError("source_type must be a SourceType or string.")
        if not isinstance(self.snippet, str) or len(self.snippet) > 8_000:
            raise ValueError("snippet must be a string of at most 8000 characters.")
        parsed = urlparse(self.url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Search result URLs must be absolute HTTP(S) URLs.")
        if parsed.username or parsed.password:
            raise ValueError("Search result URLs must not contain credentials.")
        if self.published_at is not None:
            _aware(self.published_at, "published_at")
        if self.updated_at is not None:
            _aware(self.updated_at, "updated_at")
        _aware(self.retrieved_at_utc, "retrieved_at_utc")
        if type(self.rank) is not int or self.rank < 1:
            raise ValueError("rank must be a positive integer.")
        if type(self.originating_query_index) is not int or self.originating_query_index < 1:
            raise ValueError("originating_query_index must be a positive integer.")
        _nonblank(self.result_type, "result_type", maximum=64)


@dataclass(frozen=True, slots=True)
class SearchResponse:
    query: SearchQuery
    items: tuple[SearchResultItem, ...]
    provider_name: str
    request_duration_ms: int
    success: bool
    error_code: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.query, SearchQuery):
            raise TypeError("query must be a SearchQuery.")
        if not isinstance(self.items, tuple) or not all(isinstance(item, SearchResultItem) for item in self.items):
            raise TypeError("items must be a tuple of SearchResultItem values.")
        _nonblank(self.provider_name, "provider_name", maximum=128)
        if type(self.request_duration_ms) is not int or self.request_duration_ms < 0:
            raise ValueError("request_duration_ms must be non-negative.")
        if type(self.success) is not bool:
            raise TypeError("success must be a boolean.")
        if self.error_code is not None and not isinstance(self.error_code, str):
            raise TypeError("error_code must be a string or None.")
        if not self.success and self.items:
            raise ValueError("A failed response must not contain result items.")


@dataclass(frozen=True, slots=True)
class CitationReference:
    citation_id: str
    result_id: str
    title: str
    source_domain: str
    url: str
    published_at: datetime | None
    accessed_at_utc: datetime

    def __post_init__(self) -> None:
        for name in ("citation_id", "result_id", "title", "source_domain", "url"):
            _nonblank(getattr(self, name), name, maximum=2_000)
        parsed = urlparse(self.url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("Citation URL must be a credential-free HTTP(S) URL.")
        if self.published_at is not None:
            _aware(self.published_at, "published_at")
        _aware(self.accessed_at_utc, "accessed_at_utc")


@dataclass(frozen=True, slots=True)
class SearchAnswerResult:
    text: str
    evidence_status: AnswerEvidenceStatus
    search_decision: SearchDecision
    source_count: int
    query_count: int
    final_provider_name: str | None
    usage_events: tuple[object, ...]
    should_persist: bool

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("text must be a string.")
        if not isinstance(self.evidence_status, AnswerEvidenceStatus):
            raise TypeError("evidence_status must be an AnswerEvidenceStatus.")
        if not isinstance(self.search_decision, SearchDecision):
            raise TypeError("search_decision must be a SearchDecision.")
        for name in ("source_count", "query_count"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be non-negative.")
        if self.final_provider_name is not None and not isinstance(self.final_provider_name, str):
            raise TypeError("final_provider_name must be a string or None.")
        if not isinstance(self.usage_events, tuple) or type(self.should_persist) is not bool:
            raise TypeError("SearchAnswerResult values are invalid.")


@dataclass(frozen=True, slots=True)
class NormalizedSearchEvidence:
    """Deterministically bounded temporary results, never a persistence model."""

    items: tuple[SearchResultItem, ...]
    original_result_count: int
    usable_result_count: int
    duplicate_count: int
    deduplicated_result_count: int
    blocked_result_count: int
    result_limit_rejected_count: int
    query_count: int
    source_domain_count: int
    official_source_count: int
    newest_published_at: datetime | None
    evidence_character_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.items, tuple) or not all(isinstance(item, SearchResultItem) for item in self.items):
            raise TypeError("items must be SearchResultItem values.")
        for name in (
            "original_result_count", "usable_result_count", "duplicate_count",
            "deduplicated_result_count", "blocked_result_count",
            "result_limit_rejected_count", "query_count", "source_domain_count",
            "official_source_count", "evidence_character_count",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.deduplicated_result_count < self.usable_result_count:
            raise ValueError("deduplicated_result_count must cover usable_result_count.")
        if self.newest_published_at is not None:
            _aware(self.newest_published_at, "newest_published_at")


@dataclass(frozen=True, slots=True)
class EvidenceAssessment:
    usable: bool
    evidence_level: EvidenceLevel
    reason_codes: tuple[str, ...]
    usable_source_count: int
    independent_domain_count: int
    official_source_present: bool
    date_match: bool
    entity_match: bool

    def __post_init__(self) -> None:
        if not isinstance(self.evidence_level, EvidenceLevel):
            raise TypeError("evidence_level must be an EvidenceLevel.")
        if type(self.usable) is not bool or type(self.official_source_present) is not bool or type(self.date_match) is not bool or type(self.entity_match) is not bool:
            raise TypeError("EvidenceAssessment booleans are invalid.")
        if not isinstance(self.reason_codes, tuple) or not all(isinstance(item, str) for item in self.reason_codes):
            raise TypeError("reason_codes must be a tuple of strings.")
        for name in ("usable_source_count", "independent_domain_count"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative.")


@dataclass(frozen=True, slots=True)
class SearchEvidenceItem:
    citation_id: int
    title: str
    source_domain: str
    url: str
    snippet: str
    published_at: datetime | None
    rank: int
    source_type: SourceType
    originating_query_index: int
    result_id: str = ""
    updated_at: datetime | None = None
    date_confidence: DateConfidence = DateConfidence.UNAVAILABLE
    age_days: int | None = None
    temporal_status: TemporalStatus = TemporalStatus.UNDATED
    provider_name: str = "unknown"
    result_type: str = "organic"

    def __post_init__(self) -> None:
        if type(self.citation_id) is not int or self.citation_id <= 0:
            raise ValueError("citation_id must be a positive integer.")
        for name in ("title", "source_domain", "url"):
            _nonblank(getattr(self, name), name, maximum=2_000)
        _nonblank(self.provider_name, "provider_name", maximum=128)
        _nonblank(self.result_type, "result_type", maximum=64)
        if not isinstance(self.snippet, str):
            raise TypeError("snippet must be a string.")
        if self.published_at is not None:
            _aware(self.published_at, "published_at")
        if self.updated_at is not None:
            _aware(self.updated_at, "updated_at")
        if not isinstance(self.date_confidence, DateConfidence):
            raise TypeError("date_confidence must be a DateConfidence.")
        if self.age_days is not None and (
            type(self.age_days) is not int or self.age_days < 0
        ):
            raise ValueError("age_days must be a non-negative integer or None.")
        if not isinstance(self.temporal_status, TemporalStatus):
            raise TypeError("temporal_status must be a TemporalStatus.")
        if type(self.rank) is not int or self.rank < 1 or type(self.originating_query_index) is not int or self.originating_query_index < 1:
            raise ValueError("evidence ranks must be positive integers.")
        if not isinstance(self.source_type, SourceType):
            raise TypeError("source_type must be a SourceType.")
        if not self.result_id:
            object.__setattr__(self, "result_id", f"search-result-{self.citation_id}")
        _nonblank(self.result_id, "result_id", maximum=256)


@dataclass(frozen=True, slots=True)
class SearchEvidenceBundle:
    query_summary: str
    evidence_level: EvidenceLevel
    items: tuple[SearchEvidenceItem, ...]
    generated_at_utc: datetime
    searched_freshness: tuple[SearchFreshness, ...]
    limitations: tuple[str, ...]
    temporal_question: bool = False
    dated_source_count: int = 0
    undated_source_count: int = 0
    recent_source_count: int = 0
    old_source_count: int = 0
    expired_prediction_count: int = 0
    followup_temporal_query_count: int = 0
    newest_source_age_days: int | None = None
    only_stale_temporal_sources: bool = False

    def __post_init__(self) -> None:
        _nonblank(self.query_summary, "query_summary", maximum=1_000)
        if not isinstance(self.evidence_level, EvidenceLevel):
            raise TypeError("evidence_level must be an EvidenceLevel.")
        if not isinstance(self.items, tuple) or not all(isinstance(item, SearchEvidenceItem) for item in self.items):
            raise TypeError("items must be SearchEvidenceItem values.")
        if tuple(item.citation_id for item in self.items) != tuple(range(1, len(self.items) + 1)):
            raise ValueError("citation IDs must be contiguous and program assigned.")
        _aware(self.generated_at_utc, "generated_at_utc")
        if not isinstance(self.searched_freshness, tuple) or not all(isinstance(item, SearchFreshness) for item in self.searched_freshness):
            raise TypeError("searched_freshness must be SearchFreshness values.")
        if not isinstance(self.limitations, tuple) or not all(isinstance(item, str) for item in self.limitations):
            raise TypeError("limitations must be a tuple of strings.")
        if type(self.temporal_question) is not bool or type(self.only_stale_temporal_sources) is not bool:
            raise TypeError("temporal evidence flags must be booleans.")
        for name in (
            "dated_source_count", "undated_source_count", "recent_source_count",
            "old_source_count", "expired_prediction_count",
            "followup_temporal_query_count",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.newest_source_age_days is not None and (
            type(self.newest_source_age_days) is not int
            or self.newest_source_age_days < 0
        ):
            raise ValueError("newest_source_age_days must be a non-negative integer or None.")


@dataclass(frozen=True, slots=True)
class ResearchScratchState:
    """Explicit request-RAM-only research values; it has no persistence API."""

    decision: SearchDecision
    clue_result: ImageClueExtractionResult | None = None
    plan: SearchPlan | None = None
    responses: tuple[SearchResponse, ...] = ()
    selected_page_result_ids: tuple[str, ...] = ()
    fetched_pages: tuple[FetchedPage, ...] = ()
    extracted_documents: tuple[ExtractedDocument, ...] = ()
    page_quality_assessments: tuple[PageQualityAssessment, ...] = ()
    injection_assessments: tuple[InjectionAssessment, ...] = ()
    evidence_passages: tuple[EvidencePassage, ...] = ()
    # Phase 17D additions deliberately remain opaque here to avoid a model-layer
    # import cycle.  Their concrete immutable types are validated locally.
    visual_evidence_report: object | None = None
    entity_candidates: tuple[object, ...] = ()
    candidate_search_plan: object | None = None
    entity_resolution: object | None = None
    visual_web_consistency: object | None = None
    final_image_research_bundle: object | None = None
    visual_extraction_json: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.decision, SearchDecision):
            raise TypeError("decision must be a SearchDecision.")
        if self.clue_result is not None and not isinstance(self.clue_result, ImageClueExtractionResult):
            raise TypeError("clue_result must be an ImageClueExtractionResult or None.")
        if self.plan is not None and not isinstance(self.plan, SearchPlan):
            raise TypeError("plan must be a SearchPlan or None.")
        if not isinstance(self.responses, tuple) or not all(isinstance(item, SearchResponse) for item in self.responses):
            raise TypeError("responses must be a tuple of SearchResponse values.")
        if not isinstance(self.selected_page_result_ids, tuple) or not all(
            isinstance(item, str) and item for item in self.selected_page_result_ids
        ):
            raise TypeError("selected_page_result_ids must be a tuple of IDs.")
        for name, item_type in (
            ("fetched_pages", FetchedPage),
            ("extracted_documents", ExtractedDocument),
            ("page_quality_assessments", PageQualityAssessment),
            ("injection_assessments", InjectionAssessment),
            ("evidence_passages", EvidencePassage),
        ):
            values = getattr(self, name)
            if not isinstance(values, tuple) or not all(isinstance(item, item_type) for item in values):
                raise TypeError(f"{name} contains invalid request-local values.")
        from .entity_models import (
            CandidateSearchPlan, EntityCandidate, EntityResolutionResult,
            FinalImageResearchBundle, VisualWebConsistencyAssessment,
        )
        from .visual_evidence_models import VisualEvidenceReport
        if self.visual_evidence_report is not None and not isinstance(self.visual_evidence_report, VisualEvidenceReport):
            raise TypeError("visual_evidence_report must be VisualEvidenceReport or None.")
        if not isinstance(self.entity_candidates, tuple) or not all(isinstance(item, EntityCandidate) for item in self.entity_candidates):
            raise TypeError("entity_candidates must contain EntityCandidate values.")
        if self.candidate_search_plan is not None and not isinstance(self.candidate_search_plan, CandidateSearchPlan):
            raise TypeError("candidate_search_plan must be CandidateSearchPlan or None.")
        if self.entity_resolution is not None and not isinstance(self.entity_resolution, EntityResolutionResult):
            raise TypeError("entity_resolution must be EntityResolutionResult or None.")
        if self.visual_web_consistency is not None and not isinstance(self.visual_web_consistency, VisualWebConsistencyAssessment):
            raise TypeError("visual_web_consistency must be VisualWebConsistencyAssessment or None.")
        if self.final_image_research_bundle is not None and not isinstance(self.final_image_research_bundle, FinalImageResearchBundle):
            raise TypeError("final_image_research_bundle must be FinalImageResearchBundle or None.")
        if self.visual_extraction_json is not None and not isinstance(self.visual_extraction_json, str):
            raise TypeError("visual_extraction_json must be a string or None.")


def immutable_mapping(value: Mapping[str, object]) -> Mapping[str, object]:
    """Return a shallow immutable metadata mapping for narrow test adapters."""
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise TypeError("mapping keys must be strings.")
    return MappingProxyType(dict(value))
