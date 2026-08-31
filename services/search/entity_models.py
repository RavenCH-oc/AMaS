"""Immutable request-only candidate, resolution, consistency, and final-bundle models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from .models import SearchFreshness, SearchQuery
from .page_models import EvidencePassage, PageEvidenceSource


class EntityCandidateType(str, Enum):
    PRODUCT = "product"
    SOFTWARE = "software"
    SOFTWARE_TITLE = "software_title"
    VERSION = "version"
    EVENT = "event"
    ORGANIZATION = "organization"
    GAME_TITLE = "game_title"
    WORK_TITLE = "work_title"
    CHARACTER_NAME = "character_name"
    PERSON_NAME = "person_name"
    UNKNOWN_NAMED_ENTITY = "unknown_named_entity"
    LOCATION = "location"
    DOCUMENT = "document"
    OTHER = "other"


class EntityResolutionStatus(str, Enum):
    CONFIRMED = "confirmed"
    PROBABLE = "probable"
    AMBIGUOUS = "ambiguous"
    REJECTED = "rejected"
    INSUFFICIENT = "insufficient"


class ConsistencyLevel(str, Enum):
    NONE = "none"
    WEAK = "weak"
    MODERATE = "moderate"
    STRONG = "strong"
    CONFLICTING = "conflicting"


_GENERATION_SOURCES = frozenset({
    "exact_visible_text", "search_result_title", "official_page", "combined_clues",
    "combined_title_clues", "generic_visible_text", "fallback_hypothesis",
    "user_challenged_claim",
})


def _score(value: float, name: str) -> None:
    if type(value) not in (int, float) or not 0 <= float(value) <= 1:
        raise ValueError(f"{name} must be from 0 through 1.")


def _nonblank(value: str, name: str, maximum: int = 500) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{name} must be a bounded non-blank string.")


@dataclass(frozen=True, slots=True)
class EntityCandidate:
    candidate_id: str
    candidate_type: EntityCandidateType
    canonical_name: str
    aliases: tuple[str, ...]
    originating_clue_ids: tuple[str, ...]
    generation_source: str
    initial_score: float
    direct_text_support: bool
    visual_feature_support: bool
    date_support: bool
    uncertainty_notes: tuple[str, ...]

    def __post_init__(self) -> None:
        _nonblank(self.candidate_id, "candidate_id", 128)
        if not isinstance(self.candidate_type, EntityCandidateType):
            raise TypeError("candidate_type must be EntityCandidateType.")
        _nonblank(self.canonical_name, "canonical_name")
        if not isinstance(self.aliases, tuple) or not all(isinstance(value, str) and value.strip() for value in self.aliases):
            raise TypeError("aliases must be a tuple of non-blank strings.")
        if not isinstance(self.originating_clue_ids, tuple) or not all(isinstance(value, str) and value for value in self.originating_clue_ids):
            raise TypeError("originating_clue_ids must be a tuple of IDs.")
        if self.generation_source not in _GENERATION_SOURCES:
            raise ValueError("generation_source is invalid.")
        _score(self.initial_score, "initial_score")
        if any(type(getattr(self, name)) is not bool for name in ("direct_text_support", "visual_feature_support", "date_support")):
            raise TypeError("candidate support values must be booleans.")
        if not isinstance(self.uncertainty_notes, tuple) or not all(isinstance(value, str) for value in self.uncertainty_notes):
            raise TypeError("uncertainty_notes must be a tuple of strings.")
        if self.generation_source == "fallback_hypothesis" and self.initial_score > 0.25:
            raise ValueError("fallback_hypothesis candidates must have a low initial score.")
        if not self.direct_text_support and self.initial_score >= 0.78:
            raise ValueError("A candidate without direct text support cannot start high-confidence.")


@dataclass(frozen=True, slots=True)
class CandidateSearchPlan:
    base_user_query: str
    candidates: tuple[EntityCandidate, ...]
    queries: tuple[SearchQuery, ...]
    verification_requirements: tuple[str, ...]
    freshness: SearchFreshness | None
    requires_multiple_sources: bool

    def __post_init__(self) -> None:
        _nonblank(self.base_user_query, "base_user_query", 2_000)
        if not isinstance(self.candidates, tuple) or not all(isinstance(item, EntityCandidate) for item in self.candidates):
            raise TypeError("candidates must contain EntityCandidate values.")
        if not isinstance(self.queries, tuple) or not all(isinstance(item, SearchQuery) for item in self.queries):
            raise TypeError("queries must contain SearchQuery values.")
        if not isinstance(self.verification_requirements, tuple) or not all(isinstance(item, str) for item in self.verification_requirements):
            raise TypeError("verification_requirements must be strings.")
        if self.freshness is not None and not isinstance(self.freshness, SearchFreshness):
            raise TypeError("freshness must be SearchFreshness or None.")
        if type(self.requires_multiple_sources) is not bool:
            raise TypeError("requires_multiple_sources must be a boolean.")


@dataclass(frozen=True, slots=True)
class RankedEntityCandidate:
    candidate: EntityCandidate
    total_score: float
    direct_text_score: float
    model_number_score: float
    visual_feature_score: float
    date_score: float
    official_page_score: float
    independent_source_score: float
    contradiction_penalty: float
    supporting_source_count: int
    reverse_image_score: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.candidate, EntityCandidate):
            raise TypeError("candidate must be EntityCandidate.")
        for name in (
            "total_score", "direct_text_score", "model_number_score", "visual_feature_score",
            "date_score", "official_page_score", "independent_source_score", "contradiction_penalty",
            "reverse_image_score",
        ):
            _score(getattr(self, name), name)
        if type(self.supporting_source_count) is not int or self.supporting_source_count < 0:
            raise ValueError("supporting_source_count must be non-negative.")


@dataclass(frozen=True, slots=True)
class EntityResolutionResult:
    status: EntityResolutionStatus
    confirmed_candidate: EntityCandidate | None
    ranked_candidates: tuple[RankedEntityCandidate, ...]
    confidence: float
    score_margin: float
    supporting_passage_ids: tuple[str, ...]
    contradicting_passage_ids: tuple[str, ...]
    unresolved_reasons: tuple[str, ...]
    generated_at_utc: datetime
    # The resolver-owned provenance of the resolution.  It is intentionally
    # separate from answer grounding so adapters do not infer it from whether
    # a page bundle happened to be present.
    final_resolution_basis: str = "none"

    def __post_init__(self) -> None:
        if not isinstance(self.status, EntityResolutionStatus):
            raise TypeError("status must be EntityResolutionStatus.")
        if self.confirmed_candidate is not None and not isinstance(self.confirmed_candidate, EntityCandidate):
            raise TypeError("confirmed_candidate must be EntityCandidate or None.")
        if not isinstance(self.ranked_candidates, tuple) or not all(isinstance(item, RankedEntityCandidate) for item in self.ranked_candidates):
            raise TypeError("ranked_candidates must contain RankedEntityCandidate values.")
        _score(self.confidence, "confidence")
        _score(self.score_margin, "score_margin")
        for name in ("supporting_passage_ids", "contradicting_passage_ids", "unresolved_reasons"):
            value = getattr(self, name)
            if not isinstance(value, tuple) or not all(isinstance(item, str) and item for item in value):
                raise TypeError(f"{name} must be a tuple of non-blank strings.")
        if self.generated_at_utc.tzinfo is None or self.generated_at_utc.utcoffset() is None:
            raise ValueError("generated_at_utc must be timezone-aware.")
        if self.final_resolution_basis not in {
            "reverse_image_evidence", "brave_evidence", "page_evidence", "combined", "none",
        }:
            raise ValueError("final_resolution_basis is invalid.")
        if self.status is EntityResolutionStatus.CONFIRMED and self.confirmed_candidate is None:
            raise ValueError("A confirmed result needs a confirmed_candidate.")
        if self.status is not EntityResolutionStatus.CONFIRMED and self.confirmed_candidate is not None:
            raise ValueError("Only a confirmed result may expose confirmed_candidate.")


@dataclass(frozen=True, slots=True)
class VisualWebConsistencyAssessment:
    consistent: bool
    consistency_level: ConsistencyLevel
    matched_visual_facts: tuple[str, ...]
    conflicting_visual_facts: tuple[str, ...]
    unsupported_claims: tuple[str, ...]
    source_passage_mapping: tuple[tuple[str, str], ...]
    warnings: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.consistent) is not bool or not isinstance(self.consistency_level, ConsistencyLevel):
            raise TypeError("consistency values are invalid.")
        if self.consistency_level is ConsistencyLevel.CONFLICTING and self.consistent:
            raise ValueError("A conflicting assessment cannot be consistent.")
        for name in ("matched_visual_facts", "conflicting_visual_facts", "unsupported_claims", "warnings"):
            value = getattr(self, name)
            if not isinstance(value, tuple) or not all(isinstance(item, str) and item for item in value):
                raise TypeError(f"{name} must be a tuple of non-blank strings.")
        if not isinstance(self.source_passage_mapping, tuple) or not all(
            isinstance(item, tuple) and len(item) == 2 and all(isinstance(part, str) and part for part in item)
            for item in self.source_passage_mapping
        ):
            raise TypeError("source_passage_mapping must contain fact/passage pairs.")


@dataclass(frozen=True, slots=True)
class FinalImageResearchBundle:
    """Bounded facts only; never contains raw model JSON, query text, or image data."""

    visual_evidence_summary: str
    directly_visible_facts: tuple[str, ...]
    unresolved_visual_items: tuple[str, ...]
    resolution_status: EntityResolutionStatus
    confirmed_entity_name: str | None
    candidate_summaries: tuple[str, ...]
    consistency_level: ConsistencyLevel
    supporting_passages: tuple[EvidencePassage, ...]
    contradicting_passages: tuple[EvidencePassage, ...]
    limitations: tuple[str, ...]
    citation_sources: tuple[PageEvidenceSource, ...]
    # Evidence kinds remain request-local so final-answer grounding cannot turn
    # an observed object or UI feature into a claim that text was visible.
    # ``directly_visible_facts`` is retained for compatibility with existing
    # prompt consumers; new code should use the typed collections below.
    directly_visible_text_facts: tuple[str, ...] = ()
    directly_visible_object_facts: tuple[str, ...] = ()
    directly_visible_feature_facts: tuple[str, ...] = ()
    directly_visible_ui_facts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.visual_evidence_summary, str) or len(self.visual_evidence_summary) > 1_200:
            raise ValueError("visual_evidence_summary must be at most 1200 characters.")
        for name in (
            "directly_visible_facts", "unresolved_visual_items", "candidate_summaries", "limitations",
            "directly_visible_text_facts", "directly_visible_object_facts",
            "directly_visible_feature_facts", "directly_visible_ui_facts",
        ):
            value = getattr(self, name)
            if not isinstance(value, tuple) or not all(isinstance(item, str) and item for item in value):
                raise TypeError(f"{name} must be a tuple of non-blank strings.")
        if not isinstance(self.resolution_status, EntityResolutionStatus) or not isinstance(self.consistency_level, ConsistencyLevel):
            raise TypeError("resolution_status and consistency_level are invalid.")
        if self.confirmed_entity_name is not None:
            _nonblank(self.confirmed_entity_name, "confirmed_entity_name")
        for name in ("supporting_passages", "contradicting_passages"):
            value = getattr(self, name)
            if not isinstance(value, tuple) or not all(isinstance(item, EvidencePassage) for item in value):
                raise TypeError(f"{name} must contain EvidencePassage values.")
        if not isinstance(self.citation_sources, tuple) or not all(isinstance(item, PageEvidenceSource) for item in self.citation_sources):
            raise TypeError("citation_sources must contain PageEvidenceSource values.")
