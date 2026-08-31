"""Conservative authorization for strong negative image-research conclusions."""

from __future__ import annotations

from dataclasses import dataclass

from .entity_models import FinalImageResearchBundle
from .evidence_assessment import (
    MINIMUM_CANDIDATE_PAGE_RELEVANCE,
    assess_candidate_page_relevance,
    assess_official_source,
)
from .page_models import QualityLevel


_STRONG_NEGATIVE_MARKERS = (
    "不存在", "假產品", "假新聞", "虛構", "並未發布", "沒有這個角色",
    "沒有這個版本", "fake", "fabricated", "nonexistent", "does not exist",
    "not released",
)
_EXPLICIT_DENIAL_MARKERS = (
    "不存在", "並未發布", "not released", "does not exist", "not an official product",
    "cannot exist", "impossible", "不可能成立",
)
_FABRICATION_MARKERS = (
    "假產品", "假新聞", "虛構", "fabricated", "fake", "hoax",
)


@dataclass(frozen=True, slots=True)
class NegativeClaimAssessment:
    permits_strong_negative: bool
    reason_codes: tuple[str, ...]
    supporting_source_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if type(self.permits_strong_negative) is not bool:
            raise TypeError("permits_strong_negative must be a bool.")
        if not isinstance(self.reason_codes, tuple) or not all(
            isinstance(value, str) and value for value in self.reason_codes
        ):
            raise TypeError("reason_codes must be non-blank strings.")
        if not isinstance(self.supporting_source_ids, tuple) or not all(
            type(value) is int and value > 0 for value in self.supporting_source_ids
        ):
            raise TypeError("supporting_source_ids must be positive integers.")


class NegativeClaimPolicy:
    """Permit a strong negative only from explicit, candidate-relevant evidence."""

    def assess(self, bundle: FinalImageResearchBundle) -> NegativeClaimAssessment:
        candidate = bundle.confirmed_entity_name or (
            bundle.candidate_summaries[0] if bundle.candidate_summaries else ""
        )
        if not candidate:
            return NegativeClaimAssessment(False, ("no_resolved_candidate",), ())
        source_by_id = {
            source.citation_source_id: source for source in bundle.citation_sources
        }
        official_denials: set[int] = set()
        independent_fabrication_domains: set[str] = set()
        independent_fabrication_sources: set[int] = set()
        for passage in (*bundle.supporting_passages, *bundle.contradicting_passages):
            source = source_by_id.get(passage.citation_source_id)
            if source is None:
                continue
            relevance = assess_candidate_page_relevance(
                candidate,
                title=source.title,
                headings=passage.heading_path,
                passages=(passage.text,),
            )
            if relevance.relevance_score < MINIMUM_CANDIDATE_PAGE_RELEVANCE:
                continue
            official = assess_official_source(
                candidate_name=candidate,
                title=source.title,
                source_domain=source.source_domain,
                url=source.final_url,
                declared_source_type=source.source_type,
                relevance=relevance,
            )
            text = passage.text.casefold()
            if official.is_official and _contains_any(text, _EXPLICIT_DENIAL_MARKERS):
                official_denials.add(source.citation_source_id)
            if (
                source.quality_level in {QualityLevel.MEDIUM, QualityLevel.HIGH}
                and source.source_type.casefold() not in {"community", "commercial", "unknown"}
                and _contains_any(text, _FABRICATION_MARKERS)
            ):
                independent_fabrication_domains.add(source.source_domain.casefold())
                independent_fabrication_sources.add(source.citation_source_id)
        if official_denials:
            return NegativeClaimAssessment(
                True, ("official_explicit_denial",), tuple(sorted(official_denials))
            )
        if len(independent_fabrication_domains) >= 2:
            return NegativeClaimAssessment(
                True, ("multiple_independent_high_quality_fabrication_sources",),
                tuple(sorted(independent_fabrication_sources)),
            )
        if bundle.consistency_level.value == "conflicting" and bundle.contradicting_passages:
            return NegativeClaimAssessment(
                True, ("typed_visual_official_evidence_conflict",),
                tuple(sorted({
                    passage.citation_source_id
                    for passage in bundle.contradicting_passages
                })),
            )
        # Missing model knowledge, sparse results, render labels, and old
        # answers are never promoted into this policy.
        return NegativeClaimAssessment(False, ("no_reliable_negative_evidence",), ())


def contains_strong_negative_claim(text: str) -> bool:
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    return _contains_any(text.casefold(), _STRONG_NEGATIVE_MARKERS)


def _contains_any(text: str, markers: tuple[str, ...]) -> bool:
    return any(marker in text for marker in markers)
