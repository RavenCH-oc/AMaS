"""Deterministic candidate scoring over direct visual, snippet, and page evidence."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone

from services.config_loader import EntityResolutionSettings

from .evidence_assessment import (
    MINIMUM_CANDIDATE_PAGE_RELEVANCE,
    assess_candidate_page_relevance,
    assess_official_source,
)
from .entity_models import (
    EntityCandidate, EntityResolutionResult, EntityResolutionStatus, RankedEntityCandidate,
)
from .models import NormalizedSearchEvidence
from .page_models import PageEvidenceBundle
from .reverse_image_evidence import (
    ReverseImageCandidateEvidence,
    ReverseImageEvidenceBundle,
)
from .source_selector import is_low_utility_image_source
from .visual_evidence_models import VisualEvidenceReport


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _SnippetConsensus:
    """Request-local, content-free facts for a no-page resolution decision."""

    independent_high_relevance_snippet_count: int
    snippet_source_domain_count: int
    has_conflict: bool


class EntityResolver:
    """Score direct visual facts against candidate-relevant external evidence.

    A missing model fact or an unrelated page is absence, never negative
    evidence.  This resolver deliberately does not infer that an entity is
    fake or nonexistent; that claim needs explicit, independently supported
    negative evidence which this bounded model does not manufacture.
    """

    def __init__(self, settings: EntityResolutionSettings) -> None:
        self._settings = settings

    def resolve(
        self, *, report: VisualEvidenceReport, candidates: tuple[EntityCandidate, ...],
        normalized_evidence: NormalizedSearchEvidence | None, page_bundle: PageEvidenceBundle | None,
        recent_entity: bool = False, request_id: str | None = None,
        verified_candidate_evidence_pair_count: int | None = None,
        reverse_image_evidence: ReverseImageEvidenceBundle | None = None,
    ) -> EntityResolutionResult:
        if (
            verified_candidate_evidence_pair_count is not None
            and (
                type(verified_candidate_evidence_pair_count) is not int
                or verified_candidate_evidence_pair_count < 0
            )
        ):
            raise ValueError(
                "verified_candidate_evidence_pair_count must be non-negative or None."
            )
        if reverse_image_evidence is not None and not isinstance(
            reverse_image_evidence, ReverseImageEvidenceBundle
        ):
            raise TypeError("reverse_image_evidence must be ReverseImageEvidenceBundle or None.")
        ranked = tuple(sorted(
            (
                self._score(
                    candidate,
                    report,
                    normalized_evidence,
                    page_bundle,
                    (
                        reverse_image_evidence.evidence_for(candidate)
                        if reverse_image_evidence is not None
                        else None
                    ),
                )
                for candidate in candidates
            ),
            key=lambda item: (-item.total_score, item.candidate.canonical_name.casefold()),
        ))
        top = ranked[0] if ranked else None
        second = ranked[1] if len(ranked) > 1 else None
        margin = max(0.0, (top.total_score if top else 0.0) - (second.total_score if second else 0.0))
        supporting = self._supporting_passages(top, page_bundle) if top else ()
        conflicting = self._conflicting_passages(top, report, page_bundle) if top else ()
        has_page = bool(supporting)
        snippet_consensus = (
            _snippet_consensus(top.candidate, normalized_evidence)
            if top is not None else _SnippetConsensus(0, 0, False)
        )
        top_reverse_evidence = (
            reverse_image_evidence.evidence_for(top.candidate)
            if top is not None and reverse_image_evidence is not None
            else None
        )
        reverse_evidence_supports_top = bool(
            top_reverse_evidence is not None
            and top_reverse_evidence.supports_probable_resolution
        )
        brave_supported_candidate_ids = _brave_supported_candidate_ids(
            candidates, normalized_evidence, page_bundle
        )
        reverse_brave_conflict = (
            reverse_evidence_supports_top
            and bool(brave_supported_candidate_ids)
            and top is not None
            and top.candidate.candidate_id not in brave_supported_candidate_ids
        )
        if top is None:
            status = EntityResolutionStatus.INSUFFICIENT
            confirmed = None
            reasons = ("no_candidate_reached_minimum_score",)
        elif reverse_brave_conflict:
            # Google visual matching is not a citation, but it must not be
            # erased merely because candidate-relevant Brave evidence points
            # at a different entity.
            status = EntityResolutionStatus.AMBIGUOUS
            confirmed = None
            reasons = ("reverse_image_and_brave_evidence_conflict",)
        elif reverse_evidence_supports_top:
            # A full image match corroborated by a matching title/high-score
            # entity, or two agreeing matching-page domains, is bounded to
            # probable. Reverse-image evidence alone never confirms.
            status = EntityResolutionStatus.PROBABLE
            confirmed = None
            reasons = ("reverse_image_evidence_supports_candidate",)
        elif verified_candidate_evidence_pair_count == 0:
            # Raw provider snippets are not candidate evidence. The prepared
            # source-selection stage already evaluated their relationship to
            # this request's candidates; without an accepted pair, neither a
            # snippet consensus nor page evidence can be probable.
            status = EntityResolutionStatus.INSUFFICIENT
            confirmed = None
            reasons = ("no_verified_candidate_evidence",)
        elif top.contradiction_penalty > 0:
            status = EntityResolutionStatus.REJECTED
            confirmed = None
            reasons = ("direct_visual_and_external_evidence_conflict",)
        elif not has_page:
            # Page evidence remains mandatory for `confirmed` when configured,
            # but a pair of independent, candidate-matching snippets is enough
            # to give a bounded `probable` identification.  No snippets, one
            # snippet, or conflicting snippets must stay explicitly uncertain.
            if snippet_consensus.has_conflict:
                status = EntityResolutionStatus.AMBIGUOUS
                confirmed = None
                reasons = ("snippet_evidence_conflicts",)
            elif snippet_consensus.independent_high_relevance_snippet_count >= 2:
                status = EntityResolutionStatus.PROBABLE
                confirmed = None
                reasons = ("independent_high_relevance_snippet_consensus",)
            elif snippet_consensus.independent_high_relevance_snippet_count == 1:
                status = EntityResolutionStatus.AMBIGUOUS
                confirmed = None
                reasons = ("single_high_relevance_snippet",)
            else:
                status = EntityResolutionStatus.INSUFFICIENT
                confirmed = None
                reasons = ("no_independent_high_relevance_snippet_evidence",)
        elif top.total_score < self._settings.minimum_candidate_score:
            status = EntityResolutionStatus.INSUFFICIENT
            confirmed = None
            reasons = ("no_candidate_reached_minimum_score",)
        elif margin < self._settings.minimum_score_margin and second is not None:
            status = EntityResolutionStatus.AMBIGUOUS
            confirmed = None
            reasons = ("candidate_score_margin_is_too_small",)
        else:
            recent_source_ok = (top.official_page_score > 0 or top.independent_source_score >= 0.10)
            can_confirm = (
                top.total_score >= self._settings.minimum_confirmed_score
                and margin >= self._settings.minimum_score_margin
                and (not self._settings.require_page_evidence_for_confirmation or has_page)
                and (not recent_entity or not self._settings.require_multiple_sources_for_recent_entities or recent_source_ok)
            )
            if can_confirm:
                status = EntityResolutionStatus.CONFIRMED
                confirmed = top.candidate
                reasons = ()
            else:
                status = EntityResolutionStatus.PROBABLE
                confirmed = None
                reasons = ("page_evidence_or_confirmation_threshold_is_incomplete",)
        brave_evidence_used = has_page or (
            snippet_consensus.independent_high_relevance_snippet_count > 0
        )
        final_basis = (
            "combined"
            if reverse_evidence_supports_top and brave_evidence_used
            else "reverse_image_evidence"
            if reverse_evidence_supports_top
            else "brave_evidence"
            if brave_evidence_used
            else "none"
        )
        result = EntityResolutionResult(
            status=status, confirmed_candidate=confirmed, ranked_candidates=ranked,
            confidence=(top.total_score if top else 0.0), score_margin=margin,
            supporting_passage_ids=supporting, contradicting_passage_ids=conflicting,
            unresolved_reasons=reasons, generated_at_utc=datetime.now(timezone.utc),
            final_resolution_basis=final_basis,
        )
        logger.info(
            "Image entity resolution request_id=%s canonical_candidate_count=%d "
            "alias_group_count=%d independent_high_relevance_snippet_count=%d "
            "snippet_source_domain_count=%d snippet_resolution_status=%s "
            "verified_candidate_evidence_pair_count=%s "
            "reverse_evidence_candidate_count=%d "
            "reverse_full_match_supported_candidate_count=%d "
            "reverse_matching_domain_consensus_count=%d "
            "reverse_evidence_used_by_resolver=%s final_resolution_basis=%s.",
            request_id or "unknown",
            len(candidates),
            sum(bool(candidate.aliases) for candidate in candidates),
            snippet_consensus.independent_high_relevance_snippet_count,
            snippet_consensus.snippet_source_domain_count,
            result.status.value if not has_page else "not_applicable",
            (
                verified_candidate_evidence_pair_count
                if verified_candidate_evidence_pair_count is not None
                else "unknown"
            ),
            (
                len(reverse_image_evidence.candidates)
                if reverse_image_evidence is not None
                else 0
            ),
            (
                reverse_image_evidence.full_match_supported_candidate_count
                if reverse_image_evidence is not None
                else 0
            ),
            (
                reverse_image_evidence.matching_domain_consensus_count
                if reverse_image_evidence is not None
                else 0
            ),
            reverse_evidence_supports_top,
            final_basis,
        )
        return result

    def _score(self, candidate: EntityCandidate, report: VisualEvidenceReport,
               normalized: NormalizedSearchEvidence | None,
               page_bundle: PageEvidenceBundle | None,
               reverse_evidence: ReverseImageCandidateEvidence | None,
               ) -> RankedEntityCandidate:
        name = candidate.canonical_name.casefold()
        visible = " ".join(item.normalized_text for item in report.visible_text_items if item.directly_visible).casefold()
        direct = 0.35 if candidate.direct_text_support and name in visible else 0.0
        model = 0.20 if any(value.casefold() in name for value in report.visible_model_candidates) else 0.0
        features = 0.05 if candidate.visual_feature_support else 0.0
        dates = 0.05 if candidate.date_support else 0.0
        relevant_records = _relevant_page_records(candidate, page_bundle)
        official = 0.25 if any(
            assess_official_source(
                candidate_name=candidate.canonical_name,
                title=source.title,
                source_domain=source.source_domain,
                url=source.final_url,
                declared_source_type=source.source_type,
                relevance=relevance,
            ).is_official
            for _, source, relevance in relevant_records
        ) else 0.0
        domains = set()
        if normalized is not None:
            domains = {
                item.source_domain.casefold()
                for item in normalized.items
                if assess_candidate_page_relevance(
                    candidate.canonical_name,
                    aliases=candidate.aliases,
                    title=item.title,
                    passages=(item.snippet,),
                ).relevance_score >= MINIMUM_CANDIDATE_PAGE_RELEVANCE
            }
        independent = 0.10 if len(domains) >= 2 else 0.0
        # This request-local evidence model has no verified "official denial"
        # signal.  Do not turn missing model knowledge, a render disclaimer, or
        # a name mismatch into a false negative conclusion.
        contradiction = 0.0
        reverse_score = (
            0.40
            if reverse_evidence is not None
            and reverse_evidence.supports_probable_resolution
            else 0.0
        )
        total = max(0.0, min(
            1.0,
            direct + model + features + dates + official + independent
            + reverse_score - contradiction,
        ))
        return RankedEntityCandidate(
            candidate,
            total,
            direct,
            model,
            features,
            dates,
            official,
            independent,
            contradiction,
            len(domains),
            reverse_score,
        )

    @staticmethod
    def _supporting_passages(top: RankedEntityCandidate | None, bundle: PageEvidenceBundle | None) -> tuple[str, ...]:
        if top is None or bundle is None:
            return ()
        return tuple(
            passage.passage_id
            for passage, _, _ in _relevant_page_records(top.candidate, bundle)
        )

    @staticmethod
    def _conflicting_passages(top: RankedEntityCandidate | None, report: VisualEvidenceReport, bundle: PageEvidenceBundle | None) -> tuple[str, ...]:
        del top, report, bundle
        # This model carries no validated representation of official denials or
        # irreconcilable visual conflicts, so it must not manufacture one.
        return ()


def _snippet_consensus(
    candidate: EntityCandidate,
    normalized: NormalizedSearchEvidence | None,
) -> _SnippetConsensus:
    """Count independent, exact/alias-matching snippets without trusting them as pages."""
    if normalized is None:
        return _SnippetConsensus(0, 0, False)
    domains: set[str] = set()
    has_conflict = False
    for item in normalized.items:
        if is_low_utility_image_source(item.source_domain):
            continue
        relevance = assess_candidate_page_relevance(
            candidate.canonical_name,
            aliases=candidate.aliases,
            title=item.title,
            passages=(item.snippet,),
        )
        direct_name_match = relevance.exact_name_match or relevance.alias_match
        if (
            relevance.relevance_score < MINIMUM_CANDIDATE_PAGE_RELEVANCE
            or not direct_name_match
        ):
            continue
        domains.add(item.source_domain.casefold())
        if _snippet_explicitly_conflicts(item.title, item.snippet):
            has_conflict = True
    return _SnippetConsensus(len(domains), len(domains), has_conflict)


def _snippet_explicitly_conflicts(title: str, snippet: str) -> bool:
    """Recognize explicit negation only to lower certainty, never to reject an entity."""
    text = f"{title} {snippet}".casefold()
    # Use escapes for the non-ASCII terms so this source remains portable
    # across Windows console encodings as well as UTF-8 Linux deployments.
    markers = (
        "not an official", "not official", "not released", "does not exist",
        "nonexistent", "fabricated", "fake",
        "\u4e0d\u662f", "\u4e0d\u5b58\u5728", "\u672a\u767c\u5e03",
        "\u672a\u767c\u4f48", "\u5047\u6d88\u606f", "\u5047\u7522\u54c1",
    )
    return any(marker in text for marker in markers)
    return any(marker in text for marker in (
        "not an official", "not official", "not released", "does not exist",
        "nonexistent", "fabricated", "fake", "不是", "不存在", "未發布",
        "未發佈", "假消息", "假產品",
    ))


def _brave_supported_candidate_ids(
    candidates: tuple[EntityCandidate, ...],
    normalized: NormalizedSearchEvidence | None,
    page_bundle: PageEvidenceBundle | None,
) -> frozenset[str]:
    """Return only candidate-relevant Brave evidence; raw results do not count."""
    supported: set[str] = set()
    for candidate in candidates:
        if _relevant_page_records(candidate, page_bundle):
            supported.add(candidate.candidate_id)
            continue
        if _snippet_consensus(candidate, normalized).independent_high_relevance_snippet_count:
            supported.add(candidate.candidate_id)
    return frozenset(supported)


def _relevant_page_records(
    candidate: EntityCandidate,
    bundle: PageEvidenceBundle | None,
) -> tuple[tuple[object, object, object], ...]:
    if bundle is None:
        return ()
    source_by_id = {
        source.citation_source_id: source for source in bundle.sources
    }
    records: list[tuple[object, object, object]] = []
    for passage in bundle.passages:
        source = source_by_id.get(passage.citation_source_id)
        if source is None:
            continue
        relevance = assess_candidate_page_relevance(
            candidate.canonical_name,
            aliases=candidate.aliases,
            title=source.title,
            headings=passage.heading_path,
            passages=(passage.text,),
        )
        if relevance.relevance_score >= MINIMUM_CANDIDATE_PAGE_RELEVANCE:
            records.append((passage, source, relevance))
    return tuple(records)
