"""Choose candidate-relevant pages before fetches consume bounded capacity."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .evidence_assessment import (
    MINIMUM_CANDIDATE_PAGE_RELEVANCE,
    PAGE_FETCH_RELEVANCE_THRESHOLD,
    CandidateEvidenceComparisonDiagnostics,
    CandidatePageRelevanceAssessment,
    OfficialSourceAssessment,
    OfficialSourceType,
    assess_candidate_page_relevance_with_diagnostics,
    assess_official_source,
    source_quality_rank,
)
from .models import SearchEvidenceBundle, SearchEvidenceItem, SourceType


# These are source classes, not entity-specific preferences.  They are kept at
# the page-admission boundary because a visually matching asset or image-board
# result is not useful primary evidence and frequently cannot be fetched as a
# readable page.  Product, game, person, and software names never appear here.
_LOW_UTILITY_IMAGE_HOSTS = frozenset({
    "freepik.com",
    "pinterest.com",
    "pin.it",
    "shutterstock.com",
    "gettyimages.com",
    "istockphoto.com",
    "unsplash.com",
    "pexels.com",
    "pixabay.com",
})
_KNOWN_UNFETCHABLE_HOSTS = frozenset({
    "freepik.com",
    "pinterest.com",
    "pin.it",
})


@dataclass(frozen=True, slots=True)
class _RankedSource:
    item: SearchEvidenceItem
    relevance_score: float
    quality_rank: int
    is_official: bool
    relevance: CandidatePageRelevanceAssessment | None
    comparison: CandidateEvidenceComparisonDiagnostics | None
    official_confidence: float
    official_reason_code: str
    fetchability_rank: int
    content_usefulness_rank: int


@dataclass(frozen=True, slots=True)
class CandidatePageInput:
    """Candidate identity data for page relevance, independent of ORM/LLM types."""

    canonical_name: str
    aliases: tuple[str, ...] = ()
    candidate_type: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.canonical_name, str):
            raise TypeError("canonical_name must be a string.")
        if not isinstance(self.aliases, tuple) or not all(
            isinstance(alias, str) for alias in self.aliases
        ):
            raise TypeError("aliases must be a tuple of strings.")
        if self.candidate_type is not None and (
            not isinstance(self.candidate_type, str) or not self.candidate_type
        ):
            raise TypeError("candidate_type must be a non-blank string or None.")


@dataclass(frozen=True, slots=True)
class CandidateInputDiagnostics:
    """Content-free mapping counts produced before relevance is evaluated."""

    candidate_input_type: str
    candidate_objects_received_count: int
    candidate_names_extracted_count: int
    candidate_aliases_extracted_count: int
    empty_candidate_name_count: int
    brand_token_count: int
    family_token_count: int
    model_token_count: int


class EvidenceTextMappingError(RuntimeError):
    """Raised when result objects reach relevance selection without text."""


@dataclass(frozen=True, slots=True)
class EvidenceTextDiagnostics:
    """Content-free accounting for the fixed result-text relevance inputs."""

    evidence_input_type: str
    evidence_objects_received_count: int
    nonempty_title_count: int
    nonempty_snippet_count: int
    nonempty_extra_snippet_count: int
    title_character_count_total: int
    snippet_character_count_total: int
    extra_snippet_character_count_total: int
    title_field_name_used: str
    snippet_field_name_used: str


@dataclass(frozen=True, slots=True)
class _RelevanceEvidenceText:
    """The exact typed text fields provided to the lexical assessor."""

    title: str
    snippets: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SourceSelectionDiagnostics:
    """Content-free counts for the candidate-to-page admission boundary."""

    snippet_evidence_count: int
    evidence_text: EvidenceTextDiagnostics
    comparison: CandidateEvidenceComparisonDiagnostics
    relevance_threshold: float
    relevance_score_bucket_counts: tuple[tuple[str, int], ...]
    exact_name_match_count: int
    alias_match_count: int
    brand_match_count: int
    family_match_count: int
    model_match_count: int
    title_match_count: int
    snippet_match_count: int
    work_title_phrase_match_count: int
    relevance_accepted_count: int
    relevance_rejected_count: int
    official_source_count: int
    page_fetch_candidate_count: int
    rejection_reason_counts: tuple[tuple[str, int], ...]
    selected_source_count: int
    official_source_selected_count: int
    official_domain_relationship_verified_count: int
    low_quality_source_rejected_count: int
    known_unfetchable_source_rejected_count: int
    replacement_candidate_pool_count: int


@dataclass(frozen=True, slots=True)
class SourceSelectionResult:
    items: tuple[SearchEvidenceItem, ...]
    fallback_items: tuple[SearchEvidenceItem, ...]
    diagnostics: SourceSelectionDiagnostics


class SourceSelector:
    def __init__(self, *, max_pages: int) -> None:
        if type(max_pages) is not int or max_pages <= 0:
            raise ValueError("max_pages must be positive.")
        self._max_pages = max_pages

    def select(
        self,
        bundle: SearchEvidenceBundle,
        *,
        candidate_names: tuple[str, ...] = (),
        candidate_inputs: tuple[CandidatePageInput, ...] = (),
    ) -> tuple[SearchEvidenceItem, ...]:
        """Select relevant sources, then compare their evidence quality.

        General search retains the established source order.  Prepared image
        research supplies candidates, which turns on the relevance boundary:
        pages with no sufficient candidate relationship are not fetched.
        """
        return self.select_with_diagnostics(
            bundle, candidate_names=candidate_names, candidate_inputs=candidate_inputs
        ).items

    def select_with_diagnostics(
        self,
        bundle: SearchEvidenceBundle,
        *,
        candidate_names: tuple[str, ...] = (),
        candidate_inputs: tuple[CandidatePageInput, ...] = (),
    ) -> SourceSelectionResult:
        """Select sources and expose only aggregate admission diagnostics."""
        evidence_text = inspect_evidence_text(bundle)
        _require_nonempty_evidence_text(evidence_text)
        candidates = _resolve_candidate_inputs(candidate_names, candidate_inputs)
        rejection_counts: Counter[str] = Counter()
        if not candidates:
            ranked_values: list[_RankedSource] = []
            for item in bundle.items:
                if _is_low_utility_image_source(item.source_domain):
                    rejection_counts["low_quality_source"] += 1
                    if _is_known_unfetchable_source(item.source_domain):
                        rejection_counts["known_unfetchable_source"] += 1
                    continue
                ranked_values.append(_rank_unscoped_source(item))
            ranked = tuple(ranked_values)
            assessed = ranked
        else:
            assessed_values: list[_RankedSource] = []
            ranked_values: list[_RankedSource] = []
            for item in bundle.items:
                assessment = _rank_candidate_source(item, candidates)
                assessed_values.append(assessment)
                if assessment.relevance_score < PAGE_FETCH_RELEVANCE_THRESHOLD:
                    rejection_counts["candidate_relevance_below_threshold"] += 1
                    continue
                if _is_low_utility_image_source(item.source_domain):
                    rejection_counts["low_quality_source"] += 1
                    if _is_known_unfetchable_source(item.source_domain):
                        rejection_counts["known_unfetchable_source"] += 1
                    continue
                ranked_values.append(assessment)
            assessed = tuple(assessed_values)
            ranked = tuple(ranked_values)
        ordered = tuple(sorted(
            ranked,
            key=lambda value: (
                value.fetchability_rank,
                value.quality_rank,
                -value.official_confidence,
                -value.relevance_score,
                value.content_usefulness_rank,
                value.item.originating_query_index,
                value.item.rank,
                value.item.citation_id,
            ),
        ))
        diverse = _select_diverse(ordered, maximum=len(ordered))
        selected = diverse[:self._max_pages]
        fallback = diverse[self._max_pages:]
        if fallback:
            rejection_counts["page_fetch_selection_limit"] += len(fallback)
        return SourceSelectionResult(
            tuple(value.item for value in selected),
            tuple(value.item for value in fallback),
            SourceSelectionDiagnostics(
                snippet_evidence_count=len(bundle.items),
                evidence_text=evidence_text,
                comparison=_aggregate_comparison_diagnostics(assessed),
                relevance_threshold=PAGE_FETCH_RELEVANCE_THRESHOLD,
                relevance_score_bucket_counts=_relevance_score_bucket_counts(assessed),
                exact_name_match_count=_signal_count(assessed, "exact_name_match"),
                alias_match_count=_signal_count(assessed, "alias_match"),
                brand_match_count=_signal_count(assessed, "brand_match"),
                family_match_count=_signal_count(assessed, "family_match"),
                model_match_count=_signal_count(assessed, "model_match"),
                title_match_count=_signal_count(assessed, "title_match"),
                snippet_match_count=_signal_count(assessed, "passage_match"),
                work_title_phrase_match_count=_signal_count(
                    assessed, "work_title_phrase_match"
                ),
                relevance_accepted_count=len(ranked),
                relevance_rejected_count=(
                    rejection_counts["candidate_relevance_below_threshold"]
                ),
                official_source_count=sum(item.is_official for item in ranked),
                page_fetch_candidate_count=len(selected),
                rejection_reason_counts=tuple(sorted(rejection_counts.items())),
                selected_source_count=len(selected),
                official_source_selected_count=sum(item.is_official for item in selected),
                official_domain_relationship_verified_count=sum(
                    item.official_reason_code.startswith("verified_")
                    for item in ranked
                ),
                low_quality_source_rejected_count=rejection_counts["low_quality_source"],
                known_unfetchable_source_rejected_count=rejection_counts[
                    "known_unfetchable_source"
                ],
                replacement_candidate_pool_count=len(fallback),
            ),
        )


def _rank_candidate_source(
    item: SearchEvidenceItem,
    candidate_inputs: tuple[CandidatePageInput, ...],
) -> _RankedSource:
    evidence_text = _relevance_evidence_text(item)
    candidates = tuple(
        (
            candidate,
            *assess_candidate_page_relevance_with_diagnostics(
                candidate.canonical_name,
                aliases=candidate.aliases,
                title=evidence_text.title,
                passages=evidence_text.snippets,
                candidate_type=candidate.candidate_type,
            ),
        )
        for candidate in candidate_inputs
    )
    comparison = _sum_candidate_evidence_comparisons(
        tuple(value[2] for value in candidates)
    )
    candidate, relevance, _ = max(
        candidates,
        key=lambda value: (
            value[1].relevance_score,
            value[1].title_match,
            value[0].canonical_name.casefold(),
        ),
    )
    official = assess_official_source(
        candidate_name=candidate.canonical_name,
        title=item.title,
        source_domain=item.source_domain,
        url=item.url,
        declared_source_type=item.source_type,
        relevance=relevance,
        candidate_type=candidate.candidate_type,
    )
    return _RankedSource(
        item,
        relevance.relevance_score,
        source_quality_rank(
            declared_source_type=item.source_type,
            official=official,
        ),
        official.is_official,
        relevance,
        comparison,
        official.confidence,
        official.reason_code,
        _fetchability_rank(item.source_domain),
        _content_usefulness_rank(item),
    )


def _rank_unscoped_source(item: SearchEvidenceItem) -> _RankedSource:
    """Retain the legacy no-candidate route while applying source utility."""
    is_official = item.source_type is SourceType.OFFICIAL
    official = OfficialSourceAssessment(
        is_official=is_official,
        official_entity_name=None,
        official_source_type=OfficialSourceType.OTHER,
        confidence=0.98 if is_official else 0.0,
        reason_code="declared_first_party_source" if is_official else "not_candidate_scoped",
    )
    return _RankedSource(
        item=item,
        relevance_score=1.0,
        quality_rank=source_quality_rank(
            declared_source_type=item.source_type,
            official=official,
        ),
        is_official=is_official,
        relevance=None,
        comparison=None,
        official_confidence=official.confidence,
        official_reason_code=official.reason_code,
        fetchability_rank=_fetchability_rank(item.source_domain),
        content_usefulness_rank=_content_usefulness_rank(item),
    )


def inspect_evidence_text(bundle: SearchEvidenceBundle) -> EvidenceTextDiagnostics:
    """Inspect only the typed title and merged snippet fields used for ranking.

    ``extra_snippets`` is a Brave wire-format field.  The parser merges it into
    ``SearchResultItem.snippet`` before the normalizer and bundle builder run,
    so no separate extra-snippet field exists in the formal evidence model.
    """
    if not isinstance(bundle, SearchEvidenceBundle):
        raise TypeError("bundle must be SearchEvidenceBundle.")
    items = bundle.items
    if not all(isinstance(item, SearchEvidenceItem) for item in items):
        raise TypeError("bundle items must be SearchEvidenceItem values.")
    titles = tuple(item.title for item in items)
    snippets = tuple(item.snippet for item in items)
    return EvidenceTextDiagnostics(
        evidence_input_type="SearchEvidenceItem",
        evidence_objects_received_count=len(items),
        nonempty_title_count=sum(bool(title.strip()) for title in titles),
        nonempty_snippet_count=sum(bool(snippet.strip()) for snippet in snippets),
        # The formal model intentionally keeps Brave extra snippets merged into
        # `snippet`, so this is a truthful zero rather than a missing lookup.
        nonempty_extra_snippet_count=0,
        title_character_count_total=sum(len(title) for title in titles),
        snippet_character_count_total=sum(len(snippet) for snippet in snippets),
        extra_snippet_character_count_total=0,
        title_field_name_used="SearchEvidenceItem.title",
        snippet_field_name_used="SearchEvidenceItem.snippet",
    )


def _require_nonempty_evidence_text(diagnostics: EvidenceTextDiagnostics) -> None:
    if (
        diagnostics.evidence_objects_received_count > 0
        and diagnostics.nonempty_title_count == 0
        and diagnostics.nonempty_snippet_count == 0
    ):
        raise EvidenceTextMappingError("Search evidence text mapping is empty.")


def _relevance_evidence_text(item: SearchEvidenceItem) -> _RelevanceEvidenceText:
    """Use the explicit final-evidence fields; never infer alternate names."""
    if not isinstance(item, SearchEvidenceItem):
        raise TypeError("item must be SearchEvidenceItem.")
    return _RelevanceEvidenceText(
        title=item.title,
        snippets=(item.snippet,) if item.snippet else (),
    )


def _select_diverse(
    ordered: tuple[_RankedSource, ...],
    *,
    maximum: int,
) -> tuple[_RankedSource, ...]:
    selected: list[_RankedSource] = []
    seen_urls: set[str] = set()
    seen_domains: set[str] = set()
    for ranked in ordered:
        item = ranked.item
        if item.url in seen_urls or item.source_domain in seen_domains:
            continue
        selected.append(ranked)
        seen_urls.add(item.url)
        seen_domains.add(item.source_domain)
        if len(selected) >= maximum:
            return tuple(selected)
    for ranked in ordered:
        item = ranked.item
        if item.url in seen_urls:
            continue
        selected.append(ranked)
        seen_urls.add(item.url)
        if len(selected) >= maximum:
            break
    return tuple(selected)


def _matches_host(domain: str, host: str) -> bool:
    normalized = domain.casefold().rstrip(".")
    return normalized == host or normalized.endswith(f".{host}")


def is_low_utility_image_source(domain: str) -> bool:
    """Whether a domain is an image-asset/pinboard source, not primary evidence."""
    return any(_matches_host(domain, host) for host in _LOW_UTILITY_IMAGE_HOSTS)


# Keep the former private spelling for callers within older tests/modules while
# exposing the source-class rule to snippet-only evidence assessment.
_is_low_utility_image_source = is_low_utility_image_source


def _is_known_unfetchable_source(domain: str) -> bool:
    return any(_matches_host(domain, host) for host in _KNOWN_UNFETCHABLE_HOSTS)


def _fetchability_rank(domain: str) -> int:
    # Sources rejected above do not reach this rank; the value remains here so
    # future conservative source classifications can be ordered without
    # changing candidate relevance or URL-safety policy.
    return 1 if _is_known_unfetchable_source(domain) else 0


def _content_usefulness_rank(item: SearchEvidenceItem) -> int:
    """Prefer a result with a bounded explanatory snippet over a title only."""
    return 0 if item.snippet.strip() else 1


def _validate_candidate_names(candidate_names: tuple[str, ...]) -> None:
    if not isinstance(candidate_names, tuple) or not all(
        isinstance(name, str) and name.strip() for name in candidate_names
    ):
        raise TypeError("candidate_names must be a tuple of non-blank strings.")


def _resolve_candidate_inputs(
    candidate_names: tuple[str, ...],
    candidate_inputs: tuple[CandidatePageInput, ...],
) -> tuple[CandidatePageInput, ...]:
    if candidate_inputs:
        if candidate_names:
            raise ValueError("Use candidate_inputs or candidate_names, not both.")
        if not isinstance(candidate_inputs, tuple) or not all(
            isinstance(candidate, CandidatePageInput) for candidate in candidate_inputs
        ):
            raise TypeError("candidate_inputs must contain CandidatePageInput values.")
        return candidate_inputs
    _validate_candidate_names(candidate_names)
    return tuple(CandidatePageInput(name) for name in candidate_names)


def _signal_count(
    ranked: tuple[_RankedSource, ...], signal_name: str
) -> int:
    return sum(
        bool(getattr(item.relevance, signal_name))
        for item in ranked
        if item.relevance is not None
    )


def _aggregate_comparison_diagnostics(
    ranked: tuple[_RankedSource, ...],
) -> CandidateEvidenceComparisonDiagnostics:
    comparisons = tuple(
        item.comparison for item in ranked if item.comparison is not None
    )
    return _sum_candidate_evidence_comparisons(comparisons)


def _sum_candidate_evidence_comparisons(
    comparisons: tuple[CandidateEvidenceComparisonDiagnostics, ...],
) -> CandidateEvidenceComparisonDiagnostics:
    return CandidateEvidenceComparisonDiagnostics(
        candidate_evidence_pair_count=sum(
            item.candidate_evidence_pair_count for item in comparisons
        ),
        normalized_candidate_name_nonempty_count=sum(
            item.normalized_candidate_name_nonempty_count for item in comparisons
        ),
        normalized_evidence_title_nonempty_count=sum(
            item.normalized_evidence_title_nonempty_count for item in comparisons
        ),
        normalized_evidence_snippet_nonempty_count=sum(
            item.normalized_evidence_snippet_nonempty_count for item in comparisons
        ),
        normalized_title_nonempty_count=sum(
            item.normalized_title_nonempty_count for item in comparisons
        ),
        normalized_snippet_nonempty_count=sum(
            item.normalized_snippet_nonempty_count for item in comparisons
        ),
        compact_evidence_nonempty_count=sum(
            item.compact_evidence_nonempty_count for item in comparisons
        ),
        compact_candidate_name_nonempty_count=sum(
            item.compact_candidate_name_nonempty_count for item in comparisons
        ),
        title_used_for_comparison_count=sum(
            item.title_used_for_comparison_count for item in comparisons
        ),
        snippet_used_for_comparison_count=sum(
            item.snippet_used_for_comparison_count for item in comparisons
        ),
        compact_text_used_for_comparison_count=sum(
            item.compact_text_used_for_comparison_count for item in comparisons
        ),
        model_identity_group_count=sum(
            item.model_identity_group_count for item in comparisons
        ),
        model_identity_token_count=sum(
            item.model_identity_token_count for item in comparisons
        ),
        invalid_model_identity_group_count=sum(
            item.invalid_model_identity_group_count for item in comparisons
        ),
        oversized_model_identity_group_count=sum(
            item.oversized_model_identity_group_count for item in comparisons
        ),
        compact_model_identity_nonempty_count=sum(
            item.compact_model_identity_nonempty_count for item in comparisons
        ),
        model_identity_full_match_count=sum(
            item.model_identity_full_match_count for item in comparisons
        ),
        model_identity_partial_match_count=sum(
            item.model_identity_partial_match_count for item in comparisons
        ),
        candidate_token_comparison_count=sum(
            item.candidate_token_comparison_count for item in comparisons
        ),
        brand_token_comparison_count=sum(
            item.brand_token_comparison_count for item in comparisons
        ),
        family_token_comparison_count=sum(
            item.family_token_comparison_count for item in comparisons
        ),
        model_token_group_evaluated_count=sum(
            item.model_token_group_evaluated_count for item in comparisons
        ),
        model_token_group_matched_count=sum(
            item.model_token_group_matched_count for item in comparisons
        ),
        compact_model_comparison_count=sum(
            item.compact_model_comparison_count for item in comparisons
        ),
        compact_model_match_count=sum(
            item.compact_model_match_count for item in comparisons
        ),
        work_title_phrase_match_count=sum(
            item.work_title_phrase_match_count for item in comparisons
        ),
    )


def _relevance_score_bucket_counts(
    ranked: tuple[_RankedSource, ...],
) -> tuple[tuple[str, int], ...]:
    """Return content-free buckets across all assessed candidate pages."""
    counts: Counter[str] = Counter(_score_bucket(item.relevance_score) for item in ranked)
    return tuple(sorted(counts.items()))


def _score_bucket(score: float) -> str:
    if score == 0:
        return "0.00"
    if score < PAGE_FETCH_RELEVANCE_THRESHOLD:
        return "0.01-0.49"
    if score < MINIMUM_CANDIDATE_PAGE_RELEVANCE:
        return "0.50-0.59"
    if score < 0.80:
        return "0.60-0.79"
    return "0.80-1.00"
