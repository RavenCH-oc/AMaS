"""Build page-level evidence from a selected, current SearchEvidenceBundle."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

from services.config_loader import PageFetchSettings
from services.observability.health_registry import HealthRegistry

from .models import SearchEvidenceBundle, SearchPlan
from .page_content_quality_evaluator import PageContentQualityEvaluator
from .page_models import (
    EvidencePassage,
    ExtractedDocument,
    FetchedPage,
    InjectionAssessment,
    PageEvidenceBundle,
    PageEvidenceLevel,
    PageEvidenceSource,
    PageFetchStatus,
    PageQualityAssessment,
    QualityLevel,
)
from .passage_relevance_ranker import PassageRelevanceRanker
from .passage_segmenter import PassageSegmenter
from .safe_page_fetcher import SafePageFetcher
from .source_selector import (
    CandidateInputDiagnostics,
    CandidatePageInput,
    EvidenceTextMappingError,
    SourceSelector,
    inspect_evidence_text,
)
from .web_content_injection_scanner import WebContentInjectionScanner
from .html_content_extractor import HtmlContentExtractor


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PageResearchResult:
    selected_result_ids: tuple[str, ...]
    fetched_pages: tuple[FetchedPage, ...]
    extracted_documents: tuple[ExtractedDocument, ...]
    quality_assessments: tuple[PageQualityAssessment, ...]
    injection_assessments: tuple[InjectionAssessment, ...]
    passages: tuple[EvidencePassage, ...]
    bundle: PageEvidenceBundle | None
    failed_page_count: int
    fetch_success_count: int
    fetch_failed_count: int
    replacement_source_count: int
    replacement_candidate_pool_count: int
    replacement_attempt_count: int
    snippet_only_fallback_used: bool
    relevance_accepted_count: int


class PageResearchExecutionError(RuntimeError):
    """Failure in a named, content-free page-research stage.

    The original exception remains the cause.  ``stage`` is deliberately a
    fixed implementation label rather than a value derived from page content.
    """

    def __init__(self, stage: str) -> None:
        super().__init__("Prepared image page research failed.")
        self.stage = stage


@dataclass(slots=True)
class _PageResearchStage:
    value: str = "image_page_selection"


class PageResearchService:
    """The only path from current Brave snippets to page fetching.

    It receives a program-built evidence bundle, not a URL.  This preserves the
    no-arbitrary-URL boundary and keeps all content in request RAM.
    """

    def __init__(
        self, settings: PageFetchSettings, fetcher: SafePageFetcher,
        *, health_registry: HealthRegistry | None = None,
    ) -> None:
        if not settings.enabled:
            raise ValueError("Page research must remain disabled when page fetching is disabled.")
        self._settings = settings
        self._fetcher = fetcher
        self._selector = SourceSelector(max_pages=settings.max_pages_per_request)
        self._extractor = HtmlContentExtractor(
            max_characters=settings.max_extracted_characters_per_page
        )
        self._quality = PageContentQualityEvaluator()
        self._scanner = WebContentInjectionScanner()
        self._segmenter = PassageSegmenter(
            min_characters=settings.min_passage_characters,
            max_characters=settings.max_passage_characters,
            max_passages_per_page=settings.max_passages_per_page,
        )
        self._ranker = PassageRelevanceRanker()
        self._health_registry = health_registry

    async def research(
        self, bundle: SearchEvidenceBundle, plan: SearchPlan, *, user_query: str,
        request_id: str | None = None, candidate_names: tuple[str, ...] = (),
        candidate_inputs: tuple[CandidatePageInput, ...] = (),
        candidate_input_diagnostics: CandidateInputDiagnostics | None = None,
    ) -> PageResearchResult:
        stage = _PageResearchStage()
        try:
            return await self._research(
                bundle, plan, user_query=user_query, request_id=request_id,
                candidate_names=candidate_names,
                candidate_inputs=candidate_inputs,
                candidate_input_diagnostics=candidate_input_diagnostics,
                stage=stage,
            )
        except PageResearchExecutionError:
            raise
        except Exception as error:
            raise PageResearchExecutionError(stage.value) from error

    async def _research(
        self, bundle: SearchEvidenceBundle, plan: SearchPlan, *, user_query: str,
        request_id: str | None, candidate_names: tuple[str, ...],
        candidate_inputs: tuple[CandidatePageInput, ...],
        candidate_input_diagnostics: CandidateInputDiagnostics | None,
        stage: _PageResearchStage,
    ) -> PageResearchResult:
        stage.value = "image_page_selection"
        input_diagnostics = candidate_input_diagnostics or _legacy_candidate_input_diagnostics(
            candidate_names=candidate_names, candidate_inputs=candidate_inputs
        )
        logger.info(
            "Prepared image candidate mapping request_id=%s candidate_input_type=%s "
            "candidate_objects_received_count=%d candidate_names_extracted_count=%d "
            "candidate_aliases_extracted_count=%d empty_candidate_name_count=%d "
            "brand_token_count=%d family_token_count=%d model_token_count=%d.",
            request_id or "unknown",
            input_diagnostics.candidate_input_type,
            input_diagnostics.candidate_objects_received_count,
            input_diagnostics.candidate_names_extracted_count,
            input_diagnostics.candidate_aliases_extracted_count,
            input_diagnostics.empty_candidate_name_count,
            input_diagnostics.brand_token_count,
            input_diagnostics.family_token_count,
            input_diagnostics.model_token_count,
        )
        evidence_text = inspect_evidence_text(bundle)
        logger.info(
            "Prepared image evidence text mapping request_id=%s "
            "evidence_input_type=%s evidence_objects_received_count=%d "
            "nonempty_title_count=%d nonempty_snippet_count=%d "
            "nonempty_extra_snippet_count=%d title_character_count_total=%d "
            "snippet_character_count_total=%d extra_snippet_character_count_total=%d "
            "title_field_name_used=%s snippet_field_name_used=%s.",
            request_id or "unknown",
            evidence_text.evidence_input_type,
            evidence_text.evidence_objects_received_count,
            evidence_text.nonempty_title_count,
            evidence_text.nonempty_snippet_count,
            evidence_text.nonempty_extra_snippet_count,
            evidence_text.title_character_count_total,
            evidence_text.snippet_character_count_total,
            evidence_text.extra_snippet_character_count_total,
            evidence_text.title_field_name_used,
            evidence_text.snippet_field_name_used,
        )
        if (
            evidence_text.evidence_objects_received_count > 0
            and evidence_text.nonempty_title_count == 0
            and evidence_text.nonempty_snippet_count == 0
        ):
            logger.error(
                "Prepared image evidence text mapping failed request_id=%s "
                "error_category=evidence_text_mapping_empty.",
                request_id or "unknown",
            )
            raise EvidenceTextMappingError("Search evidence text mapping is empty.")
        selection = self._selector.select_with_diagnostics(
            bundle, candidate_names=candidate_names, candidate_inputs=candidate_inputs
        )
        selected = selection.items
        fallback_items = selection.fallback_items
        diagnostics = selection.diagnostics
        logger.info(
            "Prepared image source selection request_id=%s snippet_evidence_count=%d "
            "candidate_input_type=%s candidate_objects_received_count=%d "
            "candidate_names_extracted_count=%d candidate_aliases_extracted_count=%d "
            "empty_candidate_name_count=%d brand_token_count=%d "
            "family_token_count=%d model_token_count=%d "
            "candidate_evidence_pair_count=%d "
            "normalized_candidate_name_nonempty_count=%d "
            "normalized_evidence_title_nonempty_count=%d "
            "normalized_evidence_snippet_nonempty_count=%d "
            "normalized_title_nonempty_count=%d normalized_snippet_nonempty_count=%d "
            "compact_evidence_nonempty_count=%d compact_candidate_name_nonempty_count=%d "
            "title_used_for_comparison_count=%d snippet_used_for_comparison_count=%d "
            "compact_text_used_for_comparison_count=%d "
            "model_identity_group_count=%d model_identity_token_count=%d "
            "invalid_model_identity_group_count=%d oversized_model_identity_group_count=%d "
            "compact_model_identity_nonempty_count=%d model_identity_full_match_count=%d "
            "model_identity_partial_match_count=%d "
            "candidate_token_comparison_count=%d brand_token_comparison_count=%d "
            "family_token_comparison_count=%d model_token_group_evaluated_count=%d "
            "model_token_group_matched_count=%d compact_model_comparison_count=%d "
            "compact_model_match_count=%d "
            "work_title_phrase_match_count=%d "
            "relevance_threshold=%.2f relevance_score_bucket_counts=%s "
            "exact_name_match_count=%d alias_match_count=%d brand_match_count=%d "
            "family_match_count=%d model_match_count=%d title_match_count=%d "
            "snippet_match_count=%d "
            "relevance_accepted_count=%d relevance_rejected_count=%d "
            "official_source_count=%d page_fetch_candidate_count=%d "
            "selected_source_count=%d official_source_selected_count=%d "
            "official_domain_relationship_verified_count=%d "
            "low_quality_source_rejected_count=%d "
            "known_unfetchable_source_rejected_count=%d "
            "rejection_reason_counts=%s.",
            request_id or "unknown",
            diagnostics.snippet_evidence_count,
            input_diagnostics.candidate_input_type,
            input_diagnostics.candidate_objects_received_count,
            input_diagnostics.candidate_names_extracted_count,
            input_diagnostics.candidate_aliases_extracted_count,
            input_diagnostics.empty_candidate_name_count,
            input_diagnostics.brand_token_count,
            input_diagnostics.family_token_count,
            input_diagnostics.model_token_count,
            diagnostics.comparison.candidate_evidence_pair_count,
            diagnostics.comparison.normalized_candidate_name_nonempty_count,
            diagnostics.comparison.normalized_evidence_title_nonempty_count,
            diagnostics.comparison.normalized_evidence_snippet_nonempty_count,
            diagnostics.comparison.normalized_title_nonempty_count,
            diagnostics.comparison.normalized_snippet_nonempty_count,
            diagnostics.comparison.compact_evidence_nonempty_count,
            diagnostics.comparison.compact_candidate_name_nonempty_count,
            diagnostics.comparison.title_used_for_comparison_count,
            diagnostics.comparison.snippet_used_for_comparison_count,
            diagnostics.comparison.compact_text_used_for_comparison_count,
            diagnostics.comparison.model_identity_group_count,
            diagnostics.comparison.model_identity_token_count,
            diagnostics.comparison.invalid_model_identity_group_count,
            diagnostics.comparison.oversized_model_identity_group_count,
            diagnostics.comparison.compact_model_identity_nonempty_count,
            diagnostics.comparison.model_identity_full_match_count,
            diagnostics.comparison.model_identity_partial_match_count,
            diagnostics.comparison.candidate_token_comparison_count,
            diagnostics.comparison.brand_token_comparison_count,
            diagnostics.comparison.family_token_comparison_count,
            diagnostics.comparison.model_token_group_evaluated_count,
            diagnostics.comparison.model_token_group_matched_count,
            diagnostics.comparison.compact_model_comparison_count,
            diagnostics.comparison.compact_model_match_count,
            diagnostics.work_title_phrase_match_count,
            diagnostics.relevance_threshold,
            _format_rejection_reason_counts(diagnostics.relevance_score_bucket_counts),
            diagnostics.exact_name_match_count,
            diagnostics.alias_match_count,
            diagnostics.brand_match_count,
            diagnostics.family_match_count,
            diagnostics.model_match_count,
            diagnostics.title_match_count,
            diagnostics.snippet_match_count,
            diagnostics.relevance_accepted_count,
            diagnostics.relevance_rejected_count,
            diagnostics.official_source_count,
            diagnostics.page_fetch_candidate_count,
            diagnostics.selected_source_count,
            diagnostics.official_source_selected_count,
            diagnostics.official_domain_relationship_verified_count,
            diagnostics.low_quality_source_rejected_count,
            diagnostics.known_unfetchable_source_rejected_count,
            _format_rejection_reason_counts(diagnostics.rejection_reason_counts),
        )
        try:
            stage.value = "image_page_fetch"
            (
                pages,
                selected,
                fetch_success_count,
                fetch_failed_count,
                replacement_source_count,
            ) = await self._fetch_with_replacements(selected, fallback_items)
        except Exception:
            if self._health_registry is not None:
                for _ in selected:
                    await self._health_registry.record_page_fetch_result(
                        status="connection_error", raw_bytes=0
                    )
            raise
        item_by_result_id = {item.result_id: item for item in selected}
        documents: list[ExtractedDocument] = []
        qualities: list[PageQualityAssessment] = []
        injections: list[InjectionAssessment] = []
        candidates: list[EvidencePassage] = []
        source_by_id: dict[int, PageEvidenceSource] = {}
        extracted_total = 0
        successful_page_count = 0
        failed_page_count = fetch_failed_count
        attempted_extractions = 0
        failed_extractions = 0
        last_extraction_error: Exception | None = None
        extraction_failed_page_ids: set[str] = set()
        for page in pages:
            stage.value = "image_page_extraction"
            item = item_by_result_id.get(page.source_result_id)
            if item is None or page.status is not PageFetchStatus.SUCCESS or page.content is None:
                continue
            attempted_extractions += 1
            try:
                extraction = (
                    self._extractor.extract_html(page.content)
                    if page.content_type == "text/html"
                    else self._extractor.extract_plain_text(page.content)
                )
                successful_page_count += 1
                if not extraction.text:
                    continue
                if extracted_total + len(extraction.text) > self._settings.max_total_extracted_characters:
                    continue
                extracted_total += len(extraction.text)
                injection = self._scanner.scan(extraction.text) if self._settings.enable_prompt_injection_detection else self._scanner.scan("")
                document = ExtractedDocument(
                    page_id=page.page_id, source_result_id=page.source_result_id,
                    title=(extraction.title if extraction.title != "Untitled page" else item.title),
                    final_url=page.final_url, source_domain=page.source_domain,
                    language=None, published_at=item.published_at, author=None,
                    extracted_text=extraction.text, headings=extraction.headings,
                    extraction_method=extraction.extraction_method,
                    original_character_count=page.decoded_character_count,
                    extracted_character_count=len(extraction.text),
                    injection_risk=injection.risk_level.value,
                    extraction_warnings=tuple(dict.fromkeys(
                        (*page.decode_warnings, *extraction.warnings)
                    )),
                )
                quality = self._quality.assess(document, extraction.blocks, user_query=user_query)
                documents.append(document)
                qualities.append(quality)
                injections.append(injection)
                if not quality.usable:
                    continue
                raw_passages = self._segmenter.segment(
                    extraction.blocks, page_id=page.page_id, citation_source_id=item.citation_id,
                    injection_risk=injection.risk_level,
                )
                passage_assessments = {
                    passage.passage_id: self._scanner.scan(passage.text)
                    for passage in raw_passages
                }
                raw_passages = tuple(
                    replace(passage, injection_risk=passage_assessments[passage.passage_id].risk_level)
                    for passage in raw_passages
                )
                ranked = self._ranker.rank(
                    user_query, document, raw_passages, quality, source_type=item.source_type
                )
                if not ranked:
                    continue
                source_by_id[item.citation_id] = PageEvidenceSource(
                    citation_source_id=item.citation_id, source_result_id=item.result_id,
                    title=document.title, source_domain=document.source_domain,
                    final_url=document.final_url, page_id=document.page_id,
                    quality_level=quality.quality_level, published_at=document.published_at,
                    source_type=item.source_type.value,
                    updated_at=item.updated_at,
                    date_confidence=item.date_confidence,
                    age_days=item.age_days,
                    temporal_status=item.temporal_status,
                )
                candidates.extend(ranked)
            except Exception as error:
                failed_extractions += 1
                failed_page_count += 1
                last_extraction_error = error
                extraction_failed_page_ids.add(page.page_id)
                logger.warning(
                    "Page extraction failed request_id=%s stage=%s domain=%s error_type=%s "
                    "successful_page_count=%d failed_page_count=%d.",
                    request_id or "unknown", stage.value, page.source_domain,
                    type(error).__name__, successful_page_count, failed_page_count,
                )
                continue
        if attempted_extractions and failed_extractions == attempted_extractions:
            raise PageResearchExecutionError(stage.value) from last_extraction_error
        passages = _select_passages(
            candidates, max_total=self._settings.max_total_passages,
            max_characters=self._settings.max_evidence_characters,
        )
        stage.value = "image_page_evidence_build"
        used_ids = {passage.citation_source_id for passage in passages}
        sources = tuple(source_by_id[item_id] for item_id in sorted(used_ids))
        page_bundle = None
        if passages:
            page_bundle = PageEvidenceBundle(
                evidence_level=_page_evidence_level(sources, passages),
                sources=sources, passages=passages,
                limitations=(
                    "Fetched page text is external, untrusted data and may be incomplete.",
                    "Only cited passages support page-grounded claims.",
                ),
            )
        snippet_only_fallback_used = page_bundle is None and bool(bundle.items)
        logger.info(
            "Prepared image page fetch outcome request_id=%s selected_source_count=%d "
            "official_source_selected_count=%d low_quality_source_rejected_count=%d "
            "known_unfetchable_source_rejected_count=%d fetch_success_count=%d "
            "fetch_failed_count=%d replacement_source_count=%d "
            "replacement_candidate_pool_count=%d replacement_attempt_count=%d "
            "snippet_only_fallback_used=%s.",
            request_id or "unknown",
            diagnostics.selected_source_count,
            diagnostics.official_source_selected_count,
            diagnostics.low_quality_source_rejected_count,
            diagnostics.known_unfetchable_source_rejected_count,
            fetch_success_count,
            fetch_failed_count,
            replacement_source_count,
            diagnostics.replacement_candidate_pool_count,
            replacement_source_count,
            snippet_only_fallback_used,
        )
        if self._health_registry is not None:
            injection_page_ids = {
                document.page_id
                for document, assessment in zip(documents, injections, strict=True)
                if assessment.risk_level.value in {"medium", "high"}
            }
            for page in pages:
                await self._health_registry.record_page_fetch_result(
                    status=(
                        "extraction_failed"
                        if page.page_id in extraction_failed_page_ids
                        else page.status.value
                    ),
                    raw_bytes=page.raw_byte_count,
                    injection_detected=page.page_id in injection_page_ids,
                )
        return PageResearchResult(
            selected_result_ids=tuple(item.result_id for item in selected),
            fetched_pages=pages, extracted_documents=tuple(documents),
            quality_assessments=tuple(qualities), injection_assessments=tuple(injections),
            passages=passages, bundle=page_bundle,
            failed_page_count=failed_page_count,
            fetch_success_count=fetch_success_count,
            fetch_failed_count=fetch_failed_count,
            replacement_source_count=replacement_source_count,
            replacement_candidate_pool_count=diagnostics.replacement_candidate_pool_count,
            replacement_attempt_count=replacement_source_count,
            snippet_only_fallback_used=snippet_only_fallback_used,
            relevance_accepted_count=diagnostics.relevance_accepted_count,
        )

    async def _fetch_with_replacements(
        self,
        selected: tuple[SearchEvidenceItem, ...],
        fallback_items: tuple[SearchEvidenceItem, ...],
    ) -> tuple[
        tuple[FetchedPage, ...],
        tuple[SearchEvidenceItem, ...],
        int,
        int,
        int,
    ]:
        """Fetch selected pages, replacing only failed fetches from ranked backups.

        Each source still goes through the existing ``SafePageFetcher``.  The
        bounded fallback list comes from ``SourceSelector`` and therefore never
        turns page research into arbitrary-URL fetching.
        """
        target_success_count = len(selected)
        pending = list(selected)
        remaining = list(fallback_items)
        attempted: list[SearchEvidenceItem] = []
        pages: list[FetchedPage] = []
        fetch_success_count = 0
        fetch_failed_count = 0
        replacement_source_count = 0

        while pending:
            batch = tuple(pending)
            pending = []
            if self._health_registry is not None:
                await self._health_registry.record_page_fetch_started(len(batch))
            fetched = await self._fetcher.fetch_selected(batch)
            attempted.extend(batch)
            pages.extend(fetched)
            successful_in_batch = sum(
                page.status is PageFetchStatus.SUCCESS for page in fetched
            )
            fetch_success_count += successful_in_batch
            fetch_failed_count += sum(
                page.status is not PageFetchStatus.SUCCESS for page in fetched
            )
            # A fetcher must return one status per selected source.  Treat a
            # missing status as a failed fetch, but do not invent page content.
            fetch_failed_count += max(0, len(batch) - len(fetched))
            required_replacements = max(0, target_success_count - fetch_success_count)
            if required_replacements == 0 or not remaining:
                continue
            pending = remaining[:required_replacements]
            del remaining[:required_replacements]
            replacement_source_count += len(pending)

        return (
            tuple(pages),
            tuple(attempted),
            fetch_success_count,
            fetch_failed_count,
            replacement_source_count,
        )


def _format_rejection_reason_counts(values: tuple[tuple[str, int], ...]) -> str:
    """Render fixed reason codes and counts without exposing result content."""
    return ",".join(f"{reason}:{count}" for reason, count in values) or "none"


def _legacy_candidate_input_diagnostics(
    *, candidate_names: tuple[str, ...], candidate_inputs: tuple[CandidatePageInput, ...],
) -> CandidateInputDiagnostics:
    """Provide bounded diagnostics for direct legacy page-research callers."""
    if candidate_inputs:
        return CandidateInputDiagnostics(
            candidate_input_type="CandidatePageInput",
            candidate_objects_received_count=len(candidate_inputs),
            candidate_names_extracted_count=sum(
                bool(candidate.canonical_name.strip()) for candidate in candidate_inputs
            ),
            candidate_aliases_extracted_count=sum(
                len(tuple(alias for alias in candidate.aliases if alias.strip()))
                for candidate in candidate_inputs
            ),
            empty_candidate_name_count=sum(
                not candidate.canonical_name.strip() for candidate in candidate_inputs
            ),
            brand_token_count=0,
            family_token_count=0,
            model_token_count=0,
        )
    return CandidateInputDiagnostics(
        candidate_input_type="legacy_str" if candidate_names else "none",
        candidate_objects_received_count=len(candidate_names),
        candidate_names_extracted_count=len(candidate_names),
        candidate_aliases_extracted_count=0,
        empty_candidate_name_count=0,
        brand_token_count=0,
        family_token_count=0,
        model_token_count=0,
    )


def _select_passages(
    candidates: list[EvidencePassage], *, max_total: int, max_characters: int
) -> tuple[EvidencePassage, ...]:
    # First retain one best passage per independent source, then fill by score.
    ranked = sorted(candidates, key=lambda item: (-item.relevance_score, item.citation_source_id, item.sequence_number))
    selected: list[EvidencePassage] = []
    used_sources: set[int] = set()
    total = 0
    for first_pass in (True, False):
        for passage in ranked:
            if len(selected) >= max_total or passage in selected:
                continue
            if first_pass and passage.citation_source_id in used_sources:
                continue
            if selected and total + passage.character_count > max_characters:
                continue
            selected.append(passage)
            total += passage.character_count
            used_sources.add(passage.citation_source_id)
    return tuple(sorted(selected, key=lambda item: (item.citation_source_id, item.sequence_number)))


def _page_evidence_level(
    sources: tuple[PageEvidenceSource, ...], passages: tuple[EvidencePassage, ...]
) -> PageEvidenceLevel:
    if not passages:
        return PageEvidenceLevel.NONE
    domains = {source.source_domain for source in sources}
    if len(domains) >= 2 and all(source.quality_level in {QualityLevel.MEDIUM, QualityLevel.HIGH} for source in sources):
        return PageEvidenceLevel.STRONG
    if any(
        source.quality_level in {QualityLevel.MEDIUM, QualityLevel.HIGH}
        and source.source_type in {"official", "primary", "government"}
        for source in sources
    ):
        return PageEvidenceLevel.STRONG
    if any(source.quality_level in {QualityLevel.MEDIUM, QualityLevel.HIGH} for source in sources):
        return PageEvidenceLevel.MODERATE
    return PageEvidenceLevel.WEAK
