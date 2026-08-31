"""Request-local deterministic search flow, without real web access in Phase 17A."""

import logging
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace

from services.config_loader import SearchSettings
from services.image_input import ImageInput
from services.observability.error_classifier import ErrorCategory, ErrorClassifier
from services.observability.health_registry import HealthRegistry

from .image_clue_extractor import ImageClueExtractor, validate_visible_clues
from .models import (
    EvidenceAssessment,
    ImageClueExtractionRequest,
    ImageClueExtractionStatus,
    ResearchScratchState,
    SearchExecutionContext,
    SearchMode,
    SearchOverride,
    SearchPlan,
    SearchPolicyInput,
    SearchDecision,
    SearchQuery,
    SearchResponse,
    SearchResultItem,
    NormalizedSearchEvidence,
    SearchEvidenceBundle,
)
from .evidence_bundle_builder import EvidenceBundleBuilder
from .entity_models import CandidateSearchPlan, EntityCandidate
from .page_research_service import PageResearchService
from .source_selector import CandidateInputDiagnostics, CandidatePageInput
from .evidence_assessment import candidate_name_token_counts
from .page_models import PageEvidenceBundle
from .search_evidence_evaluator import SearchEvidenceEvaluator
from .search_result_normalizer import SearchResultNormalizer
from .search_plan_builder import SearchPlanBuilder
from .search_policy_engine import SearchPolicyEngine
from .search_provider import SearchProvider
from .search_usage import SearchQuotaExceededError, SearchUsageAccountingService
from .brave_errors import SearchInvalidResponseError
from .lyric_identification import (
    LyricIdentification,
    LyricQuerySerializationDiagnostic,
    detect_lyric_identification,
    diagnose_lyric_query_serialization,
    match_lyric_phrase,
    normalize_phrase,
)


logger = logging.getLogger(__name__)


class SearchError(RuntimeError):
    """Base error safe for a transport adapter to classify without details."""


class SearchDisabledError(SearchError):
    pass


class SearchProviderUnavailableError(SearchError):
    pass


class SearchInsufficientEvidenceError(SearchError):
    pass


class SearchExecutionFailedError(SearchError):
    pass


@dataclass(frozen=True, slots=True)
class SearchOrchestrationResult:
    """Temporary result suitable for a subsequent answer step, never persistence."""

    scratch: ResearchScratchState
    provider_name: str | None
    search_performed: bool
    normalized_evidence: NormalizedSearchEvidence | None = None
    evidence_assessment: EvidenceAssessment | None = None
    evidence_bundle: SearchEvidenceBundle | None = None
    page_evidence_bundle: PageEvidenceBundle | None = None
    search_quota_reservation: object | None = None
    verified_candidate_evidence_pair_count: int | None = None
    lyric_query_stage: str | None = None
    lyric_search_early_stop: bool = False
    lyrics_primary_query_count: int = 0
    lyrics_primary_empty_result_count: int = 0
    lyrics_primary_raw_result_count: int = 0
    lyrics_secondary_provider_invoked: bool = False
    lyrics_secondary_query_count: int = 0
    lyrics_secondary_raw_result_count: int = 0
    lyrics_fallback_reason: str | None = None
    lyrics_secondary_provider_status: str = "not_applicable"
    lyric_query_serialization_diagnostics: tuple[
        LyricQuerySerializationDiagnostic, ...
    ] = ()
    external_search_call_attempted: bool = False
    execution_context: SearchExecutionContext | None = None


@dataclass(frozen=True, slots=True)
class _PreparedCandidateMapping:
    candidate_inputs: tuple[CandidatePageInput, ...]
    diagnostics: CandidateInputDiagnostics


@dataclass(frozen=True, slots=True)
class _LocalizedWorkCandidate:
    """A display-only work alias linked to an already verified lyric track."""

    title: str
    locale: str
    item: SearchResultItem
    song_match: bool
    work_relation_match: bool
    source_type: str


class SearchOrchestrator:
    """Policy -> optional clue extraction -> plan -> local/fake provider calls."""

    def __init__(
        self,
        settings: SearchSettings,
        policy_engine: SearchPolicyEngine,
        plan_builder: SearchPlanBuilder,
        *,
        provider: SearchProvider | None = None,
        image_clue_extractor: ImageClueExtractor | None = None,
        is_fake_provider: bool = False,
        health_registry: HealthRegistry | None = None,
        result_normalizer: SearchResultNormalizer | None = None,
        evidence_evaluator: SearchEvidenceEvaluator | None = None,
        bundle_builder: EvidenceBundleBuilder | None = None,
        usage_accounting: SearchUsageAccountingService | None = None,
        page_research_service: PageResearchService | None = None,
        lyrics_secondary_provider: SearchProvider | None = None,
    ) -> None:
        if is_fake_provider and settings.fake_provider_enabled_in_production:
            raise ValueError("Fake search provider must not be production enabled.")
        self._settings = settings
        self._policy_engine = policy_engine
        self._plan_builder = plan_builder
        self._provider = provider
        self._image_clue_extractor = image_clue_extractor
        self._is_fake_provider = is_fake_provider
        self._health_registry = health_registry
        self._result_normalizer = result_normalizer
        self._evidence_evaluator = evidence_evaluator or SearchEvidenceEvaluator()
        self._bundle_builder = bundle_builder
        self._usage_accounting = usage_accounting
        self._page_research_service = page_research_service
        self._lyrics_secondary_provider = lyrics_secondary_provider

    @property
    def provider_configured(self) -> bool:
        return self._provider is not None

    @property
    def fake_provider_active(self) -> bool:
        return self._provider is not None and self._is_fake_provider

    def decide(self, value: SearchPolicyInput, *, override: SearchOverride) -> object:
        """Expose the deterministic decision for admission without starting search work."""
        return self._policy_engine.decide(value, override=override)

    async def lookup_localized_lyric_title(
        self, *, canonical_title: str, context: SearchExecutionContext,
    ) -> tuple[str | None, str]:
        """Run at most one constrained Taiwanese/Chinese title lookup.

        The helper never translates a title.  It accepts only a title literally
        present in a returned Chinese source and leaves the English canonical
        title unchanged when no suitable source is available.
        """
        if self._provider is None:
            return None, "provider_unavailable"
        query = SearchQuery(
            query_id="lyric-localized", text=f'"{canonical_title}" 中文歌名',
            source="lyric_localized_title", priority=99, language="zh-TW",
        )
        try:
            response = await self._provider.search(query, context)
        except Exception as error:
            if self._usage_accounting is not None:
                await self._usage_accounting.record_failure(
                    query, context, query_index=query.priority, error=error,
                    operation_type="lyrics_localized_title_lookup",
                )
            logger.info(
                "Localized lyric title lookup request_id=%s localized_title_lookup_invoked=true "
                "localized_title_lookup_status=provider_error error_category=%s.",
                context.request_id, _safe_provider_error_category(error),
            )
            return None, "provider_error"
        if not response.success:
            if self._usage_accounting is not None:
                await self._usage_accounting.record_external_result(
                    context=context, provider_name="brave",
                    operation_type="lyrics_localized_title_lookup",
                    query_index=query.priority, result_count=0, usable_result_count=0,
                    duration_ms=response.request_duration_ms, outcome="provider_error",
                    error_category="unsuccessful_response",
                )
            return None, "no_reliable_localized_title"
        if self._usage_accounting is not None:
            await self._usage_accounting.record_success(
                response, context, query_index=query.priority,
                operation_type="lyrics_localized_title_lookup",
            )
        if not response.items:
            return None, "no_reliable_localized_title"
        for item in response.items:
            if item.source_type.value not in {"official", "news", "primary"} and not item.source_domain.endswith(".tw"):
                continue
            localized = _localized_alias_for_canonical(
                item.title,
                item.snippet,
                canonical_title,
                entity_kind="song",
            )
            if localized is not None:
                logger.info(
                    "Localized lyric title lookup request_id=%s localized_title_lookup_invoked=true "
                    "localized_title_lookup_status=found result_count=%d.",
                    context.request_id, len(response.items),
                )
                return localized, "found"
        logger.info(
            "Localized lyric title lookup request_id=%s localized_title_lookup_invoked=true "
            "localized_title_lookup_status=no_reliable_localized_title result_count=%d.",
            context.request_id, len(response.items),
        )
        return None, "no_reliable_localized_title"

    async def lookup_localized_lyric_work_name(
        self,
        *,
        canonical_work_name: str,
        context: SearchExecutionContext,
        canonical_song_title: str | None = None,
        preferred_locale: str = "zh-TW",
    ) -> tuple[str | None, str]:
        """Find a literal Chinese work alias through shared song/work evidence.

        The canonical work title can be short or in another script, so direct
        string similarity is intentionally not an identity requirement. When
        the verified song title is available, a candidate must instead occur
        with that song and an explicit release/collection relationship.
        """
        if self._provider is None:
            return None, "provider_unavailable"
        queries = _localized_work_query_plan(
            canonical_work_name=canonical_work_name,
            canonical_song_title=canonical_song_title,
            preferred_locale=preferred_locale,
            max_queries=self._settings.lyrics_secondary_provider.max_queries,
        )
        primary_responses, primary_error = await self._run_localized_work_queries(
            self._provider,
            queries,
            context,
        )
        primary_candidates, primary_rejections = _localized_work_candidates(
            _iter_response_items(primary_responses),
            canonical_work_name=canonical_work_name,
            canonical_song_title=canonical_song_title,
        )
        selected = _select_localized_work_candidate(
            primary_candidates,
            preferred_locale=preferred_locale,
        )
        secondary_invoked = False
        secondary_result_count = 0
        secondary_candidates: tuple[_LocalizedWorkCandidate, ...] = ()
        secondary_rejections: Counter[str] = Counter()
        secondary_error: Exception | None = None
        secondary_provider = self._lyrics_secondary_provider
        secondary_settings = self._settings.lyrics_secondary_provider
        if selected is None and secondary_settings.enabled and secondary_provider is not None and getattr(
            secondary_provider, "available", True,
        ):
            # The localized fallback is part of the parent lyric search and
            # deliberately shares its one logical search quota reservation.
            secondary_invoked = True
            secondary_responses, secondary_error = await self._run_localized_work_queries(
                secondary_provider,
                queries,
                context,
            )
            secondary_result_count = sum(
                len(response.items) for response in secondary_responses
            )
            secondary_candidates, secondary_rejections = _localized_work_candidates(
                _iter_response_items(secondary_responses),
                canonical_work_name=canonical_work_name,
                canonical_song_title=canonical_song_title,
            )
            selected = _select_localized_work_candidate(
                secondary_candidates,
                preferred_locale=preferred_locale,
            )

        primary_result_count = sum(len(response.items) for response in primary_responses)
        all_candidates = primary_candidates + secondary_candidates
        rejection_counts = primary_rejections + secondary_rejections
        effective_provider = (
            selected.item.provider_name if selected is not None else "none"
        )
        status = "resolved" if selected is not None else "no_reliable_localized_work_name"
        selection_basis = "none"
        if selected is not None:
            selection_basis = (
                "verified_title_entity"
                if selected.source_type == "result_title_segment"
                else "verified_snippet_metadata"
            )
        last_error = secondary_error or primary_error
        logger.info(
            "Localized lyric work lookup request_id=%s localized_work_name_lookup_invoked=true "
            "localized_work_name_lookup_status=%s localized_work_primary_provider=%s "
            "localized_work_primary_result_count=%d localized_work_secondary_provider_invoked=%s "
            "localized_work_secondary_result_count=%d localized_work_effective_provider=%s "
            "localized_work_query_count=%d localized_work_candidate_count=%d "
            "localized_work_candidate_locale_counts=%s localized_work_candidate_song_match_count=%d "
            "localized_work_candidate_work_relation_match_count=%d "
            "localized_work_raw_candidate_count=%d localized_work_boilerplate_rejected_count=%d "
            "localized_work_non_title_rejected_count=%d localized_work_whole_snippet_rejected_count=%d "
            "localized_work_candidate_source_type_counts=%s localized_work_rejection_reason_counts=%s "
            "localized_work_candidate_rejection_reason_counts=%s localized_work_fallback_to_canonical=%s "
            "localized_work_selected_locale=%s "
            "localized_work_selection_basis=%s error_category=%s.",
            context.request_id,
            status,
            getattr(self._provider, "provider_name", "none"),
            primary_result_count,
            secondary_invoked,
            secondary_result_count,
            effective_provider,
            len(queries),
            len(all_candidates),
            _safe_reason_counts(Counter(candidate.locale for candidate in all_candidates)),
            sum(candidate.song_match for candidate in all_candidates),
            sum(candidate.work_relation_match for candidate in all_candidates),
            rejection_counts["raw_candidate"],
            rejection_counts["boilerplate"],
            rejection_counts["non_title"],
            rejection_counts["whole_snippet"],
            _safe_reason_counts(Counter(candidate.source_type for candidate in all_candidates)),
            _safe_reason_counts(rejection_counts),
            _safe_reason_counts(rejection_counts),
            selected is None,
            selected.locale if selected is not None else "none",
            selection_basis,
            _safe_provider_error_category(last_error) if last_error is not None else "none",
        )
        return (selected.title, "resolved") if selected is not None else (None, status)

    async def _run_localized_work_queries(
        self,
        provider: SearchProvider,
        queries: tuple[SearchQuery, ...],
        context: SearchExecutionContext,
    ) -> tuple[tuple[SearchResponse, ...], Exception | None]:
        """Run bounded localization queries without exposing their text in logs."""
        responses: list[SearchResponse] = []
        first_error: Exception | None = None
        for index, query in enumerate(queries, start=1):
            try:
                response = await provider.search(
                    query,
                    replace(context, query_index=index, query_count_total=len(queries)),
                )
            except Exception as error:
                first_error = first_error or error
                if self._usage_accounting is not None:
                    await self._usage_accounting.record_failure(
                        query, context, query_index=index, error=error,
                        provider_name=_usage_provider_name(provider),
                        operation_type="lyrics_localized_work_lookup",
                    )
                continue
            if not response.success:
                if self._usage_accounting is not None:
                    await self._usage_accounting.record_external_result(
                        context=context,
                        provider_name=_usage_provider_name(provider),
                        operation_type="lyrics_localized_work_lookup",
                        query_index=index, result_count=0, usable_result_count=0,
                        duration_ms=response.request_duration_ms,
                        outcome="provider_error", error_category="unsuccessful_response",
                    )
                continue
            responses.append(response)
            if self._usage_accounting is not None:
                await self._usage_accounting.record_success(
                    response, context, query_index=index,
                    provider_name=_usage_provider_name(provider),
                    operation_type="lyrics_localized_work_lookup",
                )
        return tuple(responses), first_error

    def set_usage_accounting(self, usage_accounting: SearchUsageAccountingService) -> None:
        """Inject content-free accounting after the shared SQLite ledger is initialized."""
        if self._usage_accounting is not None:
            raise RuntimeError("Search usage accounting is already configured.")
        self._usage_accounting = usage_accounting

    async def commit_search_quota(self, reservation: object | None) -> None:
        if self._usage_accounting is not None:
            await self._usage_accounting.commit(reservation)  # type: ignore[arg-type]

    async def release_search_quota(self, reservation: object | None) -> None:
        if self._usage_accounting is not None:
            await self._usage_accounting.release(reservation)  # type: ignore[arg-type]

    async def settle_search_quota_after_pipeline(
        self,
        reservation: object | None,
        *,
        external_call_attempted: bool,
    ) -> bool:
        """Best-effort one-owner settlement for the request-level search hold.

        The search result is never retried or reclassified if ledger settlement
        fails.  The caller can preserve the original search/provider exception.
        """
        if reservation is None or self._usage_accounting is None:
            return False
        action = "commit" if external_call_attempted else "release"
        request_id = str(getattr(reservation, "parent_request_id", "unknown"))
        try:
            if external_call_attempted:
                await self._usage_accounting.commit(reservation)  # type: ignore[arg-type]
            else:
                await self._usage_accounting.release(reservation)  # type: ignore[arg-type]
        except Exception as error:
            logger.critical(
                "Search quota settlement failed parent_request_id=%s action=%s error_type=%s.",
                request_id, action, type(error).__name__,
            )
            return False
        return True

    async def run(
        self,
        value: SearchPolicyInput,
        context: SearchExecutionContext,
        *,
        override: SearchOverride = SearchOverride.DEFAULT,
        images: tuple[ImageInput, ...] = (),
    ) -> SearchOrchestrationResult:
        if not self._settings.enabled:
            raise SearchDisabledError("Search is disabled by startup configuration.")
        if (
            override is SearchOverride.FORCE_SEARCH
            and not self._settings.policy.explicit_command_enabled
        ):
            raise SearchDisabledError("Explicit search commands are disabled by configuration.")
        decision = self._policy_engine.decide(value, override=override)
        self._log_decision(context, decision, value)
        scratch = ResearchScratchState(decision=decision)
        if decision.mode is SearchMode.NONE:
            return SearchOrchestrationResult(
                scratch, None, False, execution_context=context,
            )
        await self._record_request(decision.mode)
        if decision.mode is SearchMode.INSUFFICIENT_EVIDENCE:
            await self._record_failure(ErrorCategory.VALIDATION)
            raise SearchInsufficientEvidenceError("Search requires clearer evidence.")

        clue_result = None
        if decision.image_clue_extraction_required:
            if self._image_clue_extractor is None:
                await self._record_failure(ErrorCategory.VALIDATION)
                raise SearchInsufficientEvidenceError("Image clue extraction is not configured.")
            if not images:
                await self._record_failure(ErrorCategory.VALIDATION)
                raise SearchInsufficientEvidenceError("No usable image evidence was supplied.")
            clue_result = validate_visible_clues(await self._image_clue_extractor.extract(
                ImageClueExtractionRequest(
                    images=images,
                    max_clue_characters=self._settings.policy.max_clue_characters,
                )
            ))
            if clue_result.status is ImageClueExtractionStatus.INSUFFICIENT:
                await self._record_failure(ErrorCategory.VALIDATION)
                raise SearchInsufficientEvidenceError("Image evidence is insufficient for search.")
            scratch = ResearchScratchState(decision=decision, clue_result=clue_result)

        try:
            plan = self._plan_builder.build(
                decision,
                value.user_text,
                image_clues=clue_result,
                locale=value.locale,
                previous_answer_challenged=(
                    value.is_reply_to_previous_assistant
                    and value.previous_assistant_answer_exists
                ),
                current_local_date=context.current_local_date,
            )
        except ValueError as error:
            await self._record_failure(ErrorCategory.VALIDATION)
            raise SearchInsufficientEvidenceError("Search lacks a safe, specific query.") from error
        scratch = ResearchScratchState(decision=decision, clue_result=clue_result, plan=plan)
        if not plan.queries:
            if decision.mode is SearchMode.REQUIRED:
                await self._record_failure(ErrorCategory.INTERNAL)
                raise SearchInsufficientEvidenceError("Search requires clearer evidence.")
            await self._record_success()
            return SearchOrchestrationResult(
                scratch, None, False, execution_context=context,
            )
        if self._provider is None:
            if decision.mode is SearchMode.REQUIRED:
                await self._record_failure(ErrorCategory.INTERNAL)
                raise SearchProviderUnavailableError("No search provider is configured.")
            # AUTO is advisory: with no provider the normal direct-answer path is
            # retained rather than treating an optional capability as a failure.
            await self._record_success()
            return SearchOrchestrationResult(
                scratch, None, False, execution_context=context,
            )

        search_quota_reservation = None
        if self._usage_accounting is not None:
            search_quota_reservation = await self._usage_accounting.reserve_event(
                context, ttl_seconds=120.0
            )
        responses: list[SearchResponse] = []
        failed_query_count = 0
        empty_query_result_count = 0
        failure_reasons: Counter[str] = Counter()
        executable_queries = plan.queries
        if self._settings.execution is not None:
            executable_queries = executable_queries[:self._settings.execution.max_queries_per_request]
        lyric_intent_detected = "lyric_identification" in decision.reason_codes
        lyric_identification = detect_lyric_identification(value.user_text)
        lyric_verified_exact_evidence = False
        lyric_exact_query_count = 0
        lyric_relaxed_query_count = 0
        lyric_exact_result_count = 0
        lyric_search_early_stop = False
        lyric_search_early_stop_reason = "none"
        lyric_query_diagnostic_count = 0
        lyric_primary_query_count = 0
        lyric_serialization_diagnostics: list[LyricQuerySerializationDiagnostic] = []
        external_search_call_attempted = False
        for query_index, query in enumerate(executable_queries, start=1):
            if (
                query.source in {"lyric_exact_with_keyword", "lyric_relaxed"}
                and lyric_verified_exact_evidence
            ):
                # A broad fragment is only a fallback. A result list is not
                # enough: stop only after programmatic exact/near evidence.
                lyric_search_early_stop = True
                lyric_search_early_stop_reason = "verified_exact_or_near_match"
                continue
            if query.source in {"lyric_exact", "lyric_exact_with_keyword"}:
                lyric_exact_query_count += 1
            elif query.source == "lyric_relaxed":
                lyric_relaxed_query_count += 1
            query_context = replace(
                context,
                query_index=query_index,
                query_count_total=len(executable_queries),
            )
            if lyric_intent_detected and query.source.startswith("lyric_"):
                serialization = diagnose_lyric_query_serialization(query.text)
                lyric_query_diagnostic_count += 1
                lyric_serialization_diagnostics.append(serialization)
                logger.info(
                    "Lyric query serialization provider=brave request_id=%s "
                    "lyric_query_character_count=%d lyric_query_token_count=%d "
                    "lyric_query_quote_pair_count=%d lyric_query_contains_instruction_text=%s "
                    "lyric_query_double_escape_detected=%s "
                    "lyric_query_url_encoded_before_provider=%s "
                    "query_serialization_valid=%s.",
                    context.request_id,
                    serialization.character_count,
                    serialization.token_count,
                    serialization.quote_pair_count,
                    serialization.contains_instruction_text,
                    serialization.double_escape_detected,
                    serialization.url_encoded_before_provider,
                    serialization.valid,
                )
                if not serialization.valid:
                    failed_query_count += 1
                    failure_reasons["invalid_query_serialization"] += 1
                    continue
                lyric_primary_query_count += 1
            try:
                external_search_call_attempted = True
                response = await self._provider.search(query, query_context)
            except Exception as error:
                failed_query_count += 1
                category = _safe_provider_error_category(error)
                failure_reasons[category] += 1
                if self._usage_accounting is not None:
                    await self._usage_accounting.record_failure(
                        query, context, query_index=query_index, error=error,
                        operation_type="web_search",
                    )
                logger.warning(
                    "Search provider query failed request_id=%s query_index=%d "
                    "query_count_total=%d error_type=%s error_category=%s.",
                    context.request_id,
                    query_index,
                    len(executable_queries),
                    type(error).__name__,
                    category,
                )
                continue
            if not response.success:
                failed_query_count += 1
                failure_reasons["unsuccessful_response"] += 1
                if self._usage_accounting is not None:
                    await self._usage_accounting.record_external_result(
                        context=context, provider_name="brave", operation_type="web_search",
                        query_index=query_index, result_count=0, usable_result_count=0,
                        duration_ms=response.request_duration_ms, outcome="provider_error",
                        error_category="unsuccessful_response",
                    )
                logger.warning(
                    "Search provider query failed request_id=%s query_index=%d "
                    "query_count_total=%d error_type=unsuccessful_response "
                    "error_category=unsuccessful_response.",
                    context.request_id,
                    query_index,
                    len(executable_queries),
                )
                continue
            responses.append(response)
            if query.source in {"lyric_exact", "lyric_exact_with_keyword"}:
                lyric_exact_result_count += len(response.items)
                if lyric_identification is not None and any(
                    match_lyric_phrase(
                        lyric_identification, item.title, item.snippet
                    ).matched
                    for item in response.items
                ):
                    lyric_verified_exact_evidence = True
            if not response.items:
                empty_query_result_count += 1
            if self._usage_accounting is not None:
                await self._usage_accounting.record_success(
                    response, context, query_index=query_index, operation_type="web_search",
                )
        if lyric_intent_detected:
            logger.info(
                "Lyric search query plan request_id=%s lyric_intent_detected=true "
                "quoted_phrase_present=%s exact_phrase_query_count=%d "
                "relaxed_phrase_query_count=%d exact_phrase_result_count=%d "
                "lyric_query_serialization_diagnostic_count=%d "
                "lyric_search_early_stop=%s lyric_search_early_stop_reason=%s "
                "lyric_query_stage=%s.",
                context.request_id,
                lyric_identification.quoted_phrase_present if lyric_identification is not None else False,
                lyric_exact_query_count,
                lyric_relaxed_query_count,
                lyric_exact_result_count,
                lyric_query_diagnostic_count,
                lyric_search_early_stop,
                lyric_search_early_stop_reason,
                "relaxed" if lyric_relaxed_query_count else "exact",
            )
            if lyric_identification is not None:
                logger.info(
                    "Lyric search phrase statistics request_id=%s original_phrase_token_count=%d "
                    "normalized_phrase_token_count=%d.",
                    context.request_id, lyric_identification.token_count,
                    lyric_identification.token_count,
                )
        total_raw_result_count = sum(len(response.items) for response in responses)
        partial_search_success = bool(total_raw_result_count and failed_query_count)
        logger.info(
            "Search provider batch request_id=%s successful_query_count=%d "
            "failed_query_count=%d empty_query_result_count=%d "
            "total_raw_result_count=%d partial_search_success=%s "
            "failure_reason_counts=%s.",
            context.request_id,
            len(responses),
            failed_query_count,
            empty_query_result_count,
            total_raw_result_count,
            partial_search_success,
            _safe_reason_counts(failure_reasons),
        )
        primary_raw_result_count = total_raw_result_count
        primary_empty_result_count = sum(
            1 for response in responses if not response.items
        )
        secondary_invoked = False
        secondary_query_count = 0
        secondary_raw_result_count = 0
        lyric_fallback_reason: str | None = None
        secondary_provider_status = "not_applicable"
        primary_has_verified_lyric_song_title = (
            lyric_identification is not None
            and _has_verified_lyric_song_title_evidence(
                lyric_identification, tuple(responses),
            )
        )
        secondary_settings = self._settings.lyrics_secondary_provider
        if (
            lyric_intent_detected
            and lyric_identification is not None
            and secondary_settings.enabled
            and not primary_has_verified_lyric_song_title
        ):
            lyric_fallback_reason = (
                "primary_all_empty"
                if primary_raw_result_count == 0
                else (
                    "primary_song_title_unverified"
                    if lyric_identification is not None
                    and _has_verified_lyric_evidence(
                        lyric_identification, tuple(responses),
                    )
                    else "primary_evidence_rejected"
                )
            )
            secondary_available = bool(
                self._lyrics_secondary_provider is not None
                and getattr(self._lyrics_secondary_provider, "available", True)
            )
            if self._lyrics_secondary_provider is None or not secondary_available:
                lyric_fallback_reason = "secondary_provider_unavailable"
                secondary_provider_status = "unavailable"
            else:
                # SerpApi is a provider fallback within this parent request;
                # it deliberately shares the existing text-search quota hold.
                if lyric_fallback_reason != "secondary_quota_exceeded":
                    secondary_had_valid_response = False
                    for secondary_index, query in enumerate(
                        executable_queries[:secondary_settings.max_queries], start=1
                    ):
                        if not query.source.startswith("lyric_"):
                            continue
                        serialization = diagnose_lyric_query_serialization(query.text)
                        lyric_serialization_diagnostics.append(serialization)
                        logger.info(
                            "Lyric query serialization provider=serpapi_google request_id=%s "
                            "lyric_query_character_count=%d lyric_query_token_count=%d "
                            "lyric_query_quote_pair_count=%d lyric_query_contains_instruction_text=%s "
                            "lyric_query_double_escape_detected=%s "
                            "lyric_query_url_encoded_before_provider=%s "
                            "query_serialization_valid=%s.",
                            context.request_id,
                            serialization.character_count,
                            serialization.token_count,
                            serialization.quote_pair_count,
                            serialization.contains_instruction_text,
                            serialization.double_escape_detected,
                            serialization.url_encoded_before_provider,
                            serialization.valid,
                        )
                        if not serialization.valid:
                            continue
                        secondary_query_count += 1
                        secondary_context = replace(
                            context,
                            query_index=secondary_index,
                            query_count_total=min(
                                len(executable_queries), secondary_settings.max_queries,
                            ),
                        )
                        try:
                            secondary_invoked = True
                            external_search_call_attempted = True
                            secondary_response = await self._lyrics_secondary_provider.search(
                                query, secondary_context,
                            )
                        except Exception as error:
                            failure_reasons[_safe_provider_error_category(error)] += 1
                            if self._usage_accounting is not None:
                                await self._usage_accounting.record_failure(
                                    query, context, query_index=secondary_index, error=error,
                                    provider_name="serpapi_google_text",
                                    operation_type="lyrics_secondary_search",
                                )
                            continue
                        if not secondary_response.success:
                            failure_reasons["secondary_unsuccessful_response"] += 1
                            if self._usage_accounting is not None:
                                await self._usage_accounting.record_external_result(
                                    context=context, provider_name="serpapi_google_text",
                                    operation_type="lyrics_secondary_search",
                                    query_index=secondary_index, result_count=0,
                                    usable_result_count=0,
                                    duration_ms=secondary_response.request_duration_ms,
                                    outcome="provider_error",
                                    error_category="unsuccessful_response",
                                )
                            continue
                        secondary_had_valid_response = True
                        responses.append(secondary_response)
                        secondary_raw_result_count += len(secondary_response.items)
                        if self._usage_accounting is not None:
                            await self._usage_accounting.record_success(
                                secondary_response, context, query_index=secondary_index,
                                provider_name="serpapi_google_text",
                                operation_type="lyrics_secondary_search",
                            )
                        if _has_verified_lyric_evidence(
                            lyric_identification, (secondary_response,)
                        ):
                            lyric_search_early_stop = True
                            lyric_search_early_stop_reason = "secondary_verified_exact_or_near_match"
                            break
                    secondary_provider_status = (
                        "completed" if secondary_had_valid_response and secondary_raw_result_count
                        else "empty_results" if secondary_had_valid_response
                        else "provider_error"
                    )
        if lyric_intent_detected:
            logger.info(
                "Lyrics provider fallback request_id=%s lyrics_primary_provider=brave "
                "lyrics_primary_all_empty=%s lyrics_secondary_provider_invoked=%s "
                "lyrics_secondary_provider_status=%s lyrics_secondary_result_count=%d.",
                context.request_id,
                primary_raw_result_count == 0,
                secondary_invoked,
                secondary_provider_status,
                secondary_raw_result_count,
            )
        total_raw_result_count = sum(len(response.items) for response in responses)
        if not responses or total_raw_result_count == 0:
            await self.settle_search_quota_after_pipeline(
                search_quota_reservation,
                external_call_attempted=external_search_call_attempted,
            )
            if lyric_intent_detected:
                # An empty lyric lookup is a normal, safe outcome.  Return its
                # bounded request-local diagnostics so ChatService can render
                # the fixed no-match response and persist the owner-only trace.
                completed = ResearchScratchState(
                    decision=decision,
                    clue_result=clue_result,
                    plan=plan,
                    responses=tuple(responses),
                )
                await self._record_success()
                return SearchOrchestrationResult(
                    completed,
                    getattr(self._provider, "provider_name", None),
                    True,
                    lyric_query_stage=(
                        "relaxed" if lyric_relaxed_query_count else "exact"
                    ),
                    lyric_search_early_stop=lyric_search_early_stop,
                    lyrics_primary_query_count=lyric_primary_query_count,
                    lyrics_primary_empty_result_count=primary_empty_result_count,
                    lyrics_primary_raw_result_count=primary_raw_result_count,
                    lyrics_secondary_provider_invoked=secondary_invoked,
                    lyrics_secondary_query_count=secondary_query_count,
                    lyrics_secondary_raw_result_count=secondary_raw_result_count,
                    lyrics_fallback_reason=lyric_fallback_reason,
                    lyrics_secondary_provider_status=secondary_provider_status,
                    lyric_query_serialization_diagnostics=tuple(
                        lyric_serialization_diagnostics
                    ),
                    external_search_call_attempted=external_search_call_attempted,
                    execution_context=context,
                )
            overall = SearchInvalidResponseError(
                "Search queries did not return usable web results.",
                error_category=(
                    "empty_response" if responses else "unknown_response_shape"
                ),
            )
            await self._record_failure(ErrorClassifier.classify(overall))
            raise SearchExecutionFailedError(
                "Search provider did not return usable results."
            ) from overall
        provider_name = _effective_result_provider(tuple(responses))
        logger.info(
            "Search provider results received request_id=%s primary_provider=%s "
            "secondary_provider=%s effective_result_provider=%s "
            "raw_result_count=%d query_count=%d.",
            context.request_id,
            getattr(self._provider, "provider_name", None),
            (
                getattr(self._lyrics_secondary_provider, "provider_name", None)
                if secondary_invoked else None
            ),
            provider_name,
            sum(len(response.items) for response in responses),
            len(responses),
        )
        normalized: NormalizedSearchEvidence | None = None
        assessment: EvidenceAssessment | None = None
        bundle: SearchEvidenceBundle | None = None
        page_bundle: PageEvidenceBundle | None = None
        page_research = None
        if self._result_normalizer is not None:
            normalized = self._result_normalizer.normalize(tuple(responses))
            assessment = self._evidence_evaluator.assess(decision, plan, normalized)
            if self._bundle_builder is not None and normalized.items:
                bundle = self._bundle_builder.build(plan, normalized, assessment)
            self._log_normalization(context, normalized, bundle)
            if bundle is not None:
                self._log_temporal_evidence(context, bundle)
            if bundle is not None and self._page_research_service is not None:
                try:
                    page_research = await self._page_research_service.research(
                        bundle, plan, user_query=value.user_text,
                        request_id=context.request_id,
                    )
                    page_bundle = page_research.bundle
                except Exception as error:
                    # Page fetching is an additional evidence tier.  Snippet
                    # evidence stays available, but no untrusted detail leaks.
                    logger.error(
                        "Page research failed request_id=%s error_type=%s.",
                        context.request_id, type(error).__name__,
                    )
            execution = self._settings.execution
            if (
                decision.mode is SearchMode.REQUIRED
                and execution is not None
                and execution.require_results_for_required_mode
                and normalized.usable_result_count < execution.minimum_usable_results
            ):
                await self.settle_search_quota_after_pipeline(
                    search_quota_reservation,
                    external_call_attempted=external_search_call_attempted,
                )
                await self._record_failure(ErrorCategory.VALIDATION)
                raise SearchInsufficientEvidenceError("Search returned insufficient usable evidence.")
        completed = ResearchScratchState(
            decision=decision, clue_result=clue_result, plan=plan, responses=tuple(responses),
            selected_page_result_ids=(
                page_research.selected_result_ids if page_research is not None else ()
            ),
            fetched_pages=(page_research.fetched_pages if page_research is not None else ()),
            extracted_documents=(page_research.extracted_documents if page_research is not None else ()),
            page_quality_assessments=(page_research.quality_assessments if page_research is not None else ()),
            injection_assessments=(page_research.injection_assessments if page_research is not None else ()),
            evidence_passages=(page_research.passages if page_research is not None else ()),
        )
        logger.info(
            "Search completed request_id=%s mode=%s query_count=%d source_count=%d provider=%s fake=%s.",
            context.request_id, decision.mode.value, len(responses),
            sum(len(response.items) for response in responses), provider_name,
            self.fake_provider_active,
        )
        await self._record_success()
        return SearchOrchestrationResult(
            completed, provider_name, True, normalized, assessment, bundle, page_bundle,
            search_quota_reservation,
            lyric_query_stage=(
                "relaxed" if lyric_relaxed_query_count else "exact"
                if lyric_intent_detected else None
            ),
            lyric_search_early_stop=lyric_search_early_stop,
            lyrics_primary_query_count=lyric_primary_query_count,
            lyrics_primary_empty_result_count=primary_empty_result_count,
            lyrics_primary_raw_result_count=primary_raw_result_count,
            lyrics_secondary_provider_invoked=secondary_invoked,
            lyrics_secondary_query_count=secondary_query_count,
            lyrics_secondary_raw_result_count=secondary_raw_result_count,
            lyrics_fallback_reason=lyric_fallback_reason,
            lyrics_secondary_provider_status=secondary_provider_status,
            lyric_query_serialization_diagnostics=tuple(
                lyric_serialization_diagnostics
            ),
            external_search_call_attempted=external_search_call_attempted,
            execution_context=context,
        )

    async def run_prepared(
        self,
        *,
        decision: SearchDecision,
        plan: SearchPlan,
        context: SearchExecutionContext,
        user_query: str,
        scratch_seed: ResearchScratchState | None = None,
        reserve_quota: bool = True,
    ) -> SearchOrchestrationResult:
        """Execute a finite visual-candidate plan without legacy clue extraction.

        The plan must already have been derived from high-confidence, direct
        visual evidence.  This prevents the Phase 17A extractor and Phase 17D
        extractor from charging twice for the same image.
        """
        if not self._settings.enabled:
            raise SearchDisabledError("Search is disabled by startup configuration.")
        if decision.mode is not SearchMode.REQUIRED:
            raise ValueError("A prepared image research plan must require search.")
        if not plan.queries:
            raise SearchInsufficientEvidenceError("Image research has no safe candidate query.")
        await self._record_request(decision.mode)
        base = scratch_seed or ResearchScratchState(decision=decision)
        candidate_mapping = _map_prepared_candidates(base)
        if (
            candidate_mapping.diagnostics.candidate_objects_received_count > 0
            and candidate_mapping.diagnostics.candidate_names_extracted_count == 0
        ):
            logger.error(
                "Prepared image candidate mapping failed request_id=%s "
                "candidate_input_type=%s candidate_objects_received_count=%d "
                "candidate_names_extracted_count=0 error_category=candidate_mapping_empty.",
                context.request_id,
                candidate_mapping.diagnostics.candidate_input_type,
                candidate_mapping.diagnostics.candidate_objects_received_count,
            )
            await self._record_failure(ErrorCategory.INTERNAL)
            raise SearchExecutionFailedError("Prepared image candidate mapping is empty.")
        if self._provider is None:
            await self._record_failure(ErrorCategory.INTERNAL)
            raise SearchProviderUnavailableError("No search provider is configured.")
        reservation = None
        if self._usage_accounting is not None and reserve_quota:
            reservation = await self._usage_accounting.reserve_event(context, ttl_seconds=120.0)
        responses: list[SearchResponse] = []
        failed_query_count = 0
        empty_query_result_count = 0
        failure_reasons: Counter[str] = Counter()
        executable_queries = plan.queries[:(
            self._settings.execution.max_queries_per_request if self._settings.execution is not None else len(plan.queries)
        )]
        for query_index, query in enumerate(executable_queries, start=1):
            query_context = replace(
                context,
                query_index=query_index,
                query_count_total=len(executable_queries),
            )
            try:
                response = await self._provider.search(query, query_context)
            except Exception as error:
                failed_query_count += 1
                category = _safe_provider_error_category(error)
                failure_reasons[category] += 1
                if self._usage_accounting is not None:
                    await self._usage_accounting.record_failure(
                        query, context, query_index=query_index, error=error
                    )
                logger.warning(
                    "Prepared image search query failed request_id=%s query_index=%d "
                    "query_count_total=%d error_type=%s error_category=%s.",
                    context.request_id,
                    query_index,
                    len(executable_queries),
                    type(error).__name__,
                    category,
                )
                continue
            if not response.success:
                failed_query_count += 1
                failure_reasons["unsuccessful_response"] += 1
                logger.warning(
                    "Prepared image search query failed request_id=%s query_index=%d "
                    "query_count_total=%d error_type=unsuccessful_response "
                    "error_category=unsuccessful_response.",
                    context.request_id,
                    query_index,
                    len(executable_queries),
                )
                continue
            responses.append(response)
            if not response.items:
                empty_query_result_count += 1
            if self._usage_accounting is not None:
                await self._usage_accounting.record_success(
                    response, context, query_index=query_index
                )
        total_raw_result_count = sum(len(response.items) for response in responses)
        partial_search_success = bool(total_raw_result_count and failed_query_count)
        logger.info(
            "Prepared image search provider batch request_id=%s "
            "successful_query_count=%d failed_query_count=%d "
            "empty_query_result_count=%d total_raw_result_count=%d "
            "partial_search_success=%s failure_reason_counts=%s.",
            context.request_id,
            len(responses),
            failed_query_count,
            empty_query_result_count,
            total_raw_result_count,
            partial_search_success,
            _safe_reason_counts(failure_reasons),
        )
        if not responses or total_raw_result_count == 0:
            if self._usage_accounting is not None:
                await self._usage_accounting.release(reservation)
            overall = SearchInvalidResponseError(
                "Image candidate queries did not return usable web results.",
                error_category=(
                    "empty_response" if responses else "unknown_response_shape"
                ),
            )
            await self._record_failure(ErrorClassifier.classify(overall))
            raise SearchExecutionFailedError(
                "Image candidate search did not return usable results."
            ) from overall
        provider_name = _effective_result_provider(tuple(responses))
        logger.info(
            "Prepared image search results received request_id=%s provider=%s "
            "raw_result_count=%d query_count=%d.",
            context.request_id,
            provider_name,
            sum(len(response.items) for response in responses),
            len(responses),
        )
        normalized = self._result_normalizer.normalize(tuple(responses)) if self._result_normalizer is not None else None
        assessment = self._evidence_evaluator.assess(decision, plan, normalized) if normalized is not None else None
        bundle = self._bundle_builder.build(plan, normalized, assessment) if self._bundle_builder is not None and normalized is not None and normalized.items else None
        if normalized is not None:
            self._log_normalization(context, normalized, bundle, prepared_image_research=True)
        page_research = None
        page_bundle = None
        if bundle is not None and self._page_research_service is not None:
            try:
                page_research = await self._page_research_service.research(
                    bundle, plan, user_query=user_query,
                    request_id=context.request_id,
                    candidate_inputs=candidate_mapping.candidate_inputs,
                    candidate_input_diagnostics=candidate_mapping.diagnostics,
                )
                page_bundle = page_research.bundle
            except Exception as error:
                root_error = error.__cause__ if error.__cause__ is not None else error
                if self._usage_accounting is not None:
                    await self._usage_accounting.release(reservation)
                await self._record_failure(ErrorClassifier.classify(root_error))
                logger.exception(
                    "Prepared image page research failed request_id=%s stage=%s error_type=%s.",
                    context.request_id,
                    getattr(error, "stage", "image_page_selection"),
                    type(root_error).__name__,
                )
                raise SearchExecutionFailedError(
                    "Prepared image page research failed."
                ) from error
        if normalized is None or not normalized.items:
            if self._usage_accounting is not None:
                await self._usage_accounting.release(reservation)
            await self._record_failure(ErrorCategory.VALIDATION)
            raise SearchInsufficientEvidenceError("Image candidate search returned no usable evidence.")
        completed = replace(
            base, plan=plan, responses=tuple(responses),
            selected_page_result_ids=(page_research.selected_result_ids if page_research is not None else ()),
            fetched_pages=(page_research.fetched_pages if page_research is not None else ()),
            extracted_documents=(page_research.extracted_documents if page_research is not None else ()),
            page_quality_assessments=(page_research.quality_assessments if page_research is not None else ()),
            injection_assessments=(page_research.injection_assessments if page_research is not None else ()),
            evidence_passages=(page_research.passages if page_research is not None else ()),
        )
        await self._record_success()
        return SearchOrchestrationResult(
            completed,
            provider_name,
            True,
            normalized,
            assessment,
            bundle,
            page_bundle,
            reservation,
            (
                page_research.relevance_accepted_count
                if page_research is not None
                else None
            ),
            execution_context=context,
        )

    async def _record_request(self, mode: SearchMode) -> None:
        if self._health_registry is not None:
            await self._health_registry.record_search_request(mode.value)

    async def _record_success(self) -> None:
        if self._health_registry is not None:
            await self._health_registry.record_search_success()

    async def _record_failure(self, category: ErrorCategory) -> None:
        if self._health_registry is not None:
            await self._health_registry.record_search_failure(category)

    @staticmethod
    def _log_normalization(
        context: SearchExecutionContext,
        normalized: NormalizedSearchEvidence,
        bundle: SearchEvidenceBundle | None,
        *,
        prepared_image_research: bool = False,
    ) -> None:
        """Log bounded counts only; never emit search text or URLs."""
        reason_counts = {
            "blocked_domain": normalized.blocked_result_count,
            "duplicate": normalized.duplicate_count,
            "result_limit": normalized.result_limit_rejected_count,
        }
        logger.info(
            "%ssearch evidence normalized request_id=%s raw_result_count=%d "
            "deduplicated_result_count=%d snippet_evidence_count=%d "
            "rejection_reason_counts=%s.",
            "Prepared image " if prepared_image_research else "",
            context.request_id,
            normalized.original_result_count,
            normalized.deduplicated_result_count,
            len(bundle.items) if bundle is not None else 0,
            _format_reason_counts(reason_counts),
        )

    @staticmethod
    def _log_temporal_evidence(
        context: SearchExecutionContext,
        bundle: SearchEvidenceBundle,
    ) -> None:
        """Log temporal aggregate counts only, never source text or query text."""
        logger.info(
            "Temporal search evidence request_id=%s dated_source_count=%d "
            "undated_source_count=%d recent_source_count=%d old_source_count=%d "
            "expired_prediction_count=%d followup_temporal_query_count=%d "
            "newest_source_age_days=%s.",
            context.request_id,
            bundle.dated_source_count,
            bundle.undated_source_count,
            bundle.recent_source_count,
            bundle.old_source_count,
            bundle.expired_prediction_count,
            bundle.followup_temporal_query_count,
            bundle.newest_source_age_days,
        )

    @staticmethod
    def _log_decision(context: SearchExecutionContext, decision: object, value: SearchPolicyInput) -> None:
        from .models import SearchDecision
        assert isinstance(decision, SearchDecision)
        logger.info(
            "Search policy decision request_id=%s mode=%s reason_codes=%s has_images=%s explicit_command=%s clue_extraction_required=%s text_search_intent=%s.",
            context.request_id, decision.mode.value, ",".join(decision.reason_codes),
            value.has_images, value.is_explicit_search_command,
            decision.image_clue_extraction_required,
            "lyrics_identification" if "lyric_identification" in decision.reason_codes else "none",
        )


def _has_verified_lyric_evidence(
    identification: LyricIdentification,
    responses: tuple[SearchResponse, ...],
) -> bool:
    """Return true only for exact/ordered-near phrase proof, never keywords."""
    for response in responses:
        for item in response.items:
            if match_lyric_phrase(identification, item.title, item.snippet).matched:
                return True
    return False


def _has_verified_lyric_song_title_evidence(
    identification: LyricIdentification,
    responses: tuple[SearchResponse, ...],
) -> bool:
    """Distinguish literal lyric proof from an explicit song-title assertion.

    This is an admission check for the secondary provider only.  Full title
    metadata remains fail-closed in ``resolve_lyric_evidence``; a work page
    with a lyric fragment must not suppress the bounded secondary lookup.
    """
    direct_song_cue = re.compile(
        r"\b(?:song|track|lyrics|music\s+video|theme)\b",
        re.IGNORECASE,
    )
    soundtrack_cue = re.compile(r"\b(?:ost|soundtrack)\b", re.IGNORECASE)
    for response in responses:
        for item in response.items:
            if not match_lyric_phrase(identification, item.title, item.snippet).matched:
                continue
            title = item.title
            if direct_song_cue.search(title) is not None:
                return True
            if soundtrack_cue.search(title) is not None and re.search(r"\s(?:\||—|-)\s", title):
                return True
    return False


def _format_reason_counts(values: dict[str, int]) -> str:
    """Format fixed count labels without logging result content."""
    return ",".join(
        f"{reason}:{count}"
        for reason, count in sorted(values.items())
        if count
    ) or "none"


def _effective_result_provider(
    responses: tuple[SearchResponse, ...],
) -> str | None:
    """Identify the provider(s) that supplied usable items, not first attempted.

    Empty Brave responses may precede useful SerpApi fallback responses.  The
    user-facing trace and operational logs must describe evidence provenance,
    rather than whichever provider happened to run first.
    """
    providers = tuple(dict.fromkeys(
        response.provider_name
        for response in responses
        if response.items and response.provider_name
    ))
    if not providers:
        return None
    if len(providers) == 1:
        return providers[0]
    return "mixed"


def _safe_provider_error_category(error: Exception) -> str:
    """Keep aggregate failure logs content-free and bounded."""
    value = getattr(error, "error_category", None)
    allowed = {
        "http_error",
        "empty_response",
        "invalid_json",
        "provider_error_payload",
        "missing_web_results",
        "schema_mismatch",
        "rate_limited",
        "timeout",
        "transport_error",
        "missing_api_key",
        "quota_exceeded",
        "provider_4xx",
        "provider_5xx",
        "unknown_response_shape",
        "provider_error",
    }
    return value if isinstance(value, str) and value in allowed else "provider_error"


def _safe_reason_counts(values: Counter[str]) -> str:
    return ",".join(
        f"{reason}:{count}"
        for reason, count in sorted(values.items())
        if count > 0
    ) or "none"


def _lyric_phrase_was_quoted(user_text: str) -> bool:
    """Return only a diagnostic flag; never emit the supplied lyric text."""
    identified = detect_lyric_identification(user_text)
    return identified.quoted_phrase_present if identified is not None else False


def _bracketed_han_title(value: str) -> str | None:
    """Accept only a literal Chinese book-title token from a trusted result."""
    import re
    match = re.search(r"[《\u3008]([^》\u3009]{2,80})[》\u3009]", value)
    if match is None:
        return None
    candidate = match.group(1).strip()
    return candidate if any("\u4e00" <= char <= "\u9fff" for char in candidate) else None


_LOCALIZED_WORK_RELATION_MARKER = re.compile(
    r"\b(?:ep|album|ost|soundtrack|original\s+soundtrack|single|mini\s+album)\b"
    r"|\u5c08\u8f2f|\u4e13\u8f91|\u539f\u8072\u5e36|\u539f\u58f0\u5e26|\u8ff7\u4f60\u5c08\u8f2f|\u8ff7\u4f60\u4e13\u8f91",
    re.IGNORECASE,
)
_SIMPLIFIED_ONLY_TITLE_HINTS = frozenset(
    "\u8fd9\u4e3a\u56fd\u4e2a\u4eec\u540e\u53d1\u91cc\u4e1c\u4e07\u4e0e\u53f0\u7f51\u6e38\u620f\u4e50\u7b80\u4f53"
)
_SEARCH_RESULT_BOILERPLATE = re.compile(
    r"(?:"
    r"(?:\u6211\u5011|\u76ee\u524d)?\s*\u7121\u6cd5(?:\u63d0\u4f9b|\u5b58\u53d6|\u4f7f\u7528).{0,24}(?:\u9801\u9762|\u7db2\u9801).{0,24}(?:\u63cf\u8ff0|\u8aaa\u660e|\u5167\u5bb9)?|"
    r"(?:\u6b64|\u9019)?(?:\u9801\u9762|\u7db2\u9801).{0,16}(?:\u63cf\u8ff0|\u8aaa\u660e).{0,16}(?:\u7121\u6cd5|\u4e0d\u53ef|\u6c92\u6709|\u4e0d\u63d0\u4f9b)|"
    r"(?:\u767b\u5165|\u67e5\u770b).{0,24}(?:\u5b8c\u6574\u5167\u5bb9|\u7e7c\u7e8c)|"
    r"(?:\u9700\u8981|\u8acb)?\s*\u767b\u5165.{0,24}(?:\u5b58\u53d6|\u67e5\u770b|\u5167\u5bb9)|"
    r"(?:\u5167\u5bb9\u7121\u6cd5\u4f7f\u7528|\u7121\u6cd5\u5b58\u53d6\u6b64\u9801\u9762)|"
    r"no\s+information\s+is\s+available\s+for\s+this\s+page|"
    r"a\s+description\s+for\s+this\s+result\s+is\s+not\s+available|"
    r"this\s+page\s+is\s+not\s+available|page\s+not\s+found|"
    r"access\s+denied|(?:sign\s*in|log\s*in).{0,24}(?:continue|content|access)|"
    r"(?:sign\s*in|log\s*in)\s+(?:is\s+)?required|login\s+required|"
    r"javascript\s+is\s+disabled|enable\s+javascript"
    r")",
    re.IGNORECASE,
)
_NON_ENTITY_TITLE_TERMS = frozenset({
    "\u641c\u5c0b\u7d50\u679c", "\u641c\u7d22\u7d50\u679c", "\u6b64\u9801\u9762", "\u6b64\u7db2\u9801", "\u63cf\u8ff0",
    "\u8aaa\u660e", "\u63d0\u4f9b", "\u76ee\u524d", "\u7121\u6cd5", "\u767b\u5165", "\u5b8c\u6574\u5167\u5bb9",
})
_SNIPPET_WORK_METADATA_FIELD = re.compile(
    r"(?:\b(?:ep|album|ost|soundtrack|release)\b|\u5c08\u8f2f|\u4e13\u8f91|\u539f\u8072\u5e36|\u539f\u58f0\u5e26)\s*[:\uff1a]\s*"
    r"(?P<value>[^\n|\u2014;,.\u3002]{1,50})",
    re.IGNORECASE,
)
_SNIPPET_WORK_RELATION_PHRASE = re.compile(
    r"(?:\u6536\u9304\u65bc|\u6536\u5f55\u4e8e|\u6536\u9304\u5728|\u6536\u5f55\u5728)\s*"
    r"(?P<value>[\u4e00-\u9fffA-Za-z0-9 ]{1,50}?(?:EP|OST|Album|Soundtrack))"
    r"(?=\s*(?:\u4e2d|\u88e1|\u91cc|[\uff0c,\u3002.]|$))",
    re.IGNORECASE,
)


def _localized_work_query_plan(
    *,
    canonical_work_name: str,
    canonical_song_title: str | None,
    preferred_locale: str,
    max_queries: int,
) -> tuple[SearchQuery, ...]:
    """Build a short, literal, non-encoded work-localization plan."""
    locale_hint = (
        "\u7e41\u9ad4\u4e2d\u6587" if preferred_locale.casefold().replace("_", "-").startswith("zh")
        else "\u4e2d\u6587\u540d\u7a31"
    )
    song = (canonical_song_title or "").strip()
    work = canonical_work_name.strip()
    if song:
        raw_queries = (
            f'"{song}" "{work}"',
            f'"{song}" "{work}" {locale_hint}',
            f'"{song}" EP {locale_hint}',
        )
    else:
        # Compatibility path for callers that have verified a work but not a
        # song. It cannot provide cross-language relation verification.
        raw_queries = (f'"{work}" \u4e2d\u6587\u540d\u7a31',)
    values: list[SearchQuery] = []
    seen: set[str] = set()
    for value in raw_queries:
        if value in seen:
            continue
        seen.add(value)
        values.append(SearchQuery(
            query_id=f"lyric-localized-work-{len(values) + 1}",
            text=value,
            source="lyric_localized_work",
            priority=99 + len(values),
            language="zh-TW" if locale_hint == "\u7e41\u9ad4\u4e2d\u6587" else preferred_locale,
        ))
        if len(values) >= max(1, min(max_queries, 3)):
            break
    return tuple(values)


def _iter_response_items(
    responses: Iterable[SearchResponse],
) -> Iterable[SearchResultItem]:
    for response in responses:
        yield from response.items


def _localized_work_candidates(
    items: Iterable[SearchResultItem],
    *,
    canonical_work_name: str,
    canonical_song_title: str | None,
) -> tuple[tuple[_LocalizedWorkCandidate, ...], Counter[str]]:
    """Accept display aliases only when their song/work relation is explicit."""
    accepted: list[_LocalizedWorkCandidate] = []
    rejected: Counter[str] = Counter()
    seen: set[str] = set()
    for item in items:
        combined = "\n".join(value for value in (item.title, item.snippet) if value)
        if not combined:
            rejected["empty_evidence_text"] += 1
            continue
        if canonical_song_title:
            song_match = _normalized_name_present(canonical_song_title, combined)
            values, extraction_rejections = _localized_work_title_candidates_from_result(
                item.title,
                item.snippet,
            )
            rejected.update(extraction_rejections)
            if not values:
                rejected["no_localized_work_candidate"] += 1
                continue
            for value, source_type in values:
                relation_match = bool(
                    _LOCALIZED_WORK_RELATION_MARKER.search(value)
                    or _LOCALIZED_WORK_RELATION_MARKER.search(combined)
                    or _normalized_name_present(canonical_work_name, combined)
                )
                if not song_match:
                    rejected["missing_canonical_song_match"] += 1
                    continue
                if not relation_match:
                    rejected["missing_work_relation"] += 1
                    continue
                _append_localized_work_candidate(
                    accepted,
                    seen,
                    title=value,
                    item=item,
                    song_match=True,
                    work_relation_match=True,
                    source_type=source_type,
                )
            continue

        # Legacy non-disambiguated path: preserve the former literal bilingual
        # extraction and source-quality check for callers without a song title.
        if (
            item.source_type.value not in {"official", "news", "primary"}
            and not item.source_domain.endswith(".tw")
        ):
            rejected["legacy_source_not_trusted"] += 1
            continue
        localized = _localized_alias_for_canonical(
            item.title,
            item.snippet,
            canonical_work_name,
            entity_kind="work",
        )
        if localized is None:
            rejected["legacy_literal_alias_missing"] += 1
            continue
        _append_localized_work_candidate(
            accepted,
            seen,
            title=localized,
            item=item,
            song_match=False,
            work_relation_match=True,
            source_type="legacy_bilingual_alias",
        )
    return tuple(accepted), rejected


def _append_localized_work_candidate(
    values: list[_LocalizedWorkCandidate],
    seen: set[str],
    *,
    title: str,
    item: SearchResultItem,
    song_match: bool,
    work_relation_match: bool,
    source_type: str,
) -> None:
    normalized = normalize_phrase(title)
    if not normalized:
        return
    if normalized in seen:
        return
    seen.add(normalized)
    values.append(_LocalizedWorkCandidate(
        title=title,
        locale=_localized_work_locale(title),
        item=item,
        song_match=song_match,
        work_relation_match=work_relation_match,
        source_type=source_type,
    ))


def _localized_work_title_candidates_from_result(
    title: str,
    snippet: str,
) -> tuple[tuple[tuple[str, str], ...], Counter[str]]:
    """Extract title-like work aliases without treating a whole snippet as one."""
    values: list[tuple[str, str]] = []
    rejected: Counter[str] = Counter()
    if title.strip() and _is_search_result_boilerplate(title):
        rejected["raw_candidate"] += 1
        rejected["boilerplate"] += 1
    else:
        for raw in _title_segments_for_localized_work(title):
            rejected["raw_candidate"] += 1
            candidate = _clean_localized_work_candidate(raw)
            reason = _localized_work_candidate_rejection_reason(candidate)
            if reason is not None:
                rejected[reason] += 1
                continue
            values.append((candidate, "result_title_segment"))

    if snippet.strip():
        if _is_search_result_boilerplate(snippet):
            rejected["boilerplate"] += 1
            rejected["whole_snippet"] += 1
        else:
            snippet_values = _snippet_localized_work_entities(snippet)
            if not snippet_values and any(
                "\u4e00" <= character <= "\u9fff" for character in snippet
            ):
                rejected["whole_snippet"] += 1
            for raw, source_type in snippet_values:
                rejected["raw_candidate"] += 1
                candidate = _clean_localized_work_candidate(raw)
                reason = _localized_work_candidate_rejection_reason(candidate)
                if reason is not None:
                    rejected[reason] += 1
                    continue
                values.append((candidate, source_type))

    deduplicated: list[tuple[str, str]] = []
    seen: set[str] = set()
    for value, source_type in values:
        key = normalize_phrase(value)
        if key and key not in seen:
            seen.add(key)
            deduplicated.append((value, source_type))
    return tuple(deduplicated), rejected


def _title_segments_for_localized_work(title: str) -> tuple[str, ...]:
    if _is_search_result_boilerplate(title):
        return ()
    values = [match.group(1) for match in re.finditer(r"[《〈]([^》〉]{2,80})[》〉]", title)]
    values.extend(re.split(r"[|\u2014\-:;]+", title))
    return tuple(values)


def _snippet_localized_work_entities(snippet: str) -> tuple[tuple[str, str], ...]:
    """Permit only explicit fields or a bounded release-relation phrase."""
    values: list[tuple[str, str]] = []
    values.extend(
        (match.group("value"), "snippet_metadata_field")
        for match in _SNIPPET_WORK_METADATA_FIELD.finditer(snippet)
    )
    values.extend(
        (match.group("value"), "snippet_relation_phrase")
        for match in _SNIPPET_WORK_RELATION_PHRASE.finditer(snippet)
    )
    return tuple(values)


def _clean_localized_work_candidate(value: str) -> str:
    return value.strip(" \t\"'“”《》〈〉（）()[]")


def _localized_work_candidate_rejection_reason(value: str) -> str | None:
    if not value or len(value) > 80:
        return "non_title"
    if _is_search_result_boilerplate(value):
        return "boilerplate"
    if not _is_valid_localized_entity_name(value):
        return "non_title"
    return None


def _is_search_result_boilerplate(value: str) -> bool:
    normalized = " ".join(value.split())
    return bool(normalized and _SEARCH_RESULT_BOILERPLATE.search(normalized))


def _is_valid_localized_entity_name(value: str) -> bool:
    """Require a short name form before locale can influence selection."""
    normalized = " ".join(value.split()).strip()
    if (
        not normalized
        or len(normalized) > 60
        or normalized.endswith(("。", ".", "！", "?", "？"))
        or not any("\u4e00" <= character <= "\u9fff" for character in normalized)
    ):
        return False
    lowered = normalized.casefold()
    if any(term in lowered for term in _NON_ENTITY_TITLE_TERMS):
        return False
    return not _is_search_result_boilerplate(normalized)


def _normalized_name_present(name: str, text: str) -> bool:
    normalized_name = normalize_phrase(name)
    return bool(normalized_name and normalized_name in normalize_phrase(text))


def _localized_work_locale(value: str) -> str:
    han = [character for character in value if "\u4e00" <= character <= "\u9fff"]
    if han and any(character in _SIMPLIFIED_ONLY_TITLE_HINTS for character in han):
        return "zh-Hans"
    return "zh-Hant" if han else "unknown"


def _select_localized_work_candidate(
    candidates: tuple[_LocalizedWorkCandidate, ...],
    *,
    preferred_locale: str,
) -> _LocalizedWorkCandidate | None:
    if not candidates:
        return None
    preferred = preferred_locale.casefold().replace("_", "-")
    return max(
        candidates,
        key=lambda candidate: (
            _localized_work_title_likeness_score(candidate.source_type),
            _localized_work_locale_score(candidate.locale, preferred),
            _localized_work_source_score(candidate.item),
            -candidate.item.rank,
            normalize_phrase(candidate.title),
        ),
    )


def _localized_work_locale_score(locale: str, preferred_locale: str) -> int:
    if preferred_locale.startswith("zh"):
        return {"zh-Hant": 3, "zh-Hans": 2}.get(locale, 1)
    return 2 if locale == preferred_locale else 1


def _localized_work_title_likeness_score(source_type: str) -> int:
    """Rank bounded title entities before display-locale preferences."""
    return {
        "result_title_segment": 3,
        "snippet_metadata_field": 2,
        "snippet_relation_phrase": 1,
        "legacy_bilingual_alias": 1,
    }.get(source_type, 0)


def _localized_work_source_score(item: SearchResultItem) -> int:
    return 2 if item.source_type.value in {"official", "primary", "news"} else 1


def _localized_alias_for_canonical(
    title: str,
    snippet: str,
    canonical_name: str,
    *,
    entity_kind: str,
) -> str | None:
    """Return a literal bilingual alias without confusing a work for a song.

    A Chinese token next to an English name is not enough: lyric-song lookups
    also require a local song/track marker.  This prevents a game/wiki title
    from replacing the verified song name simply because both appear together.
    """
    import re

    escaped_name = re.escape(canonical_name.strip())
    if not escaped_name:
        return None
    combined = "\n".join(value for value in (title, snippet) if value)
    if not combined:
        return None
    if entity_kind == "song" and re.search(
        r"\b(?:song|track|lyrics)\b|\u6b4c\u66f2|\u6b4c\u540d|\u66f2\u540d",
        combined,
        re.IGNORECASE,
    ) is None:
        return None

    patterns = (
        rf"{escaped_name}\s*[\uFF08(]\s*(?P<han>[^\uFF09)]{{2,80}})\s*[\uFF09)]",
        rf"\u300a(?P<han>[^\u300b]{{2,80}})\u300b\s*(?:[(:\-\u2014]\s*)?{escaped_name}",
        rf"{escaped_name}\s*(?:[(:\-\u2014]\s*)?\u300a(?P<han>[^\u300b]{{2,80}})\u300b",
        rf"\u300a(?P<han>[^\u300b]{{2,80}})\u300b\s*[（(]\s*{escaped_name}\s*[）)]",
        rf"{escaped_name}\s*[（(]\s*(?P<han>[\u4e00-\u9fff]{2,80})\s*[）)]",
    )
    for pattern in patterns:
        match = re.search(pattern, combined, re.IGNORECASE)
        if match is None:
            continue
        candidate = match.group("han").strip(" \t:|-\u2014")
        if any("\u4e00" <= character <= "\u9fff" for character in candidate):
            return candidate
    return None


def _map_prepared_candidates(base: ResearchScratchState) -> _PreparedCandidateMapping:
    """Map the formal candidate-plan fields into page-relevance inputs once."""
    candidate_plan = base.candidate_search_plan
    received: tuple[object, ...]
    if isinstance(candidate_plan, CandidateSearchPlan):
        received = candidate_plan.candidates
    else:
        received = base.entity_candidates
    type_names = tuple(sorted({type(candidate).__name__ for candidate in received}))
    inputs: list[CandidatePageInput] = []
    empty_candidate_name_count = 0
    alias_count = 0
    brand_token_count = 0
    family_token_count = 0
    model_token_count = 0
    for candidate in received:
        if not isinstance(candidate, EntityCandidate):
            empty_candidate_name_count += 1
            continue
        canonical_name = candidate.canonical_name.strip()
        if not canonical_name:
            empty_candidate_name_count += 1
            continue
        aliases = tuple(alias.strip() for alias in candidate.aliases if alias.strip())
        token_counts = candidate_name_token_counts(canonical_name)
        inputs.append(CandidatePageInput(
            canonical_name,
            aliases,
            candidate.candidate_type.value,
        ))
        alias_count += len(aliases)
        brand_token_count += token_counts.brand_token_count
        family_token_count += token_counts.family_token_count
        model_token_count += token_counts.model_token_count
    return _PreparedCandidateMapping(
        tuple(inputs),
        CandidateInputDiagnostics(
            candidate_input_type=",".join(type_names) if type_names else "none",
            candidate_objects_received_count=len(received),
            candidate_names_extracted_count=len(inputs),
            candidate_aliases_extracted_count=alias_count,
            empty_candidate_name_count=empty_candidate_name_count,
            brand_token_count=brand_token_count,
            family_token_count=family_token_count,
            model_token_count=model_token_count,
        ),
    )


def _usage_provider_name(provider: object) -> str:
    """Map the existing transport name to the stable text-search ledger name."""
    name = getattr(provider, "provider_name", "brave")
    return "serpapi_google_text" if name == "serpapi_google" else "brave"
