"""Phase 17D's bounded visual-evidence -> search -> resolution request flow."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from datetime import datetime, timezone

from services.config_loader import ImageResearchSettings
from services.image_input import ImageInput
from services.observability.error_classifier import ErrorCategory
from services.observability.health_registry import HealthRegistry

from .candidate_search_planner import CandidateSearchPlanner
from .entity_candidate_generator import (
    CandidateGenerationDiagnostics,
    EntityCandidateGenerator,
)
from .entity_models import (
    EntityCandidate,
    EntityCandidateType,
    EntityResolutionResult,
    EntityResolutionStatus,
    FinalImageResearchBundle,
)
from .entity_resolver import EntityResolver
from .final_image_research_bundle import FinalImageResearchBundleBuilder
from .image_research_policy import ImageResearchDecision, ImageResearchPolicy
from .image_research_usage import ImageResearchExecutionContext, ImageResearchUsageRecorder
from .hybrid_image_search_router import (
    IdentifyingSignalAssessment,
    HybridImageSearchRoute,
    HybridImageSearchRouter,
)
from .models import ImageResearchIntent, ResearchScratchState, SearchDecision, SearchExecutionContext, SearchMode, SearchPlan
from .qwen_visual_evidence_extractor import (
    VisualEvidenceExtractionError,
    VisualEvidenceExtractor,
    VisualExtractionDomainValidationError,
    VisualExtractionJSONSyntaxInvalidError,
    VisualExtractionOutputTruncatedError,
    VisualExtractionProviderError,
    VisualExtractionProviderTimeoutError,
    VisualExtractionReportConstructionError,
    VisualExtractionSchemaInvalidError,
)
from .search_orchestrator import (
    SearchExecutionFailedError, SearchInsufficientEvidenceError, SearchOrchestrationResult,
    SearchOrchestrator, SearchProviderUnavailableError,
)
from .reverse_image_evidence import ReverseImageEvidenceBundle
from .visual_evidence_models import VisualEvidenceReport, VisualEvidenceStatus
from .visual_web_consistency import VisualWebConsistencyEvaluator


logger = logging.getLogger(__name__)


class ImageResearchError(RuntimeError):
    """Base request-local image research error, intentionally free of model content."""

    def __init__(
        self, message: str, *, fallback_entity_type: str = "unknown"
    ) -> None:
        super().__init__(message)
        self.fallback_entity_type = fallback_entity_type


class ImageResearchInsufficientError(ImageResearchError):
    pass


class ImageResearchOutputTruncatedError(ImageResearchError):
    pass


class ImageResearchSchemaInvalidError(ImageResearchError):
    pass


class ImageResearchProviderTimeoutError(ImageResearchError):
    pass


class ImageResearchProviderError(ImageResearchError):
    pass


class ImageResearchSearchError(ImageResearchError):
    pass


@dataclass(frozen=True, slots=True)
class ImageResearchPreparation:
    """All fields are request-RAM-only and intentionally excluded from persistence APIs."""

    decision: ImageResearchDecision
    scratch: ResearchScratchState | None
    search_result: SearchOrchestrationResult | None
    visual_report: VisualEvidenceReport | None
    resolution: EntityResolutionResult | None
    final_bundle: FinalImageResearchBundle | None
    visual_extraction_result: object | None
    requires_final_qwen: bool
    execution_context: SearchExecutionContext | None = None


class ImageResearchOrchestrator:
    """Run at most one extraction and one final Qwen answer per research request."""

    def __init__(
        self, *, settings: ImageResearchSettings, visual_extractor: VisualEvidenceExtractor,
        search_orchestrator: SearchOrchestrator, candidate_generator: EntityCandidateGenerator | None = None,
        candidate_planner: CandidateSearchPlanner | None = None, entity_resolver: EntityResolver | None = None,
        consistency_evaluator: VisualWebConsistencyEvaluator | None = None,
        final_bundle_builder: FinalImageResearchBundleBuilder | None = None,
        health_registry: HealthRegistry | None = None,
        usage_recorder: ImageResearchUsageRecorder | None = None,
        hybrid_image_search_router: HybridImageSearchRouter | None = None,
    ) -> None:
        self._settings = settings
        self._policy = ImageResearchPolicy(settings)
        self._visual_extractor = visual_extractor
        self._search_orchestrator = search_orchestrator
        self._candidate_generator = candidate_generator or EntityCandidateGenerator(
            settings.visual_extraction, settings.entity_resolution
        )
        self._candidate_planner = candidate_planner or CandidateSearchPlanner(
            search_orchestrator._settings.policy, settings.entity_resolution
        )
        self._entity_resolver = entity_resolver or EntityResolver(settings.entity_resolution)
        self._consistency_evaluator = consistency_evaluator or VisualWebConsistencyEvaluator()
        self._final_bundle_builder = final_bundle_builder or FinalImageResearchBundleBuilder(settings.final_answer)
        self._health_registry = health_registry
        # Kept as a constructor seam for existing integrations.  Phase 3B-2
        # deliberately moved all writes to operation owners, so the
        # orchestrator itself never emits a ledger row through this value.
        del usage_recorder
        self._hybrid_image_search_router = (
            hybrid_image_search_router
            or HybridImageSearchRouter(settings.reverse_image_search)
        )

    @property
    def enabled(self) -> bool:
        return self._settings.enabled

    def decide(self, user_text: str, *, image_count: int, is_reply_to_assistant: bool = False) -> ImageResearchDecision:
        if image_count == 0:
            return ImageResearchDecision(
                ImageResearchIntent.INSUFFICIENT,
                SearchMode.NONE,
                False,
                "no_images",
            )
        return self._policy.decide(user_text, image_count=image_count, is_reply_to_assistant=is_reply_to_assistant)

    def references_image_entity(self, user_text: str) -> bool:
        """Expose the deterministic no-image admission check to ChatService."""
        return self._policy.references_image_entity(user_text)

    async def extract_visual_evidence(
        self,
        *,
        images: tuple[ImageInput, ...],
        context: SearchExecutionContext,
        reply_image_count: int,
        image_execution_context: ImageResearchExecutionContext | None = None,
    ) -> tuple[VisualEvidenceReport, object]:
        """Expose one existing Qwen extraction for an optional backend route.

        This deliberately exposes no prompt, image bytes, or raw provider
        response outside the extractor's request-local return value.  A caller
        that continues through ``prepare`` must pass this successful result
        back as ``preextracted_visual_evidence`` so the request does not make a
        second Qwen extraction.
        """
        if not images:
            raise ValueError("images must be non-empty for visual evidence extraction.")
        return await self._visual_extractor.extract(
            images=images,
            request_id=context.request_id,
            reply_image_count=reply_image_count,
            execution_context=image_execution_context,
        )

    def assess_visual_signals(
        self, report: VisualEvidenceReport
    ) -> IdentifyingSignalAssessment:
        """Reuse current candidate roles for deterministic strong-identity routing."""
        candidates, _ = self._candidate_generator.generate_with_diagnostics(report)
        return self._hybrid_image_search_router.decide(
            report, candidates
        ).identifying_signals

    async def prepare(
        self, *, user_text: str, images: tuple[ImageInput, ...], context: SearchExecutionContext,
        is_reply_to_assistant: bool = False, locale: str | None = None,
        reply_image_count: int = 0,
        preextracted_visual_evidence: tuple[VisualEvidenceReport, object] | None = None,
        image_execution_context: ImageResearchExecutionContext | None = None,
    ) -> ImageResearchPreparation | None:
        if not images:
            logger.info(
                "Image research skipped request_id=%s image_count=0 "
                "image_research_eligible=false image_research_skip_reason=no_images.",
                context.request_id,
            )
            return None
        if not self._settings.enabled:
            return None
        decision = self._policy.decide(user_text, image_count=len(images), is_reply_to_assistant=is_reply_to_assistant)
        logger.info(
            "Image research decision request_id=%s matched_intent_rule_category=%s "
            "intent=%s search_mode=%s visual_extraction_required=%s "
            "visual_extraction_invoked=false "
            "visual_evidence_status=%s searchable_text_count=%d candidate_count=%d query_count=%d",
            context.request_id,
            decision.reason_code,
            decision.intent.value,
            decision.search_mode.value,
            decision.requires_visual_extraction,
            "not_run",
            0,
            0,
            0,
        )
        if not decision.requires_visual_extraction:
            return ImageResearchPreparation(decision, None, None, None, None, None, None, False, context)
        if self._health_registry is not None:
            await self._health_registry.record_image_research_started()
        logger.info(
            "Image research visual evidence request_id=%s visual_extraction_required=true "
            "visual_extraction_invoked=true visual_evidence_status=pending "
            "searchable_text_count=0 candidate_count=0 query_count=0",
            context.request_id,
        )
        try:
            if preextracted_visual_evidence is None:
                report, extraction_result = await self._visual_extractor.extract(
                    images=images, request_id=context.request_id,
                    reply_image_count=reply_image_count,
                    execution_context=image_execution_context,
                )
            else:
                report, extraction_result = preextracted_visual_evidence
                if not isinstance(report, VisualEvidenceReport):
                    raise TypeError(
                        "preextracted_visual_evidence must contain VisualEvidenceReport."
                    )
        except VisualEvidenceExtractionError as error:
            category = getattr(error, "error_category", "provider_error")
            logger.warning(
                "Image research visual evidence request_id=%s visual_extraction_invoked=true "
                "visual_evidence_status=failed searchable_text_count=0 candidate_count=0 "
                "query_count=0 error_category=%s",
                context.request_id,
                category,
            )
            if self._health_registry is not None:
                health_category = (
                    ErrorCategory.PROVIDER_TIMEOUT
                    if category == "provider_timeout"
                    else ErrorCategory.PROVIDER_SERVER
                    if category == "provider_error"
                    else ErrorCategory.VALIDATION
                )
                await self._health_registry.record_image_research_failure(health_category)
            if isinstance(error, VisualExtractionOutputTruncatedError):
                raise ImageResearchOutputTruncatedError(
                    "Visual evidence output was truncated."
                ) from error
            if isinstance(
                error,
                (
                    VisualExtractionJSONSyntaxInvalidError,
                    VisualExtractionSchemaInvalidError,
                    VisualExtractionDomainValidationError,
                    VisualExtractionReportConstructionError,
                ),
            ):
                raise ImageResearchSchemaInvalidError(
                    "Visual evidence output did not pass strict validation."
                ) from error
            if isinstance(error, VisualExtractionProviderTimeoutError):
                raise ImageResearchProviderTimeoutError(
                    "Visual evidence provider timed out."
                ) from error
            if isinstance(error, VisualExtractionProviderError):
                raise ImageResearchProviderError(
                    "Visual evidence provider failed."
                ) from error
            raise ImageResearchInsufficientError(
                "Unable to reliably extract visual evidence."
            ) from error
        logger.info(
            "Image research visual evidence request_id=%s visual_extraction_invoked=true "
            "visual_evidence_status=%s searchable_text_count=%d candidate_count=%d query_count=%d",
            context.request_id,
            report.status.value,
            len(report.searchable_text_items),
            0,
            0,
        )
        # The zero counts above describe the state immediately after visual
        # extraction, before candidate planning.  Keep this boundary explicit:
        # a non-empty searchable-text set must always reach the generator.
        logger.info(
            "Image research post-visual flow request_id=%s "
            "post_visual_candidate_generation_started=true early_return_reason=none.",
            context.request_id,
        )
        candidates, generation = self._candidate_generator.generate_with_diagnostics(
            report
        )
        fallback_entity_type = _fallback_entity_type(candidates, generation)
        hybrid_decision = self._hybrid_image_search_router.decide(report, candidates)
        logger.info(
            "Image research hybrid route request_id=%s hybrid_router_reached=true "
            "candidate_count=%d reverse_provider_reached=false.",
            context.request_id,
            len(candidates),
        )
        self._hybrid_image_search_router.log_decision(
            hybrid_decision, request_id=context.request_id
        )
        reverse_attempt = self._hybrid_image_search_router.new_attempt()
        reverse_candidates = ()
        reverse_image_evidence = ReverseImageEvidenceBundle()
        reverse_attempted = False
        if hybrid_decision.route is HybridImageSearchRoute.REVERSE_THEN_TEXT:
            logger.info(
                "Image research reverse route request_id=%s hybrid_router_reached=true "
                "reverse_provider_reached=true reverse_search_route_reason=low_identifying_signal.",
                context.request_id,
            )
            reverse_attempted = True
            reverse_execution = await self._hybrid_image_search_router.search_once(
                images=images,
                decision=hybrid_decision,
                attempt=reverse_attempt,
                request_id=context.request_id,
                fallback_reason="low_identifying_signal",
                context=context,
            )
            reverse_candidates = reverse_execution.provisional_candidates
            reverse_image_evidence = reverse_execution.evidence_bundle
            candidates = _merge_reverse_candidates(
                candidates,
                reverse_candidates,
                maximum=self._settings.entity_resolution.max_candidates,
            )
        # A score in the text-first band is not a reason to abandon the
        # request before text search can even be planned.  With no candidate
        # there is no safe text query, so bounded reverse search is the only
        # eligible next stage.  The request-local attempt guard still limits
        # every Discord message to one provider call.
        if (
            not candidates
            and not reverse_attempted
            and not hybrid_decision.identifying_signals.strong_direct_identity
        ):
            logger.info(
                "Image research reverse route request_id=%s hybrid_router_reached=true "
                "reverse_provider_reached=true "
                "reverse_search_route_reason=no_candidate_after_generation.",
                context.request_id,
            )
            reverse_attempted = True
            reverse_execution = await self._hybrid_image_search_router.search_once(
                images=images,
                decision=hybrid_decision,
                attempt=reverse_attempt,
                request_id=context.request_id,
                fallback_reason="no_candidate_after_generation",
                context=context,
            )
            reverse_candidates = reverse_execution.provisional_candidates
            reverse_image_evidence = reverse_execution.evidence_bundle
            candidates = _merge_reverse_candidates(
                candidates,
                reverse_candidates,
                maximum=self._settings.entity_resolution.max_candidates,
            )
        fallback_entity_type = _fallback_entity_type(candidates, generation)
        if (
            (report.status is VisualEvidenceStatus.INSUFFICIENT or not report.searchable_text_items)
            and not reverse_candidates
        ):
            fallback_entity_type = _fallback_entity_type(candidates, generation)
            logger.warning(
                "Image research visual evidence request_id=%s visual_extraction_invoked=true "
                "visual_evidence_status=%s searchable_text_count=%d candidate_count=0 "
                "query_count=0 error_category=insufficient_visual_evidence "
                "early_return_reason=insufficient_visual_evidence fallback_entity_type=%s",
                context.request_id,
                report.status.value,
                len(report.searchable_text_items),
                fallback_entity_type,
            )
            if self._health_registry is not None:
                await self._health_registry.record_image_research_failure(ErrorCategory.VALIDATION, insufficient=True)
            raise ImageResearchInsufficientError(
                "The image lacks reliable searchable visual evidence.",
                fallback_entity_type=fallback_entity_type,
            )
        logger.info(
            "Image research candidate generation request_id=%s "
            "visible_text_candidate_input_count=%d title_like_text_count=%d "
            "generic_ui_text_rejected_count=%d combined_title_candidate_count=%d "
            "alias_group_count=%d candidate_source_type_counts=%s "
            "candidate_role_counts=%s canonical_title_candidate_count=%d "
            "developer_candidate_count=%d "
            "suppressed_auxiliary_candidate_count=%d candidate_generation_reason=%s "
            "candidate_rejection_reason_counts=%s final_candidate_count=%d "
            "speaker_name_candidate_count=%d dialogue_text_rejected_count=%d "
            "title_dialogue_merge_rejected_count=%d",
            context.request_id,
            generation.visible_text_candidate_input_count,
            generation.title_like_text_count,
            generation.generic_ui_text_rejected_count,
            generation.combined_title_candidate_count,
            generation.alias_group_count,
            "|".join(
                f"{source_type}:{count}"
                for source_type, count in generation.candidate_source_type_counts
            ) or "none",
            "|".join(
                f"{role}:{count}"
                for role, count in generation.candidate_role_counts
            ) or "none",
            generation.canonical_title_candidate_count,
            generation.developer_candidate_count,
            generation.suppressed_auxiliary_candidate_count,
            generation.candidate_generation_reason,
            "|".join(
                f"{reason}:{count}"
                for reason, count in generation.candidate_rejection_reason_counts
            ) or "none",
            generation.final_candidate_count,
            generation.speaker_name_candidate_count,
            generation.dialogue_text_rejected_count,
            generation.title_dialogue_merge_rejected_count,
        )
        if not candidates:
            fallback_entity_type = _fallback_entity_type(candidates, generation)
            logger.warning(
                "Image research stopped request_id=%s early_return_reason=no_entity_candidates "
                "fallback_entity_type=%s hybrid_router_reached=true.",
                context.request_id,
                fallback_entity_type,
            )
            if self._health_registry is not None:
                await self._health_registry.record_image_research_failure(ErrorCategory.VALIDATION, insufficient=True)
            raise ImageResearchInsufficientError(
                "No reliable entity candidate can be built from direct image text.",
                fallback_entity_type=fallback_entity_type,
            )
        recent = decision.intent.value in {"current_entity_research", "verification"}
        candidate_plan, query_diagnostics = self._candidate_planner.build_with_diagnostics(
            user_query=user_text, candidates=candidates, recent=recent, locale=locale,
            allow_reverse_image_candidates=bool(reverse_candidates),
        )
        if (
            (not candidate_plan.candidates or not candidate_plan.queries)
            and not reverse_attempted
            and not hybrid_decision.identifying_signals.strong_direct_identity
        ):
            logger.info(
                "Image research reverse route request_id=%s hybrid_router_reached=true "
                "reverse_provider_reached=true "
                "reverse_search_route_reason=no_candidate_queries.",
                context.request_id,
            )
            reverse_attempted = True
            reverse_execution = await self._hybrid_image_search_router.search_once(
                images=images,
                decision=hybrid_decision,
                attempt=reverse_attempt,
                request_id=context.request_id,
                fallback_reason="no_candidate_queries",
                context=context,
            )
            reverse_candidates = reverse_execution.provisional_candidates
            reverse_image_evidence = reverse_execution.evidence_bundle
            candidates = _merge_reverse_candidates(
                candidates,
                reverse_candidates,
                maximum=self._settings.entity_resolution.max_candidates,
            )
            fallback_entity_type = _fallback_entity_type(candidates, generation)
            candidate_plan, query_diagnostics = (
                self._candidate_planner.build_with_diagnostics(
                    user_query=user_text,
                    candidates=candidates,
                    recent=recent,
                    locale=locale,
                    allow_reverse_image_candidates=bool(reverse_candidates),
                )
            )
        if not candidate_plan.candidates or not candidate_plan.queries:
            fallback_entity_type = _fallback_entity_type(candidates, generation)
            logger.warning(
                "Image research stopped request_id=%s early_return_reason=no_candidate_queries "
                "fallback_entity_type=%s hybrid_router_reached=true.",
                context.request_id,
                fallback_entity_type,
            )
            if self._health_registry is not None:
                await self._health_registry.record_image_research_failure(ErrorCategory.VALIDATION, insufficient=True)
            raise ImageResearchInsufficientError(
                "No safe direct-evidence search query is available.",
                fallback_entity_type=fallback_entity_type,
            )
        logger.info(
            "Image research candidate plan request_id=%s visual_extraction_invoked=true "
            "visual_evidence_status=%s searchable_text_count=%d candidate_count=%d query_count=%d "
            "final_candidate_count=%d final_query_count=%d query_anchor_type_counts=%s "
            "query_primary_anchor_role_counts=%s developer_only_query_rejected_count=%d "
            "query_token_count_buckets=%s quoted_query_count=%d "
            "unanchored_query_rejected_count=%d",
            context.request_id,
            report.status.value,
            len(report.searchable_text_items),
            len(candidates),
            len(candidate_plan.queries),
            len(candidates),
            len(candidate_plan.queries),
            "|".join(
                f"{anchor_type}:{count}"
                for anchor_type, count in query_diagnostics.query_anchor_type_counts
            ) or "none",
            "|".join(
                f"{role}:{count}"
                for role, count in query_diagnostics.query_primary_anchor_role_counts
            ) or "none",
            query_diagnostics.developer_only_query_rejected_count,
            "|".join(
                f"{bucket}:{count}"
                for bucket, count in query_diagnostics.query_token_count_buckets
            ) or "none",
            query_diagnostics.quoted_query_count,
            query_diagnostics.unanchored_query_rejected_count,
        )
        search_decision = SearchDecision(
            mode=SearchMode.REQUIRED,
            reason_codes=("image_research_required", decision.reason_code),
            matched_signals=(decision.intent.value,), confidence="high",
            image_clue_extraction_required=False, user_explicitly_requested_search=False,
            image_research_intent=decision.intent,
            generated_at_utc=datetime.now(timezone.utc),
        )
        search_plan = SearchPlan(
            decision=search_decision, queries=candidate_plan.queries,
            requires_multiple_sources=candidate_plan.requires_multiple_sources,
            preferred_source_types=("official", "primary"), allow_direct_answer_on_failure=False,
        )
        seed = ResearchScratchState(
            decision=search_decision, visual_evidence_report=report,
            entity_candidates=candidates, candidate_search_plan=candidate_plan,
            visual_extraction_json=getattr(extraction_result, "text", None),
        )
        try:
            searched = await self._search_orchestrator.run_prepared(
                decision=search_decision, plan=search_plan, context=context,
                user_query=user_text, scratch_seed=seed,
            )
        except (SearchProviderUnavailableError, SearchExecutionFailedError, SearchInsufficientEvidenceError) as error:
            logger.warning(
                "Image research search request_id=%s visual_extraction_invoked=true "
                "visual_evidence_status=%s searchable_text_count=%d candidate_count=%d "
                "query_count=%d error_category=search_failure",
                context.request_id,
                report.status.value,
                len(report.searchable_text_items),
                len(candidates),
                len(candidate_plan.queries),
            )
            if self._health_registry is not None:
                await self._health_registry.record_image_research_failure(ErrorCategory.PROVIDER_CONNECTION)
            raise ImageResearchSearchError(
                "Image entity research could not be verified.",
                fallback_entity_type=fallback_entity_type,
            ) from error
        try:
            page_evidence_bundle = searched.page_evidence_bundle
            has_usable_page_evidence = (
                page_evidence_bundle is not None
                and bool(
                    page_evidence_bundle.sources
                    or page_evidence_bundle.passages
                )
            )
        except (AttributeError, TypeError) as error:
            await self._release_prepared_search_quota(searched)
            logger.exception(
                "Prepared image research result interface failed request_id=%s "
                "stage=image_page_evidence_build error_type=%s.",
                context.request_id, type(error).__name__,
            )
            raise ImageResearchSearchError(
                "Image entity research could not be finalized.",
                fallback_entity_type=fallback_entity_type,
            ) from error
        has_usable_snippet_evidence = bool(
            searched.evidence_bundle is not None
            and searched.evidence_bundle.items
        )
        snippet_only_fallback_used = (
            not has_usable_page_evidence and has_usable_snippet_evidence
        )
        if not has_usable_page_evidence:
            if not has_usable_snippet_evidence:
                await self._release_prepared_search_quota(searched)
                if self._health_registry is not None:
                    await self._health_registry.record_image_research_failure(
                        ErrorCategory.VALIDATION
                    )
                raise ImageResearchSearchError(
                    "Image entity research returned no reliable external evidence.",
                    fallback_entity_type=fallback_entity_type,
                )
            # A failed or unavailable page fetch must not erase bounded,
            # candidate-relevant Brave snippets.  The final Qwen turn receives
            # those snippets as a lower evidence tier and is not allowed to
            # treat them as verified page passages.
            logger.info(
                "Image research using snippet-only fallback request_id=%s "
                "snippet_only_fallback_used=true.",
                context.request_id,
            )
        resolution_candidates = (
            self._candidate_generator.merge_search_cooccurring_title_candidates(
                report, candidates, searched.normalized_evidence
            )
            if has_usable_snippet_evidence
            else candidates
        )
        if resolution_candidates != candidates:
            logger.info(
                "Image research title alias merge request_id=%s "
                "input_candidate_count=%d canonical_candidate_count=%d "
                "alias_group_count=%d.",
                context.request_id,
                len(candidates),
                len(resolution_candidates),
                sum(bool(candidate.aliases) for candidate in resolution_candidates),
            )
            candidates = resolution_candidates
            candidate_plan = replace(candidate_plan, candidates=candidates)
            searched = replace(
                searched,
                scratch=replace(
                    searched.scratch,
                    entity_candidates=candidates,
                    candidate_search_plan=candidate_plan,
                ),
            )
        stage = "image_entity_resolution"
        try:
            resolution = self._entity_resolver.resolve(
                report=report, candidates=candidates, normalized_evidence=searched.normalized_evidence,
                page_bundle=page_evidence_bundle, recent_entity=recent,
                request_id=context.request_id,
                verified_candidate_evidence_pair_count=(
                    searched.verified_candidate_evidence_pair_count
                ),
                reverse_image_evidence=reverse_image_evidence,
            )
        except Exception as error:
            await self._release_prepared_search_quota(searched)
            logger.exception(
                "Prepared image research finalization failed request_id=%s stage=%s error_type=%s.",
                context.request_id, stage, type(error).__name__,
            )
            raise ImageResearchSearchError(
                "Image entity research could not be finalized.",
                fallback_entity_type=fallback_entity_type,
            ) from error
        post_text_search_fallback = self._hybrid_image_search_router.should_run_fallback(
            hybrid_decision, resolution.status
        )
        post_text_search_fallback_reason = (
            "text_search_no_verified_evidence"
            if (
                post_text_search_fallback
                and searched.verified_candidate_evidence_pair_count == 0
            )
            else (
                f"text_search_{resolution.status.value}"
                if post_text_search_fallback
                else "not_applicable"
            )
        )
        logger.info(
            "Hybrid image post-text-search fallback request_id=%s "
            "post_text_search_fallback_evaluated=true "
            "post_text_search_resolution_status=%s "
            "reverse_search_route_reason=%s.",
            context.request_id,
            resolution.status.value,
            post_text_search_fallback_reason,
        )
        if post_text_search_fallback:
            logger.info(
                "Image research reverse route request_id=%s hybrid_router_reached=true "
                "reverse_provider_reached=true reverse_search_route_reason=%s.",
                context.request_id,
                post_text_search_fallback_reason,
            )
            reverse_execution = await self._hybrid_image_search_router.search_once(
                images=images,
                decision=hybrid_decision,
                attempt=reverse_attempt,
                request_id=context.request_id,
                fallback_reason=post_text_search_fallback_reason,
                context=context,
            )
            fallback_reverse_image_evidence = reverse_execution.evidence_bundle
            fallback_candidates = _merge_reverse_candidates(
                candidates,
                reverse_execution.provisional_candidates,
                maximum=self._settings.entity_resolution.max_candidates,
            )
            reverse_resolution_attempted = False
            if fallback_candidates != candidates:
                fallback_plan, _ = self._candidate_planner.build_with_diagnostics(
                    user_query=user_text,
                    candidates=fallback_candidates,
                    recent=recent,
                    locale=locale,
                    allow_reverse_image_candidates=True,
                )
                if fallback_plan.candidates and fallback_plan.queries:
                    fallback_seed = ResearchScratchState(
                        decision=search_decision,
                        visual_evidence_report=report,
                        entity_candidates=fallback_candidates,
                        candidate_search_plan=fallback_plan,
                        visual_extraction_json=getattr(extraction_result, "text", None),
                    )
                    try:
                        fallback_searched = await self._search_orchestrator.run_prepared(
                            decision=search_decision,
                            plan=replace(search_plan, queries=fallback_plan.queries),
                            context=context,
                            user_query=user_text,
                            scratch_seed=fallback_seed,
                            # This is one user request and one existing
                            # reservation.  The bounded fallback must not
                            # reserve a second daily text-search slot.
                            reserve_quota=False,
                        )
                        fallback_page_bundle = fallback_searched.page_evidence_bundle
                        fallback_has_pages = bool(
                            fallback_page_bundle is not None
                            and (
                                fallback_page_bundle.sources
                                or fallback_page_bundle.passages
                            )
                        )
                        fallback_has_snippets = bool(
                            fallback_searched.evidence_bundle is not None
                            and fallback_searched.evidence_bundle.items
                        )
                        fallback_resolution_candidates = (
                            self._candidate_generator
                            .merge_search_cooccurring_title_candidates(
                                report,
                                fallback_candidates,
                                fallback_searched.normalized_evidence,
                            )
                            if fallback_has_snippets
                            else fallback_candidates
                        )
                        if (
                            fallback_has_snippets
                            or fallback_has_pages
                            or fallback_reverse_image_evidence.candidates
                        ):
                            fallback_resolution = self._entity_resolver.resolve(
                                report=report,
                                candidates=fallback_resolution_candidates,
                                normalized_evidence=fallback_searched.normalized_evidence,
                                page_bundle=fallback_page_bundle,
                                recent_entity=recent,
                                request_id=context.request_id,
                                verified_candidate_evidence_pair_count=(
                                    fallback_searched.verified_candidate_evidence_pair_count
                                ),
                                reverse_image_evidence=fallback_reverse_image_evidence,
                            )
                            reverse_resolution_attempted = True
                            if _resolution_rank(fallback_resolution.status) > _resolution_rank(
                                resolution.status
                            ):
                                candidates = fallback_resolution_candidates
                                candidate_plan = replace(
                                    fallback_plan, candidates=candidates
                                )
                                searched = replace(
                                    fallback_searched,
                                    scratch=replace(
                                        fallback_searched.scratch,
                                        entity_candidates=candidates,
                                        candidate_search_plan=candidate_plan,
                                    ),
                                    # ChatService commits/releases only the
                                    # original request reservation.
                                    search_quota_reservation=(
                                        searched.search_quota_reservation
                                    ),
                                )
                                page_evidence_bundle = fallback_page_bundle
                                has_usable_page_evidence = fallback_has_pages
                                has_usable_snippet_evidence = fallback_has_snippets
                                snippet_only_fallback_used = not fallback_has_pages
                                resolution = fallback_resolution
                    except (
                        SearchProviderUnavailableError,
                        SearchExecutionFailedError,
                        SearchInsufficientEvidenceError,
                    ) as error:
                        # Google is only a bounded fallback.  A failed Google
                        # candidate verification must not erase the original
                        # Brave/Resolver outcome or crash the chat request.
                        logger.warning(
                            "Reverse image fallback text verification failed request_id=%s "
                            "error_type=%s.",
                            context.request_id,
                            type(error).__name__,
                        )
            if not reverse_resolution_attempted:
                # Google Web Detection has already been bounded and normalized.
                # A failed or irrelevant Brave revalidation cannot erase a
                # full-match/domain-consensus signal; Resolver still receives
                # the original Brave evidence so a real conflict is ambiguous.
                fallback_resolution = self._entity_resolver.resolve(
                    report=report,
                    candidates=fallback_candidates,
                    normalized_evidence=searched.normalized_evidence,
                    page_bundle=page_evidence_bundle,
                    recent_entity=recent,
                    request_id=context.request_id,
                    verified_candidate_evidence_pair_count=(
                        searched.verified_candidate_evidence_pair_count
                    ),
                    reverse_image_evidence=fallback_reverse_image_evidence,
                )
                if _resolution_rank(fallback_resolution.status) > _resolution_rank(
                    resolution.status
                ):
                    candidates = fallback_candidates
                    candidate_plan = replace(candidate_plan, candidates=candidates)
                    searched = replace(
                        searched,
                        scratch=replace(
                            searched.scratch,
                            entity_candidates=candidates,
                            candidate_search_plan=candidate_plan,
                        ),
                    )
                    fallback_entity_type = _fallback_entity_type(candidates, generation)
                    resolution = fallback_resolution
        if resolution.status is EntityResolutionStatus.INSUFFICIENT:
            logger.warning(
                "Image research resolution request_id=%s visual_extraction_invoked=true "
                "visual_evidence_status=%s searchable_text_count=%d candidate_count=%d "
                "query_count=%d resolution_status=insufficient",
                context.request_id,
                report.status.value,
                len(report.searchable_text_items),
                len(candidates),
                len(candidate_plan.queries),
            )
            if self._health_registry is not None:
                await self._health_registry.record_image_research_failure(
                    ErrorCategory.VALIDATION,
                    insufficient=True,
                )
            await self._release_prepared_search_quota(searched)
            raise ImageResearchInsufficientError(
                "Image entity research has insufficient reliable evidence for resolution.",
                fallback_entity_type=fallback_entity_type,
            )
        stage = "image_consistency_assessment"
        try:
            consistency = self._consistency_evaluator.assess(
                report=report, resolution=resolution, page_bundle=page_evidence_bundle
            )
            stage = "image_final_bundle_build"
            final_bundle = (
                None
                if snippet_only_fallback_used
                else self._final_bundle_builder.build(
                    report=report, resolution=resolution, consistency=consistency,
                    page_bundle=page_evidence_bundle,
                )
            )
        except Exception as error:
            await self._release_prepared_search_quota(searched)
            logger.exception(
                "Prepared image research finalization failed request_id=%s stage=%s error_type=%s.",
                context.request_id, stage, type(error).__name__,
            )
            raise ImageResearchSearchError(
                "Image entity research could not be finalized.",
                fallback_entity_type=fallback_entity_type,
            ) from error
        completed = replace(
            searched.scratch, entity_resolution=resolution,
            visual_web_consistency=consistency, final_image_research_bundle=final_bundle,
        )
        if self._health_registry is not None:
            await self._health_registry.record_image_research_result(
                resolution_status=resolution.status.value,
                consistency_level=consistency.consistency_level.value,
            )
        return ImageResearchPreparation(
            decision, completed, replace(searched, scratch=completed), report, resolution,
            final_bundle, extraction_result, resolution.status.value != "insufficient", context,
        )

    async def _release_prepared_search_quota(
        self, searched: SearchOrchestrationResult
    ) -> None:
        """Release a reservation when image research cannot reach final Qwen."""
        reservation = searched.search_quota_reservation
        if reservation is None:
            return
        try:
            await self._search_orchestrator.release_search_quota(reservation)
        except Exception as error:
            logger.critical(
                "Prepared image search quota release failed error_type=%s.",
                type(error).__name__,
                exc_info=True,
            )


def _merge_reverse_candidates(
    direct_candidates: tuple[EntityCandidate, ...],
    reverse_candidates: tuple[EntityCandidate, ...],
    *,
    maximum: int,
) -> tuple[EntityCandidate, ...]:
    """Keep direct visual candidates first; reverse hints remain provisional."""
    selected: list[EntityCandidate] = []
    seen: set[str] = set()
    for candidate in (*direct_candidates, *reverse_candidates):
        name = candidate.canonical_name
        key = " ".join(name.casefold().split())
        if not key or key in seen:
            continue
        seen.add(key)
        selected.append(candidate)
        if len(selected) >= maximum:
            break
    return tuple(selected)


def _fallback_entity_type(
    candidates: tuple[EntityCandidate, ...],
    generation: CandidateGenerationDiagnostics | None = None,
) -> str:
    """Choose a content-free noun for a user-safe image-research fallback."""
    types = {candidate.candidate_type for candidate in candidates}
    if (
        EntityCandidateType.CHARACTER_NAME in types
        or EntityCandidateType.PERSON_NAME in types
        or (
            generation is not None
            and generation.speaker_name_candidate_count > 0
        )
    ):
        return "character"
    if types & {
        EntityCandidateType.GAME_TITLE,
        EntityCandidateType.WORK_TITLE,
        EntityCandidateType.SOFTWARE_TITLE,
    }:
        return "work"
    if types & {EntityCandidateType.PRODUCT, EntityCandidateType.VERSION}:
        return "product"
    return "unknown"


def _resolution_rank(status: EntityResolutionStatus) -> int:
    return {
        EntityResolutionStatus.INSUFFICIENT: 0,
        EntityResolutionStatus.AMBIGUOUS: 1,
        EntityResolutionStatus.PROBABLE: 2,
        EntityResolutionStatus.CONFIRMED: 3,
        EntityResolutionStatus.REJECTED: 0,
    }[status]
