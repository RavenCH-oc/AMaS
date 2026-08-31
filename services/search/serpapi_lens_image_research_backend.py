"""Bounded SerpApi Lens image-research backends.

These backends do not change the current pipeline.  They only select one
request-local Lens lookup when that route is configured, score the normalized
Lens titles through literal consensus, and fall back to the existing backend in
the explicitly allowed cases.  They never re-enter themselves recursively.
"""

from __future__ import annotations

import logging
import unicodedata
from dataclasses import dataclass, replace
from typing import Protocol

from services.image_input import ImageInput

from .hybrid_image_search_router import IdentifyingSignalAssessment
from .image_research_backend import (
    ImageResearchBackend,
    ImageResearchEvidence,
    ImageResearchRequest,
    ImageResearchResult,
)
from .lens_result_consensus_resolver import (
    LensConsensusResult,
    LensResultConsensusResolver,
)
from .serpapi_lens_request_coordinator import (
    SerpApiLensAttempt,
    SerpApiLensRequestCoordinator,
)
from .visual_evidence_models import VisualEvidenceReport


logger = logging.getLogger(__name__)

SERPAPI_LENS_BACKEND = "serpapi_lens"
HYBRID_LENS_BACKEND = "hybrid_lens"
_LENS_ELIGIBLE_INTENTS = frozenset({
    "external_identification",
    "current_entity_research",
})


@dataclass(frozen=True, slots=True)
class _PublicLensImageSelection:
    """One request-local public image source for the URL-only Lens provider."""

    image: ImageInput | None
    source: str

    @property
    def available(self) -> bool:
        return self.image is not None


class _VisualSignalBackend(ImageResearchBackend, Protocol):
    """Current-backend seam used only to decide whether Lens is eligible."""

    async def extract_visual_evidence(
        self, request: ImageResearchRequest,
    ) -> tuple[VisualEvidenceReport, object]:
        """Return one request-local Qwen visual report."""

    def assess_visual_signals(
        self, report: VisualEvidenceReport,
    ) -> IdentifyingSignalAssessment:
        """Return current role-aware strong-identity signals."""


class SerpApiLensImageResearchBackend:
    """Use Lens for eligible image-identity requests when a public URL exists."""

    provider_name = SERPAPI_LENS_BACKEND

    def __init__(
        self,
        *,
        current_backend: ImageResearchBackend,
        lens_coordinator: SerpApiLensRequestCoordinator,
        consensus_resolver: LensResultConsensusResolver,
    ) -> None:
        self._current_backend = current_backend
        self._lens_coordinator = lens_coordinator
        self._consensus_resolver = consensus_resolver

    async def research(self, request: ImageResearchRequest) -> ImageResearchResult:
        intent = _intent_value(self._current_backend, request)
        if not _is_lens_eligible_intent(intent):
            result = await self._current_backend.research(request)
            _log_backend_used(
                request, self.provider_name, "current_pipeline_non_identification_intent"
            )
            return result
        selection = _select_public_lens_image(request)
        if not selection.available:
            _log_lens_route(
                request,
                configured_backend=self.provider_name,
                effective_backend="current_pipeline",
                fallback_reason="missing_public_image_url",
                public_image_url_source="none",
                serpapi_provider_reached=False,
                serpapi_search_invoked=False,
            )
            result = await self._current_backend.research(request)
            _log_backend_used(
                request,
                configured_backend=self.provider_name,
                final_backend_used="current_pipeline",
                reason="cloud_vision_fallback",
                fallback_reason="missing_public_image_url",
            )
            return result
        if not _lens_provider_available(self._lens_coordinator):
            _log_lens_route(
                request,
                configured_backend=self.provider_name,
                effective_backend="current_pipeline",
                fallback_reason="serpapi_provider_unavailable",
                public_image_url_source=selection.source,
                serpapi_provider_reached=False,
                serpapi_search_invoked=False,
            )
            result = await self._current_backend.research(request)
            _log_backend_used(
                request,
                configured_backend=self.provider_name,
                final_backend_used="current_pipeline",
                reason="cloud_vision_fallback",
                fallback_reason="serpapi_provider_unavailable",
            )
            return result
        visual_evidence, _signals = await _try_visual_signals(
            self._current_backend, request
        )
        report = visual_evidence[0] if visual_evidence is not None else None

        lens = await self._run_lens(
            request,
            report,
            selection,
            intent=intent,
            route_reason="serpapi_lens",
        )
        if lens is None:
            # An unavailable Lens provider is not an identity conclusion.  The
            # existing current backend owns the bounded Cloud Vision fallback.
            return await _continue_current_pipeline(
                self._current_backend, request, visual_evidence
            )
        return lens

    async def _run_lens(
        self,
        request: ImageResearchRequest,
        report: VisualEvidenceReport | None,
        selection: _PublicLensImageSelection,
        *,
        intent: str,
        route_reason: str,
    ) -> ImageResearchResult | None:
        if not _is_lens_eligible_intent(intent) or not selection.available:
            return None
        image = selection.image
        assert image is not None
        _log_lens_route(
            request,
            configured_backend=self.provider_name,
            effective_backend=self.provider_name,
            fallback_reason="none",
            public_image_url_source=selection.source,
            serpapi_provider_reached=True,
            serpapi_search_invoked=False,
        )
        execution = await self._lens_coordinator.search_once(
            image=image,
            attempt=SerpApiLensAttempt(),
            context=request.context,
            route_reason=route_reason,
            language=_language_code(request.locale),
        )
        _log_lens_route(
            request,
            configured_backend=self.provider_name,
            effective_backend=(
                self.provider_name if execution.result.is_successful_response
                else "current_pipeline"
            ),
            fallback_reason=(
                "none" if execution.result.is_successful_response
                else _lens_fallback_reason(execution)
            ),
            public_image_url_source=selection.source,
            serpapi_provider_reached=True,
            serpapi_search_invoked=execution.invoked,
        )
        if not execution.result.is_successful_response:
            _log_backend_used(
                request,
                configured_backend=self.provider_name,
                final_backend_used="current_pipeline",
                reason="lens_unavailable",
                fallback_reason=_lens_fallback_reason(execution),
            )
            return None
        consensus = await self._consensus_resolver.resolve(
            execution.result,
            report,
            request.user_text,
            intent,
            execution_context=request.execution_context,
            image_count=len(request.images),
        )
        _log_consensus(request, consensus, backend=self.provider_name)
        return _result_from_consensus(
            consensus,
            report,
            execution.result,
            provider_name=self.provider_name,
        )


class HybridLensImageResearchBackend(SerpApiLensImageResearchBackend):
    """Use current evidence first for strong/weak signals and Lens when needed."""

    provider_name = HYBRID_LENS_BACKEND

    async def research(self, request: ImageResearchRequest) -> ImageResearchResult:
        intent = _intent_value(self._current_backend, request)
        if not _is_lens_eligible_intent(intent):
            result = await self._current_backend.research(request)
            _log_backend_used(
                request, self.provider_name, "current_pipeline_non_identification_intent"
            )
            return result
        if not _lens_provider_available(self._lens_coordinator):
            result = await self._current_backend.research(request)
            _log_backend_used(request, self.provider_name, "cloud_vision_fallback")
            return result
        visual_evidence, signals = await _try_visual_signals(
            self._current_backend, request
        )
        report = visual_evidence[0] if visual_evidence is not None else None
        if signals is not None and signals.score <= 0:
            lens = await self._run_lens(
                request,
                report,
                _select_public_lens_image(request),
                intent=intent,
                route_reason="low_identifying_signal",
            )
            if lens is not None:
                return lens
            result = await _continue_current_pipeline(
                self._current_backend, request, visual_evidence
            )
            _log_backend_used(request, self.provider_name, "cloud_vision_fallback")
            return result

        current_result: ImageResearchResult | None = None
        current_error: Exception | None = None
        try:
            current_result = await _continue_current_pipeline(
                self._current_backend, request, visual_evidence
            )
        except Exception as error:
            current_error = error
        if current_result is not None and current_result.status in {"confirmed", "probable"}:
            _log_backend_used(request, self.provider_name, "current_pipeline")
            return current_result
        if signals is not None and signals.strong_direct_identity:
            # A clear direct title remains answerable by the current pipeline;
            # an ambiguous web resolver is not a reason to send its image to a
            # second reverse-search provider.
            if current_result is not None:
                _log_backend_used(request, self.provider_name, "current_pipeline_strong_identity")
                return current_result
            assert current_error is not None
            raise current_error

        lens = await self._run_lens(
            request,
            report or (current_result.evidence.visual_report if current_result else None),
            _select_public_lens_image(request),
            intent=intent,
            route_reason="current_pipeline_insufficient",
        )
        if lens is not None:
            reconciled = _make_cloud_vision_conflict_ambiguous(lens, current_result)
            if reconciled is not lens:
                logger.info(
                    "Lens backend routing request_id=%s final_backend_used=%s "
                    "lens_cloud_vision_conflict=true final_status=ambiguous.",
                    request.context.request_id,
                    self.provider_name,
                )
            return reconciled
        if current_result is not None:
            _log_backend_used(request, self.provider_name, "current_pipeline_lens_unavailable")
            return current_result
        assert current_error is not None
        raise current_error


async def _try_visual_signals(
    backend: ImageResearchBackend,
    request: ImageResearchRequest,
) -> tuple[
    tuple[VisualEvidenceReport, object] | None,
    IdentifyingSignalAssessment | None,
]:
    """Use the optional current-backend seam without requiring it of test fakes."""
    extractor = getattr(backend, "extract_visual_evidence", None)
    assessor = getattr(backend, "assess_visual_signals", None)
    if not callable(extractor) or not callable(assessor):
        return None, None
    try:
        visual_evidence = await extractor(request)
        report, _ = visual_evidence
        signals = assessor(report)
    except Exception as error:
        logger.info(
            "Lens visual eligibility is unavailable request_id=%s error_type=%s.",
            request.context.request_id,
            type(error).__name__,
        )
        return None, None
    return visual_evidence, signals


async def _continue_current_pipeline(
    backend: ImageResearchBackend,
    request: ImageResearchRequest,
    visual_evidence: tuple[VisualEvidenceReport, object] | None,
) -> ImageResearchResult:
    """Pass a successful eligibility extraction back to the current backend.

    The optional method is intentionally duck-typed so focused tests and a
    future backend need only implement the stable ``research`` protocol.
    """
    continue_with_visual = getattr(backend, "research_with_visual_evidence", None)
    if visual_evidence is not None and callable(continue_with_visual):
        return await continue_with_visual(request, visual_evidence)
    return await backend.research(request)


def _intent_value(backend: ImageResearchBackend, request: ImageResearchRequest) -> str:
    current_intent = getattr(backend, "image_research_intent", None)
    if callable(current_intent):
        return current_intent(request)
    return "external_identification"


def _is_lens_eligible_intent(intent: str) -> bool:
    return intent in _LENS_ELIGIBLE_INTENTS


def _language_code(locale: str | None) -> str | None:
    if not locale:
        return None
    value = locale.split("-", 1)[0].strip()
    return value if len(value) == 2 and value.isalpha() else None


def _lens_provider_available(coordinator: SerpApiLensRequestCoordinator) -> bool:
    """Keep unavailable Lens from causing an unnecessary Qwen pre-extraction."""
    value = getattr(coordinator, "available", True)
    return value if isinstance(value, bool) else True


def _select_public_lens_image(
    request: ImageResearchRequest,
) -> _PublicLensImageSelection:
    """Select the first merged Discord image with a request-local public URL.

    Reply images appear before current images in the merged tuple.  Selection
    deliberately skips a reply image with no public CDN URL so a later current
    attachment remains usable by the URL-only provider.  The URL itself never
    leaves this helper except as the provider input.
    """
    for index, image in enumerate(request.images):
        if image.source_url is not None:
            return _PublicLensImageSelection(
                image=image,
                source="reply" if index < request.reply_image_count else "current",
            )
    return _PublicLensImageSelection(image=None, source="none")


def _lens_fallback_reason(execution: SerpApiLensExecution) -> str:
    """Map an execution failure to a bounded, non-sensitive route reason."""
    if execution.result.error_category == "quota_exceeded":
        return "serpapi_quota_exceeded"
    category = execution.result.error_category
    if category in {"missing_public_image_url", "unsafe_image_url", "invalid_image_url"}:
        return category
    if category:
        return "serpapi_provider_error"
    return "serpapi_unavailable"


def _log_lens_route(
    request: ImageResearchRequest,
    *,
    configured_backend: str,
    effective_backend: str,
    fallback_reason: str,
    public_image_url_source: str,
    serpapi_provider_reached: bool,
    serpapi_search_invoked: bool,
) -> None:
    """Emit only bounded state flags; never expose the Discord CDN URL."""
    logger.info(
        "SerpApi Lens route request_id=%s configured_image_research_backend=%s "
        "effective_image_research_backend=%s backend_fallback_applied=%s "
        "backend_fallback_reason=%s public_image_url_available=%s "
        "public_image_url_source=%s serpapi_provider_reached=%s "
        "serpapi_search_invoked=%s.",
        request.context.request_id,
        configured_backend,
        effective_backend,
        fallback_reason != "none",
        fallback_reason,
        public_image_url_source != "none",
        public_image_url_source,
        serpapi_provider_reached,
        serpapi_search_invoked,
    )


def _result_from_consensus(
    consensus: LensConsensusResult,
    report: VisualEvidenceReport | None,
    lens_result: object,
    *,
    provider_name: str,
) -> ImageResearchResult:
    return ImageResearchResult(
        status=consensus.status,
        entity_name=consensus.entity_name,
        entity_type=consensus.entity_type,
        aliases=consensus.aliases,
        confidence=consensus.confidence_score,
        evidence=ImageResearchEvidence(report, None, lens_result),
        citations=(),
        answer_basis=consensus.result_basis,
        provider_name=provider_name,
        preparation=None,
        direct_response_text=_safe_user_response(consensus),
        work_name=consensus.work_name,
        supporting_result_positions=consensus.supporting_result_positions,
        supporting_domains=consensus.supporting_domains,
    )


def _make_cloud_vision_conflict_ambiguous(
    lens_result: ImageResearchResult,
    current_result: ImageResearchResult | None,
) -> ImageResearchResult:
    """Fail closed if prior Cloud Vision and Lens name different entities.

    Only a non-final Cloud Vision result can reach this branch.  A matching
    name is compatible evidence; distinct literal candidates are a conflict,
    so neither reverse-image provider is allowed to win by itself.
    """
    if (
        current_result is None
        or current_result.answer_basis not in {
            "reverse_image_evidence", "combined"
        }
        or current_result.entity_name is None
        or lens_result.entity_name is None
        or _same_entity_name(current_result.entity_name, lens_result.entity_name)
    ):
        return lens_result
    return replace(
        lens_result,
        status="ambiguous",
        direct_response_text=(
            "反向圖片搜尋找到幾個可能候選，但目前無法可靠確認圖片中角色的身分。"
        ),
    )


def _same_entity_name(first: str, second: str) -> bool:
    def compact(value: str) -> str:
        normalized = unicodedata.normalize("NFKC", value).casefold()
        return "".join(
            character for character in normalized if character.isalnum()
        )

    return bool(compact(first)) and compact(first) == compact(second)


def _safe_user_response(consensus: LensConsensusResult) -> str:
    """Use only consensus status and names; Lens never becomes confirmation."""
    if consensus.status == "probable" and consensus.entity_name is not None:
        if consensus.entity_type == "character" and consensus.work_name:
            return f"這應該是《{consensus.work_name}》的角色「{consensus.entity_name}」。"
        return f"這應該是「{consensus.entity_name}」。"
    if consensus.status == "ambiguous":
        return "我找到幾個相近的結果，但目前還不能確定是哪個角色。"
    return "這張圖目前查不到足夠可靠的結果。"


def _log_consensus(
    request: ImageResearchRequest,
    consensus: LensConsensusResult,
    *,
    backend: str,
) -> None:
    logger.info(
        "Lens consensus request_id=%s final_backend_used=%s lens_consensus_status=%s "
        "raw_candidate_count=%d validated_candidate_count=%d winner_support_count=%d "
        "winner_domain_count=%d winner_position_bucket_counts=%s "
        "runner_up_score_ratio=%s consensus_conflict_detected=%s "
        "lens_result_used_in_final_answer=%s.",
        request.context.request_id,
        backend,
        consensus.status,
        consensus.raw_candidate_count,
        consensus.validated_candidate_count,
        consensus.winner_support_count,
        consensus.winner_domain_count,
        "|".join(f"{name}:{count}" for name, count in consensus.winner_position_bucket_counts)
        or "none",
        consensus.runner_up_score_ratio,
        consensus.consensus_conflict_detected,
        consensus.status == "probable",
    )


def _log_backend_used(
    request: ImageResearchRequest,
    backend: str | None = None,
    reason: str = "unspecified",
    *,
    configured_backend: str | None = None,
    final_backend_used: str | None = None,
    fallback_reason: str = "none",
) -> None:
    """Log the backend that actually returned the result, not just the request."""
    requested = configured_backend or backend or "current_pipeline"
    actual = final_backend_used or backend or "current_pipeline"
    logger.info(
        "Lens backend routing request_id=%s requested_backend=%s effective_backend=%s "
        "final_backend_used=%s backend_fallback_applied=%s "
        "backend_fallback_reason=%s route_reason=%s.",
        request.context.request_id,
        requested,
        actual,
        actual,
        fallback_reason != "none",
        fallback_reason,
        reason,
    )
