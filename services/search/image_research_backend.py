"""Stable image-research backend boundary.

The current pipeline remains Qwen visual evidence -> optional reverse-image
evidence -> Brave -> resolver.  This module only packages that pipeline behind
one request/result interface so a future backend can be selected without
teaching ``ChatService`` about its internal components.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

from services.config_loader import ImageResearchSettings
from services.image_input import ImageInput
from services.usage.rate_limiter import RateLimiter

from .entity_models import EntityCandidate, EntityResolutionResult, FinalImageResearchBundle
from .image_research_orchestrator import (
    ImageResearchInsufficientError,
    ImageResearchOrchestrator,
    ImageResearchOutputTruncatedError,
    ImageResearchPreparation,
    ImageResearchProviderError,
    ImageResearchProviderTimeoutError,
    ImageResearchSchemaInvalidError,
    ImageResearchSearchError,
)
from .image_research_usage import ImageResearchExecutionContext
from .models import SearchExecutionContext, SearchMode
from .page_models import PageEvidenceSource
from .visual_evidence_models import VisualEvidenceReport


logger = logging.getLogger(__name__)

CURRENT_PIPELINE_BACKEND = "current_pipeline"
_RESERVED_BACKENDS = frozenset({
    CURRENT_PIPELINE_BACKEND,
    "serpapi_lens",
    "hybrid_lens",
    "gemini_grounded",
    "hybrid",
})


class ImageResearchSearchQuotaError(RuntimeError):
    """The request was denied before the backend started external research."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class ImageResearchRequest:
    """All request-scoped inputs needed by an image-research backend."""

    user_text: str
    images: tuple[ImageInput, ...]
    context: SearchExecutionContext
    is_reply_to_assistant: bool
    reply_image_count: int
    locale: str | None = None
    execution_context: ImageResearchExecutionContext | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.user_text, str) or not self.user_text.strip():
            raise ValueError("user_text must be non-blank.")
        if not isinstance(self.images, tuple) or not all(
            isinstance(image, ImageInput) for image in self.images
        ):
            raise TypeError("images must be a tuple of ImageInput values.")
        if not isinstance(self.context, SearchExecutionContext):
            raise TypeError("context must be SearchExecutionContext.")
        if type(self.is_reply_to_assistant) is not bool:
            raise TypeError("is_reply_to_assistant must be a boolean.")
        if type(self.reply_image_count) is not int or self.reply_image_count < 0:
            raise ValueError("reply_image_count must be a non-negative integer.")
        if self.locale is not None and (not isinstance(self.locale, str) or not self.locale.strip()):
            raise ValueError("locale must be a non-blank string when provided.")
        if self.execution_context is None:
            object.__setattr__(
                self,
                "execution_context",
                ImageResearchExecutionContext(
                    parent_request_id=self.context.request_id,
                    guild_id=self.context.guild_id,
                    channel_id=self.context.channel_id,
                    user_id=self.context.user_id,
                    started_at_utc=self.context.started_at_utc,
                ),
            )
        elif not isinstance(self.execution_context, ImageResearchExecutionContext):
            raise TypeError("execution_context must be ImageResearchExecutionContext or None.")
        elif (
            self.execution_context.parent_request_id != self.context.request_id
            or self.execution_context.guild_id != self.context.guild_id
            or self.execution_context.channel_id != self.context.channel_id
            or self.execution_context.user_id != self.context.user_id
            or self.execution_context.started_at_utc != self.context.started_at_utc
        ):
            raise ValueError("execution_context must match the request context.")


@dataclass(frozen=True, slots=True)
class ImageResearchEvidence:
    """Bounded request-local evidence handles; no raw image data is copied here."""

    visual_report: VisualEvidenceReport | None
    final_bundle: FinalImageResearchBundle | None
    search_result: object | None


@dataclass(frozen=True, slots=True)
class ImageResearchResult:
    """Backend-neutral outcome consumed by ``ChatService``.

    ``preparation`` is a compatibility payload for the existing final-answer
    path.  New backends can provide an equivalent preparation only while that
    legacy presentation path remains in use; ChatService itself never reaches
    into the current backend's extractor, search, or resolver objects.
    """

    status: str
    entity_name: str | None
    entity_type: str | None
    aliases: tuple[str, ...]
    confidence: float | None
    evidence: ImageResearchEvidence
    citations: tuple[PageEvidenceSource, ...]
    answer_basis: str
    provider_name: str
    preparation: ImageResearchPreparation | None
    direct_response_text: str | None = None
    work_name: str | None = None
    supporting_result_positions: tuple[int, ...] = ()
    supporting_domains: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.status, str) or not self.status:
            raise ValueError("status must be non-blank.")
        if self.entity_name is not None and (not isinstance(self.entity_name, str) or not self.entity_name.strip()):
            raise ValueError("entity_name must be non-blank when provided.")
        if self.entity_type is not None and (not isinstance(self.entity_type, str) or not self.entity_type.strip()):
            raise ValueError("entity_type must be non-blank when provided.")
        if not isinstance(self.aliases, tuple) or not all(
            isinstance(alias, str) and alias.strip() for alias in self.aliases
        ):
            raise TypeError("aliases must be a tuple of non-blank strings.")
        if self.confidence is not None and (
            type(self.confidence) not in (int, float) or not 0 <= float(self.confidence) <= 1
        ):
            raise ValueError("confidence must be from 0 through 1 when provided.")
        if not isinstance(self.evidence, ImageResearchEvidence):
            raise TypeError("evidence must be ImageResearchEvidence.")
        if not isinstance(self.citations, tuple) or not all(
            isinstance(source, PageEvidenceSource) for source in self.citations
        ):
            raise TypeError("citations must be a tuple of PageEvidenceSource values.")
        if not isinstance(self.answer_basis, str) or not self.answer_basis:
            raise ValueError("answer_basis must be non-blank.")
        if not isinstance(self.provider_name, str) or not self.provider_name:
            raise ValueError("provider_name must be non-blank.")
        if self.preparation is not None and not isinstance(
            self.preparation, ImageResearchPreparation
        ):
            raise TypeError("preparation must be ImageResearchPreparation or None.")
        if self.direct_response_text is not None and (
            not isinstance(self.direct_response_text, str)
            or not self.direct_response_text.strip()
            or len(self.direct_response_text) > 2_000
        ):
            raise ValueError("direct_response_text must be bounded non-blank text or None.")
        if self.work_name is not None and (
            not isinstance(self.work_name, str) or not self.work_name.strip()
        ):
            raise ValueError("work_name must be non-blank when provided.")
        if not isinstance(self.supporting_result_positions, tuple) or not all(
            type(position) is int and position > 0
            for position in self.supporting_result_positions
        ):
            raise TypeError(
                "supporting_result_positions must contain positive integer values."
            )
        if not isinstance(self.supporting_domains, tuple) or not all(
            isinstance(domain, str) and domain.strip()
            for domain in self.supporting_domains
        ):
            raise TypeError("supporting_domains must contain non-blank string values.")

    @property
    def decision(self):
        return self._preparation_required().decision

    @property
    def scratch(self):
        return self._preparation_required().scratch

    @property
    def search_result(self):
        return (
            self._preparation_required().search_result
            if self.preparation is not None else self.evidence.search_result
        )

    @property
    def visual_report(self):
        return self._preparation_required().visual_report

    @property
    def resolution(self):
        return self._preparation_required().resolution

    @property
    def final_bundle(self):
        return self._preparation_required().final_bundle

    @property
    def requires_final_qwen(self) -> bool:
        return (
            self.preparation.requires_final_qwen
            if self.preparation is not None else False
        )

    @property
    def execution_context(self):
        return self._preparation_required().execution_context

    def _preparation_required(self) -> ImageResearchPreparation:
        if self.preparation is None:
            raise RuntimeError("This image-research result has no presentation payload.")
        return self.preparation


class ImageResearchBackend(Protocol):
    """A switchable, async image-research backend."""

    async def research(self, request: ImageResearchRequest) -> ImageResearchResult:
        """Run one request and return its backend-neutral result."""


class CurrentImageResearchBackend:
    """Thin adapter that preserves the existing Phase 17D/17E pipeline."""

    provider_name = CURRENT_PIPELINE_BACKEND

    def __init__(
        self,
        pipeline: ImageResearchOrchestrator,
        *,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._rate_limiter = rate_limiter

    async def research(self, request: ImageResearchRequest) -> ImageResearchResult:
        return await self._research(request)

    async def research_with_visual_evidence(
        self,
        request: ImageResearchRequest,
        visual_evidence: tuple[VisualEvidenceReport, object],
    ) -> ImageResearchResult:
        """Continue current research from a request-local Qwen extraction.

        Lens routing uses this to inspect visual signals without charging a
        second visual-evidence extraction if it safely falls back to the
        current pipeline.
        """
        return await self._research(
            request, preextracted_visual_evidence=visual_evidence
        )

    async def _research(
        self,
        request: ImageResearchRequest,
        *,
        preextracted_visual_evidence: tuple[VisualEvidenceReport, object] | None = None,
    ) -> ImageResearchResult:
        decision = self._pipeline.decide(
            request.user_text,
            image_count=len(request.images),
            is_reply_to_assistant=request.is_reply_to_assistant,
        )
        logger.info(
            "Image research backend policy input request_id=%s backend=%s "
            "has_images=%s image_count=%d matched_intent_rule_category=%s "
            "intent=%s search_mode=%s visual_extraction_required=%s "
            "visual_extraction_invoked=false visual_evidence_status=not_run "
            "searchable_text_count=0 candidate_count=0 query_count=0.",
            request.context.request_id,
            self.provider_name,
            bool(request.images),
            len(request.images),
            getattr(decision, "reason_code", "current_pipeline"),
            decision.intent.value,
            decision.search_mode.value,
            getattr(decision, "requires_visual_extraction", False),
        )
        if self._rate_limiter is not None and decision.search_mode is SearchMode.REQUIRED:
            rate_decision = await self._rate_limiter.check_and_record_search(
                request.context.user_id
            )
            if not rate_decision.allowed:
                raise ImageResearchSearchQuotaError(
                    rate_decision.reason or "search_rate_limited"
                )
        preparation = await self._pipeline.prepare(
            user_text=request.user_text,
            images=request.images,
            context=request.context,
            is_reply_to_assistant=request.is_reply_to_assistant,
            locale=request.locale,
            reply_image_count=request.reply_image_count,
            preextracted_visual_evidence=preextracted_visual_evidence,
            image_execution_context=request.execution_context,
        )
        return _result_from_preparation(preparation, self.provider_name)

    async def extract_visual_evidence(
        self, request: ImageResearchRequest,
    ) -> tuple[VisualEvidenceReport, object]:
        """Provide one Qwen visual report for a Lens eligibility decision."""
        return await self._pipeline.extract_visual_evidence(
            images=request.images,
            context=request.context,
            reply_image_count=request.reply_image_count,
            image_execution_context=request.execution_context,
        )

    def assess_visual_signals(self, report: VisualEvidenceReport):
        """Delegate role-aware signal scoring to the current pipeline."""
        return self._pipeline.assess_visual_signals(report)

    def image_research_intent(self, request: ImageResearchRequest) -> str:
        """Expose the current policy result without leaking pipeline internals."""
        return self._pipeline.decide(
            request.user_text,
            image_count=len(request.images),
            is_reply_to_assistant=request.is_reply_to_assistant,
        ).intent.value


class ImageResearchBackendRouter:
    """Select an installed backend, falling back safely to the current pipeline."""

    def __init__(
        self,
        settings: ImageResearchSettings,
        *,
        current_backend: ImageResearchBackend,
        serpapi_lens_backend: ImageResearchBackend | None = None,
        hybrid_lens_backend: ImageResearchBackend | None = None,
    ) -> None:
        self._current_backend = current_backend
        self._configured_backend = settings.backend
        self._backend_fallback_reason: str | None = None
        configured = self._configured_backend
        if configured not in _RESERVED_BACKENDS:
            # Config parsing rejects this branch, but retain a fail-closed
            # runtime guard for independently constructed settings in tests.
            logger.warning(
                "Image research backend is unknown configured_backend=%s "
                "selected_backend=%s.",
                configured,
                CURRENT_PIPELINE_BACKEND,
            )
            self._selected_backend_name = CURRENT_PIPELINE_BACKEND
            self._selected_backend = current_backend
            self._backend_fallback_reason = "unknown_backend"
        elif configured == CURRENT_PIPELINE_BACKEND:
            self._selected_backend_name = CURRENT_PIPELINE_BACKEND
            self._selected_backend = current_backend
        elif configured == "serpapi_lens" and serpapi_lens_backend is not None:
            self._selected_backend_name = "serpapi_lens"
            self._selected_backend = serpapi_lens_backend
        elif configured == "hybrid_lens" and hybrid_lens_backend is not None:
            self._selected_backend_name = "hybrid_lens"
            self._selected_backend = hybrid_lens_backend
        else:
            logger.warning(
                "Image research backend is not installed configured_backend=%s "
                "selected_backend=%s.",
                configured,
                CURRENT_PIPELINE_BACKEND,
            )
            self._selected_backend_name = CURRENT_PIPELINE_BACKEND
            self._selected_backend = current_backend
            self._backend_fallback_reason = "backend_not_installed"

    @property
    def configured_backend(self) -> str:
        """Return the validated backend name requested by configuration."""
        return self._configured_backend

    @property
    def selected_backend_name(self) -> str:
        return self._selected_backend_name

    @property
    def backend_fallback_applied(self) -> bool:
        """Whether backend selection fell back before any request ran."""
        return self._backend_fallback_reason is not None

    @property
    def backend_fallback_reason(self) -> str:
        """Expose a bounded diagnostic reason without configuration contents."""
        return self._backend_fallback_reason or "none"

    async def research(self, request: ImageResearchRequest) -> ImageResearchResult:
        logger.info(
            "Image research backend selection request_id=%s "
            "configured_image_research_backend=%s "
            "effective_image_research_backend=%s "
            "backend_fallback_applied=%s backend_fallback_reason=%s.",
            request.context.request_id,
            self._configured_backend,
            self._selected_backend_name,
            self.backend_fallback_applied,
            self.backend_fallback_reason,
        )
        return await self._selected_backend.research(request)


def _result_from_preparation(
    preparation: ImageResearchPreparation | None,
    provider_name: str,
) -> ImageResearchResult:
    if preparation is None:
        return ImageResearchResult(
            status="not_applicable",
            entity_name=None,
            entity_type=None,
            aliases=(),
            confidence=None,
            evidence=ImageResearchEvidence(None, None, None),
            citations=(),
            answer_basis="none",
            provider_name=provider_name,
            preparation=None,
        )
    candidate = _primary_candidate(preparation.resolution)
    page_bundle = getattr(preparation.search_result, "page_evidence_bundle", None)
    citations = tuple(page_bundle.sources) if page_bundle is not None else ()
    return ImageResearchResult(
        status=(
            preparation.resolution.status.value
            if preparation.resolution is not None else "not_applicable"
        ),
        entity_name=(candidate.canonical_name if candidate is not None else None),
        entity_type=(candidate.candidate_type.value if candidate is not None else None),
        aliases=(candidate.aliases if candidate is not None else ()),
        confidence=(
            float(preparation.resolution.confidence)
            if preparation.resolution is not None else None
        ),
        evidence=ImageResearchEvidence(
            preparation.visual_report,
            preparation.final_bundle,
            preparation.search_result,
        ),
        citations=citations,
        answer_basis=_answer_basis(preparation),
        provider_name=provider_name,
        preparation=preparation,
    )


def _primary_candidate(
    resolution: EntityResolutionResult | None,
) -> EntityCandidate | None:
    if resolution is None:
        return None
    if resolution.confirmed_candidate is not None:
        return resolution.confirmed_candidate
    if resolution.ranked_candidates:
        return resolution.ranked_candidates[0].candidate
    return None


def _answer_basis(
    preparation: ImageResearchPreparation,
) -> str:
    resolution = preparation.resolution
    if resolution is None:
        return "none"
    # Preserve the resolver's evidence provenance.  ``brave_evidence`` is
    # the resolver's legacy name for validated Brave/page evidence; the
    # backend contract exposes the stable public name ``page_evidence``.
    return {
        "reverse_image_evidence": "reverse_image_evidence",
        "brave_evidence": "page_evidence",
        "page_evidence": "page_evidence",
        "combined": "combined",
        "none": "none",
    }[resolution.final_resolution_basis]
