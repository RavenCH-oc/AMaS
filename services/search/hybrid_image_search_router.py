"""Deterministic text/reverse-image routing for Phase 17E-A.

Reverse-image results are deliberately only provisional candidate hints.  They
must still go through the existing text search and entity-resolution path
before a final answer may rely on them.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from collections import Counter
from dataclasses import dataclass
from enum import Enum

from services.config_loader import ReverseImageSearchSettings
from services.image_input import ImageInput

from .entity_models import EntityCandidate, EntityCandidateType, EntityResolutionStatus
from .external_http_attempt import (
    ExternalHttpAttempt,
    ExternalProviderCallAttemptedError,
)
from .reverse_image_search_provider import (
    ReverseImageSearchAvailability,
    ReverseImageSearchProvider,
    ReverseImageSearchResponse,
    UnavailableReverseImageSearchProvider,
    VisuallySimilarResult,
)
from .models import SearchExecutionContext
from .reverse_image_evidence import (
    ReverseImageEvidenceBundle,
    build_reverse_image_evidence,
)
from .search_usage import (
    ReverseImageSearchQuotaExceededError,
    SearchUsageAccountingService,
)
from .visual_evidence_models import VisualEvidenceReport


logger = logging.getLogger(__name__)


class HybridImageSearchRoute(str, Enum):
    TEXT_SEARCH = "text_search"
    TEXT_THEN_REVERSE_FALLBACK = "text_then_reverse_fallback"
    REVERSE_THEN_TEXT = "reverse_then_text"


@dataclass(frozen=True, slots=True)
class IdentifyingSignalAssessment:
    score: int
    score_bucket: str
    clear_identity_count: int
    weak_character_name_count: int
    brand_or_studio_count: int
    logo_or_event_count: int
    generic_text_only: bool
    generic_visual_only: bool
    no_searchable_text: bool
    strong_direct_identity: bool


@dataclass(frozen=True, slots=True)
class HybridImageSearchDecision:
    route: HybridImageSearchRoute
    identifying_signals: IdentifyingSignalAssessment
    reverse_image_search_required: bool
    fallback_on_ambiguous_or_insufficient: bool


@dataclass(frozen=True, slots=True)
class ReverseImageSearchExecution:
    response: ReverseImageSearchResponse
    provisional_candidates: tuple[EntityCandidate, ...]
    evidence_bundle: ReverseImageEvidenceBundle
    invoked: bool
    fallback_reason: str


class ReverseImageSearchAttempt:
    """A request-local one-shot guard; never shared across Discord messages."""

    def __init__(self) -> None:
        self._invoked = False
        self._lock = asyncio.Lock()

    async def claim(self) -> bool:
        async with self._lock:
            if self._invoked:
                return False
            self._invoked = True
            return True


_CLEAR_IDENTITY_TYPES = frozenset({
    EntityCandidateType.PRODUCT,
    EntityCandidateType.GAME_TITLE,
    EntityCandidateType.WORK_TITLE,
    EntityCandidateType.CHARACTER_NAME,
    EntityCandidateType.PERSON_NAME,
    EntityCandidateType.SOFTWARE_TITLE,
    EntityCandidateType.SOFTWARE,
    EntityCandidateType.VERSION,
})
_GENERIC_TEXT = frozenset({
    "start", "start game", "settings", "notice", "server", "back", "asia",
    "subscribe", "like", "follow", "caption", "subtitle",
    "\u958b\u59cb\u904a\u6232", "\u8a2d\u5b9a", "\u516c\u544a", "\u4f3a\u670d\u5668", "\u8fd4\u56de", "\u4e9e\u6d32",
})


def assess_identifying_signals(
    report: VisualEvidenceReport,
    candidates: tuple[EntityCandidate, ...],
) -> IdentifyingSignalAssessment:
    """Score only bounded visual signals; this is never a model judgement."""
    if not isinstance(report, VisualEvidenceReport):
        raise TypeError("report must be VisualEvidenceReport.")
    if not isinstance(candidates, tuple) or not all(
        isinstance(candidate, EntityCandidate) for candidate in candidates
    ):
        raise TypeError("candidates must contain EntityCandidate values.")

    clear_identity_count = sum(
        1
        for candidate in candidates
        if (
            candidate.direct_text_support
            and candidate.candidate_type in _CLEAR_IDENTITY_TYPES
            and not (
                candidate.candidate_type
                in {
                    EntityCandidateType.CHARACTER_NAME,
                    EntityCandidateType.PERSON_NAME,
                }
                and candidate.initial_score < 0.70
            )
        )
    )
    weak_character_name_count = sum(
        1
        for candidate in candidates
        if candidate.direct_text_support
        and candidate.candidate_type
        in {
            EntityCandidateType.CHARACTER_NAME,
            EntityCandidateType.PERSON_NAME,
        }
        and candidate.initial_score < 0.70
    )
    brand_or_studio_count = sum(
        1 for candidate in candidates
        if candidate.direct_text_support
        and candidate.candidate_type is EntityCandidateType.ORGANIZATION
    )
    if report.visible_brand_candidates:
        brand_or_studio_count = max(brand_or_studio_count, 1)
    logo_or_event_count = sum(
        1 for clue in report.object_clues
        if any(term in clue.category.casefold() for term in ("logo", "event", "official"))
    )
    searchable = tuple(report.searchable_text_items)
    normalized_searchable = tuple(_normalized(item.normalized_text) for item in searchable)
    generic_text_only = bool(searchable) and all(
        value in _GENERIC_TEXT for value in normalized_searchable
    )
    no_searchable_text = not searchable
    generic_visual_only = (
        no_searchable_text
        and bool(report.object_clues or report.distinctive_features)
    )
    if no_searchable_text:
        # A visual-only image still has a weak identifying signal.  A fully
        # empty report is lower confidence and remains the -2 case.
        score = -1 if generic_visual_only else -2
    elif generic_text_only:
        score = 0
    else:
        score = (
            (3 if clear_identity_count else 0)
            + (1 if weak_character_name_count else 0)
            + (2 if brand_or_studio_count else 0)
            + (2 if logo_or_event_count else 0)
        )
        if score == 0 and generic_visual_only:
            score = -1
    return IdentifyingSignalAssessment(
        score=score,
        score_bucket=_score_bucket(score),
        clear_identity_count=clear_identity_count,
        weak_character_name_count=weak_character_name_count,
        brand_or_studio_count=brand_or_studio_count,
        logo_or_event_count=logo_or_event_count,
        generic_text_only=generic_text_only,
        generic_visual_only=generic_visual_only,
        no_searchable_text=no_searchable_text,
        strong_direct_identity=clear_identity_count > 0,
    )


def identifying_signal_score(
    report: VisualEvidenceReport,
    candidates: tuple[EntityCandidate, ...],
) -> int:
    """Return the documented scalar score used by the hybrid routing table."""
    return assess_identifying_signals(report, candidates).score


class HybridImageSearchRouter:
    """Route one image request without treating visual similarity as evidence."""

    def __init__(
        self,
        settings: ReverseImageSearchSettings,
        provider: ReverseImageSearchProvider | None = None,
        usage_accounting: SearchUsageAccountingService | None = None,
    ) -> None:
        if not isinstance(settings, ReverseImageSearchSettings):
            raise TypeError("settings must be ReverseImageSearchSettings.")
        self._settings = settings
        self._provider = provider or UnavailableReverseImageSearchProvider()
        self._usage_accounting = usage_accounting

    def decide(
        self, report: VisualEvidenceReport, candidates: tuple[EntityCandidate, ...]
    ) -> HybridImageSearchDecision:
        signals = assess_identifying_signals(report, candidates)
        if signals.score >= 4:
            return HybridImageSearchDecision(
                route=HybridImageSearchRoute.TEXT_SEARCH,
                identifying_signals=signals,
                reverse_image_search_required=False,
                fallback_on_ambiguous_or_insufficient=False,
            )
        if signals.score >= 1:
            return HybridImageSearchDecision(
                route=HybridImageSearchRoute.TEXT_THEN_REVERSE_FALLBACK,
                identifying_signals=signals,
                reverse_image_search_required=False,
                fallback_on_ambiguous_or_insufficient=True,
            )
        return HybridImageSearchDecision(
            route=HybridImageSearchRoute.REVERSE_THEN_TEXT,
            identifying_signals=signals,
            reverse_image_search_required=True,
            fallback_on_ambiguous_or_insufficient=False,
        )

    def should_run_fallback(
        self,
        decision: HybridImageSearchDecision,
        resolution_status: EntityResolutionStatus | None,
        *,
        text_search_failed: bool = False,
    ) -> bool:
        if decision.route is not HybridImageSearchRoute.TEXT_THEN_REVERSE_FALLBACK:
            return False
        if decision.identifying_signals.strong_direct_identity:
            return False
        if text_search_failed:
            return self._settings.fallback_on_insufficient_text_search
        return resolution_status in {
            EntityResolutionStatus.AMBIGUOUS,
            EntityResolutionStatus.INSUFFICIENT,
        }

    def new_attempt(self) -> ReverseImageSearchAttempt:
        return ReverseImageSearchAttempt()

    async def search_once(
        self,
        *,
        images: tuple[ImageInput, ...],
        decision: HybridImageSearchDecision,
        attempt: ReverseImageSearchAttempt,
        request_id: str,
        fallback_reason: str,
        context: SearchExecutionContext | None = None,
    ) -> ReverseImageSearchExecution:
        """Search only the first validated image and never retry in this phase."""
        if not images:
            return self._execution_unavailable(
                request_id=request_id,
                score_bucket=decision.identifying_signals.score_bucket,
                reason="no_images",
                reverse_required=decision.reverse_image_search_required,
            )
        if not await attempt.claim():
            return self._execution_unavailable(
                request_id=request_id,
                score_bucket=decision.identifying_signals.score_bucket,
                reason="already_invoked",
                reverse_required=decision.reverse_image_search_required,
            )
        if not self._settings.enabled:
            return self._execution_unavailable(
                request_id=request_id,
                score_bucket=decision.identifying_signals.score_bucket,
                reason="disabled",
                reverse_required=decision.reverse_image_search_required,
            )
        # Availability is a local admission state.  Do not call an
        # unavailable provider merely to classify a reason: no external HTTP
        # operation was attempted, so no usage event or quota hold is needed.
        if not self._provider.available:
            return self._execution_unavailable(
                request_id=request_id,
                score_bucket=decision.identifying_signals.score_bucket,
                reason="provider_unavailable",
                reverse_required=decision.reverse_image_search_required,
            )
        reservation = None
        quota_decision = "not_configured"
        if self._usage_accounting is not None:
            if context is None:
                raise ValueError("context is required when reverse image search quota is configured.")
            try:
                reservation = await self._usage_accounting.reserve_reverse_image_search(
                    context, self._settings, ttl_seconds=120.0
                )
                quota_decision = "reserved"
            except ReverseImageSearchQuotaExceededError as error:
                return self._execution_unavailable(
                    request_id=request_id,
                    score_bucket=decision.identifying_signals.score_bucket,
                    reason=error.reason,
                    quota_decision=error.reason,
                    reverse_required=decision.reverse_image_search_required,
                )
        image = images[0]
        try:
            response = await self._provider.search(
                image.data, image.media_type, self._settings.max_results
            )
        except ExternalProviderCallAttemptedError as error:
            attempts = error.http_attempts
            response = ReverseImageSearchResponse.unavailable(
                provider_name=getattr(self._provider, "provider_name", "google_cloud_vision"),
                reason="provider_error",
                error_category=error.error_category,
                http_attempted=True,
                http_attempts=attempts,
            )
            await self._settle_reverse_http_attempts(
                context=context,
                reservation=reservation,
                attempts=attempts,
            )
            logger.warning(
                "Reverse image search request_id=%s identifying_signal_score_bucket=%s "
                "reverse_image_search_required=%s reverse_image_search_invoked=%s "
                "reverse_image_result_count=0 reverse_image_fallback_reason=%s error_type=%s.",
                request_id, decision.identifying_signals.score_bucket,
                decision.reverse_image_search_required, True, fallback_reason,
                type(error).__name__,
            )
            return self._execution_from_response(
                response=response,
                request_id=request_id,
                score_bucket=decision.identifying_signals.score_bucket,
                fallback_reason="provider_error",
                quota_decision=("committed" if reservation is not None else quota_decision),
                reverse_required=decision.reverse_image_search_required,
                invoked=True,
            )
        except Exception as error:
            # An arbitrary exception has no attempt contract.  It is treated
            # as pre-HTTP and therefore releases the one reserved quota hold.
            response = ReverseImageSearchResponse.unavailable(
                provider_name=getattr(self._provider, "provider_name", "google_cloud_vision"),
                reason="provider_error",
                error_category="provider_error",
            )
            await self._safe_release_reverse_hold(
                reservation,
                context=context,
                provider_name="google_cloud_vision",
                operation_type="google_cloud_vision_web_detection",
            )
            logger.warning(
                "Reverse image search request_id=%s identifying_signal_score_bucket=%s "
                "reverse_image_search_required=%s reverse_image_search_invoked=false "
                "reverse_image_result_count=0 reverse_image_fallback_reason=%s error_type=%s.",
                request_id, decision.identifying_signals.score_bucket,
                decision.reverse_image_search_required, fallback_reason,
                type(error).__name__,
            )
            return self._execution_from_response(
                response=response,
                request_id=request_id,
                score_bucket=decision.identifying_signals.score_bucket,
                fallback_reason="provider_error",
                quota_decision=("released" if reservation is not None else quota_decision),
                reverse_required=decision.reverse_image_search_required,
                invoked=False,
            )
        if response.http_attempts:
            await self._settle_reverse_http_attempts(
                context=context,
                reservation=reservation,
                attempts=response.http_attempts,
            )
        else:
            await self._safe_release_reverse_hold(
                reservation,
                context=context,
                provider_name="google_cloud_vision",
                operation_type="google_cloud_vision_web_detection",
            )
        return self._execution_from_response(
            response=response,
            request_id=request_id,
            score_bucket=decision.identifying_signals.score_bucket,
            fallback_reason=fallback_reason,
            quota_decision=(
                "committed" if reservation is not None and response.http_attempts
                else "released" if reservation is not None else quota_decision
            ),
            reverse_required=decision.reverse_image_search_required,
            invoked=bool(response.http_attempts),
        )

    def _execution_from_response(
        self,
        *,
        response: ReverseImageSearchResponse,
        request_id: str,
        score_bucket: str,
        fallback_reason: str,
        quota_decision: str,
        reverse_required: bool,
        invoked: bool | None = None,
    ) -> ReverseImageSearchExecution:
        invoked = (
            response.availability is ReverseImageSearchAvailability.AVAILABLE
            if invoked is None else invoked
        )
        candidates = _provisional_candidates_from_results(response)
        evidence_bundle = build_reverse_image_evidence(response, candidates)
        logger.info(
            "Reverse image search request_id=%s provider_available=%s "
            "identifying_signal_score_bucket=%s reverse_search_invoked=%s "
            "reverse_image_search_required=%s reverse_image_search_invoked=%s "
            "reverse_image_result_count=%d reverse_image_fallback_reason=%s "
            "reverse_search_route_reason=%s best_guess_label_count=%d web_entity_count=%d "
            "matching_page_count=%d full_match_count=%d partial_match_count=%d "
            "similar_image_count=%d candidate_count=%d reverse_candidate_role_counts=%s "
            "reverse_evidence_candidate_count=%d "
            "reverse_full_match_supported_candidate_count=%d "
            "reverse_matching_domain_consensus_count=%d quota_decision=%s retry_count=%d "
            "error_category=%s duration_ms=%s.",
            request_id,
            self._provider.available,
            score_bucket,
            invoked,
            reverse_required,
            invoked,
            len(response.results) + len(response.matching_pages),
            fallback_reason if invoked else (response.unavailable_reason or "unavailable"),
            fallback_reason,
            len(response.best_guess_labels),
            sum(item.source_kind == "web_entity" for item in response.entity_hints),
            len(response.matching_pages),
            len(response.full_matching_images),
            len(response.partial_matching_images),
            len(response.visually_similar_images),
            len(candidates),
            "|".join(
                f"{role}:{count}"
                for role, count in sorted(
                    Counter(candidate.candidate_type.value for candidate in candidates).items()
                )
            ) or "none",
            len(evidence_bundle.candidates),
            evidence_bundle.full_match_supported_candidate_count,
            evidence_bundle.matching_domain_consensus_count,
            quota_decision,
            response.retry_count,
            response.error_category,
            response.duration_ms,
        )
        return ReverseImageSearchExecution(
            response=response,
            provisional_candidates=candidates,
            evidence_bundle=evidence_bundle,
            invoked=invoked,
            fallback_reason=(fallback_reason if invoked else response.unavailable_reason or "unavailable"),
        )

    def log_decision(self, decision: HybridImageSearchDecision, *, request_id: str) -> None:
        logger.info(
            "Hybrid image search routing request_id=%s identifying_signal_score_bucket=%s "
            "reverse_image_search_required=%s reverse_image_search_invoked=false "
            "reverse_image_result_count=0 reverse_image_fallback_reason=none.",
            request_id,
            decision.identifying_signals.score_bucket,
            decision.reverse_image_search_required,
        )

    def _execution_unavailable(
        self, *, request_id: str, score_bucket: str, reason: str,
        quota_decision: str = "not_checked",
        reverse_required: bool = False,
    ) -> ReverseImageSearchExecution:
        logger.info(
            "Reverse image search request_id=%s identifying_signal_score_bucket=%s "
            "provider_available=%s reverse_search_invoked=false "
            "reverse_image_search_required=%s reverse_image_search_invoked=false "
            "reverse_image_result_count=0 reverse_image_fallback_reason=%s "
            "reverse_search_route_reason=%s best_guess_label_count=0 web_entity_count=0 "
            "matching_page_count=0 full_match_count=0 partial_match_count=0 "
            "similar_image_count=0 candidate_count=0 quota_decision=%s retry_count=0 "
            "error_category=%s duration_ms=0.",
            request_id, score_bucket, self._provider.available, reverse_required,
            reason, reason, quota_decision, reason,
        )
        return ReverseImageSearchExecution(
            response=ReverseImageSearchResponse.unavailable(reason=reason),
            provisional_candidates=(),
            evidence_bundle=ReverseImageEvidenceBundle(),
            invoked=False,
            fallback_reason=reason,
        )

    async def _settle_reverse_http_attempts(
        self,
        *,
        context: SearchExecutionContext | None,
        reservation: object | None,
        attempts: tuple[ExternalHttpAttempt, ...],
    ) -> None:
        """Persist all Cloud Vision HTTP attempts and commit one hold.

        This is deliberately best effort after an HTTP attempt.  A ledger
        failure must never issue another image request or hide the provider
        result from the caller.
        """
        if self._usage_accounting is None or context is None:
            return
        for attempt in attempts:
            try:
                await self._usage_accounting.record_external_result(
                    context=context,
                    provider_name="google_cloud_vision",
                    operation_type="google_cloud_vision_web_detection",
                    query_index=attempt.attempt_index,
                    result_count=attempt.result_count,
                    usable_result_count=attempt.usable_result_count,
                    duration_ms=attempt.duration_ms,
                    outcome=attempt.outcome,
                    error_category=attempt.error_category,
                )
            except Exception as error:
                logger.critical(
                    "Reverse image usage settlement failed parent_request_id=%s "
                    "provider_name=google_cloud_vision operation_type="
                    "google_cloud_vision_web_detection action=record error_type=%s.",
                    context.request_id,
                    type(error).__name__,
                )
        if reservation is not None:
            try:
                await self._usage_accounting.commit_reverse_image_search(reservation)  # type: ignore[arg-type]
            except Exception as error:
                logger.critical(
                    "Reverse image usage settlement failed parent_request_id=%s "
                    "provider_name=google_cloud_vision operation_type="
                    "google_cloud_vision_web_detection action=commit error_type=%s.",
                    context.request_id,
                    type(error).__name__,
                )

    async def _safe_release_reverse_hold(
        self,
        reservation: object | None,
        *,
        context: SearchExecutionContext | None,
        provider_name: str,
        operation_type: str,
    ) -> None:
        if reservation is None or self._usage_accounting is None:
            return
        try:
            await self._usage_accounting.release_reverse_image_search(reservation)  # type: ignore[arg-type]
        except Exception as error:
            logger.critical(
                "Reverse image usage release failed parent_request_id=%s provider_name=%s "
                "operation_type=%s action=release error_type=%s.",
                context.request_id if context is not None else "none",
                provider_name,
                operation_type,
                type(error).__name__,
            )


def _provisional_candidates_from_results(
    response: ReverseImageSearchResponse,
) -> tuple[EntityCandidate, ...]:
    """Turn similar-page titles into hints, never direct visual evidence."""
    hint_names = [
        (hint.name, hint.source_kind)
        for hint in response.entity_hints
    ]
    hint_names.extend((result.title, "matching_page_title") for result in response.results)
    candidates: list[EntityCandidate] = []
    seen: set[str] = set()
    for index, (name, source_kind) in enumerate(hint_names):
        title = " ".join(name.split())
        key = _normalized(title)
        if not title or key in _GENERIC_TEXT or _is_generic_reverse_label(key) or key in seen:
            continue
        seen.add(key)
        digest = hashlib.sha256(f"{index}:{title}".encode("utf-8")).hexdigest()[:16]
        candidates.append(EntityCandidate(
            candidate_id=f"reverse-result-{digest}",
            candidate_type=_reverse_candidate_type(title, source_kind),
            canonical_name=title,
            aliases=(),
            originating_clue_ids=(f"reverse-result-{digest}",),
            generation_source="search_result_title",
            initial_score=0.45,
            direct_text_support=False,
            visual_feature_support=True,
            date_support=False,
            uncertainty_notes=("Derived from an unverified visually similar page.",),
        ))
        if len(candidates) >= 5:
            break
    return tuple(candidates)


def _reverse_candidate_type(name: str, source_kind: str) -> EntityCandidateType:
    """Use only coarse, deterministic role hints; never default to product."""
    text = _normalized(name)
    if any(marker in text for marker in (
        "character", "hero", "persona", "角色", "人物",
    )):
        return EntityCandidateType.CHARACTER_NAME
    if any(marker in text for marker in (
        "studio", "developer", "publisher", "company", "corporation",
        " inc", " ltd", "工作室", "開發商", "發行商", "公司",
    )):
        return EntityCandidateType.ORGANIZATION
    if any(marker in text for marker in ("game", "遊戲")) and source_kind != "best_guess_label":
        return EntityCandidateType.GAME_TITLE
    if any(marker in text for marker in (
        "作品", "anime", "animation",
    )) and source_kind != "best_guess_label":
        return EntityCandidateType.WORK_TITLE
    return EntityCandidateType.UNKNOWN_NAMED_ENTITY


def _is_generic_reverse_label(value: str) -> bool:
    return value in {
        "anime", "game", "character", "art", "illustration", "screenshot",
        "video game", "mobile game", "cartoon", "animation",
        "動畫", "遊戲", "角色", "插圖", "截圖",
    }


def _normalized(value: str) -> str:
    return " ".join(re.sub(r"[^\w\s]+", " ", value.casefold()).split())


def _score_bucket(score: int) -> str:
    if score >= 4:
        return "4_plus"
    if score >= 1:
        return "1_3"
    if score == 0:
        return "0"
    return "negative"
