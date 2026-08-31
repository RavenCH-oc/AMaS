"""Request-local one-shot and quota coordination for the disabled Lens provider.

No image-research route constructs this coordinator in Phase 19A.  Keeping the
admission boundary separate makes the eventual opt-in explicit and testable
without changing the current Google Cloud Vision pipeline.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from services.config_loader import SerpApiLensSettings
from services.image_input import ImageInput

from .external_http_attempt import (
    ExternalHttpAttempt,
    ExternalProviderCallAttemptedError,
)
from .models import SearchExecutionContext
from .search_usage import (
    SearchUsageAccountingService,
    SerpApiLensQuotaExceededError,
)
from .serpapi_google_lens_provider import SerpApiGoogleLensProvider
from .serpapi_lens_models import SerpApiLensResult


logger = logging.getLogger(__name__)


class SerpApiLensAttempt:
    """One message-local claim guard; this instance must not be reused."""

    def __init__(self) -> None:
        self._claimed = False
        self._lock = asyncio.Lock()

    async def claim(self) -> bool:
        async with self._lock:
            if self._claimed:
                return False
            self._claimed = True
            return True


@dataclass(frozen=True, slots=True)
class SerpApiLensExecution:
    result: SerpApiLensResult
    invoked: bool
    quota_decision: str
    route_reason: str


class SerpApiLensRequestCoordinator:
    """Use existing durable quota reservations without changing any bot route."""

    def __init__(
        self,
        settings: SerpApiLensSettings,
        provider: SerpApiGoogleLensProvider,
        usage_accounting: SearchUsageAccountingService | None = None,
    ) -> None:
        if not isinstance(settings, SerpApiLensSettings):
            raise TypeError("settings must be SerpApiLensSettings.")
        if not isinstance(provider, SerpApiGoogleLensProvider):
            raise TypeError("provider must be SerpApiGoogleLensProvider.")
        self._settings = settings
        self._provider = provider
        self._usage_accounting = usage_accounting

    @property
    def available(self) -> bool:
        """Whether Lens is configured and can be considered for a request."""
        return self._settings.enabled and self._provider.available

    async def search_once(
        self,
        *,
        image: ImageInput,
        attempt: SerpApiLensAttempt,
        context: SearchExecutionContext | None,
        route_reason: str,
        language: str | None = None,
    ) -> SerpApiLensExecution:
        """Make at most one request and settle only documented HTTP attempts.

        Providers return an explicit attempt summary for every outbound HTTP
        call.  Local validation failures have no summaries and release their
        one operation-scoped quota hold.
        """
        if not isinstance(image, ImageInput):
            raise TypeError("image must be ImageInput.")
        if not isinstance(attempt, SerpApiLensAttempt):
            raise TypeError("attempt must be SerpApiLensAttempt.")
        if not await attempt.claim():
            return self._execution_unavailable("already_invoked", route_reason)
        if not self._settings.enabled:
            return self._execution_unavailable("disabled", route_reason)
        if not self._provider.available:
            # Availability is a local startup/admission state.  Do not call
            # the provider merely to obtain a more detailed unavailable
            # reason: an unavailable provider has no external attempt.
            return self._execution_unavailable("provider_unavailable", route_reason)
        if image.source_url is None:
            # Do not send RAM-only bytes to a URL-only external service.
            return self._execution(
                SerpApiLensResult.unavailable(
                    reason="unavailable_for_request",
                    error_category="missing_public_image_url",
                ),
                route_reason,
                "unavailable_for_request",
            )

        reservation = None
        quota_decision = "not_configured"
        if self._usage_accounting is not None:
            if context is None:
                raise ValueError("context is required when SerpApi quota is configured.")
            try:
                reservation = await self._usage_accounting.reserve_serpapi_lens_search(
                    context, self._settings, ttl_seconds=120.0
                )
                quota_decision = "reserved"
            except SerpApiLensQuotaExceededError as error:
                return self._execution_quota_exceeded(error.reason, route_reason)
        try:
            result = await self._provider.search(
                image.source_url,
                self._settings.country,
                language,
                self._settings.auto_crop,
                self._settings.max_visual_matches,
                route_reason=route_reason,
            )
        except ExternalProviderCallAttemptedError as error:
            attempts = error.http_attempts
            result = SerpApiLensResult(
                search_status="provider_error",
                search_id=None,
                duration_ms=0,
                provider_available=True,
                search_invoked=True,
                http_attempted=True,
                http_attempts=attempts,
                error_category=error.error_category,
                unavailable_reason="provider_error",
            )
            await self._settle_http_attempts(context, reservation, attempts)
            logger.warning(
                "SerpApi Lens request failed provider_available=%s search_invoked=%s "
                "route_reason=%s quota_decision=%s error_category=provider_error "
                "error_type=%s.",
                self._provider.available,
                True,
                _safe_route_reason(route_reason),
                quota_decision,
                type(error).__name__,
            )
            return self._execution(
                result,
                route_reason,
                "committed" if reservation is not None else quota_decision,
                invoked=True,
            )
        except Exception as error:
            result = SerpApiLensResult(
                search_status="provider_error",
                search_id=None,
                duration_ms=0,
                provider_available=True,
                search_invoked=False,
                error_category="provider_error",
                unavailable_reason="provider_error",
            )
            await self._safe_release_lens_hold(reservation, context=context)
            logger.warning(
                "SerpApi Lens request failed provider_available=%s search_invoked=false "
                "route_reason=%s quota_decision=%s error_category=provider_error "
                "error_type=%s.",
                self._provider.available,
                _safe_route_reason(route_reason),
                quota_decision,
                type(error).__name__,
            )
            return self._execution(
                result,
                route_reason,
                "released" if reservation is not None else quota_decision,
                invoked=False,
            )
        if result.http_attempts:
            await self._settle_http_attempts(context, reservation, result.http_attempts)
            quota_decision = "committed" if reservation is not None else quota_decision
        else:
            await self._safe_release_lens_hold(reservation, context=context)
            quota_decision = "released" if reservation is not None else quota_decision
        return self._execution(
            result,
            route_reason,
            quota_decision,
            invoked=bool(result.http_attempts),
        )

    async def _settle_http_attempts(
        self,
        context: SearchExecutionContext | None,
        reservation: object | None,
        attempts: tuple[ExternalHttpAttempt, ...],
    ) -> None:
        """Record every Lens HTTP attempt, then commit one operation hold."""
        if self._usage_accounting is None or context is None:
            return
        for attempt in attempts:
            try:
                await self._usage_accounting.record_external_result(
                    context=context,
                    provider_name="serpapi_lens",
                    operation_type="serpapi_lens_search",
                    query_index=attempt.attempt_index,
                    result_count=attempt.result_count,
                    usable_result_count=attempt.usable_result_count,
                    duration_ms=attempt.duration_ms,
                    outcome=attempt.outcome,
                    error_category=attempt.error_category,
                )
            except Exception as error:
                logger.critical(
                    "SerpApi Lens usage settlement failed parent_request_id=%s "
                    "provider_name=serpapi_lens operation_type=serpapi_lens_search "
                    "action=record error_type=%s.",
                    context.request_id,
                    type(error).__name__,
                )
        if reservation is not None:
            try:
                await self._commit(reservation)
            except Exception as error:
                logger.critical(
                    "SerpApi Lens usage settlement failed parent_request_id=%s "
                    "provider_name=serpapi_lens operation_type=serpapi_lens_search "
                    "action=commit error_type=%s.",
                    context.request_id,
                    type(error).__name__,
                )

    async def _commit(self, reservation: object | None) -> None:
        if reservation is not None and self._usage_accounting is not None:
            await self._usage_accounting.commit_serpapi_lens_search(reservation)  # type: ignore[arg-type]

    async def _safe_release_lens_hold(
        self,
        reservation: object | None,
        *,
        context: SearchExecutionContext | None,
    ) -> None:
        if reservation is None or self._usage_accounting is None:
            return
        try:
            await self._usage_accounting.release_serpapi_lens_search(reservation)  # type: ignore[arg-type]
        except Exception as error:
            logger.critical(
                "SerpApi Lens usage release failed parent_request_id=%s "
                "provider_name=serpapi_lens operation_type=serpapi_lens_search "
                "action=release error_type=%s.",
                context.request_id if context is not None else "none",
                type(error).__name__,
            )

    def _execution_unavailable(
        self, reason: str, route_reason: str
    ) -> SerpApiLensExecution:
        return self._execution(
            SerpApiLensResult.unavailable(reason=reason), route_reason, reason
        )

    def _execution_quota_exceeded(
        self, reason: str, route_reason: str,
    ) -> SerpApiLensExecution:
        """Quota admission is not provider availability or a provider failure."""
        return self._execution(
            SerpApiLensResult(
                search_status="unavailable",
                search_id=None,
                duration_ms=0,
                provider_available=True,
                search_invoked=False,
                error_category="quota_exceeded",
                unavailable_reason=reason,
            ),
            route_reason,
            reason,
        )

    @staticmethod
    def _execution(
        result: SerpApiLensResult,
        route_reason: str,
        quota_decision: str,
        *,
        invoked: bool | None = None,
    ) -> SerpApiLensExecution:
        actual_invoked = result.search_invoked if invoked is None else invoked
        logger.info(
            "SerpApi Lens provider_available=%s search_invoked=%s route_reason=%s "
            "search_status=%s raw_visual_match_count=%d retained_visual_match_count=%d "
            "related_content_count=%d unique_domain_count=%d exact_match_result_count=%d "
            "quota_decision=%s retry_count=%d error_category=%s duration_ms=%d.",
            result.provider_available,
            actual_invoked,
            _safe_route_reason(route_reason),
            result.search_status,
            result.raw_visual_match_count,
            len(result.visual_matches),
            len(result.related_content),
            len({item.source_domain for item in result.visual_matches}),
            sum(item.exact_match for item in result.visual_matches),
            quota_decision,
            result.retry_count,
            result.error_category,
            result.duration_ms,
        )
        return SerpApiLensExecution(
            result=result,
            invoked=actual_invoked,
            quota_decision=quota_decision,
            route_reason=_safe_route_reason(route_reason),
        )


def _safe_route_reason(value: str) -> str:
    return value if value in {
        "phase19a_direct",
        "future_fallback",
        "unavailable_for_request",
        "serpapi_lens",
        "low_identifying_signal",
        "current_pipeline_insufficient",
    } else "unspecified"
