"""Content-free external text-search accounting and one-event daily quota reservations."""

import logging
from datetime import datetime
from decimal import Decimal
from uuid import NAMESPACE_URL, uuid5

from services.config_loader import (
    ReverseImageSearchSettings,
    SearchLimitSettings,
    SerpApiLensSettings,
    LyricsSecondaryProviderSettings,
    UsageSettings,
)
from services.observability.error_classifier import ErrorClassifier
from services.usage.models import ReverseImageSearchReservation, SearchQuotaReservation, SearchUsageEvent
from services.usage.sqlite_usage_repository import (
    ReverseImageSearchQuotaDecision, SearchQuotaReservationDecision, SQLiteUsageRepository,
)
from services.usage.usage_query_service import UsageQueryService
from services.usage.owner_bypass import OwnerBypassPolicy

from .models import SearchExecutionContext, SearchQuery, SearchResponse


logger = logging.getLogger(__name__)


# The reverse quota table has a unique request_id.  A deterministic child ID
# lets Cloud Vision and Lens reserve independently while their ledger events
# retain the Discord request as the parent identity.
IMAGE_RESEARCH_RESERVATION_NAMESPACE = NAMESPACE_URL


class SearchQuotaExceededError(RuntimeError):
    def __init__(self, reason: str) -> None:
        super().__init__("Search daily quota reached.")
        self.reason = reason


class ReverseImageSearchQuotaExceededError(RuntimeError):
    def __init__(self, reason: str) -> None:
        super().__init__("Reverse image search daily quota reached.")
        self.reason = reason


class SerpApiLensQuotaExceededError(RuntimeError):
    """The optional Lens provider exhausted the existing reverse-search ledger."""

    def __init__(self, reason: str) -> None:
        super().__init__("SerpApi Lens daily quota reached.")
        self.reason = reason


class SerpApiGoogleTextSearchQuotaExceededError(RuntimeError):
    """The lyric-only SerpApi Google fallback exhausted its own quota."""

    def __init__(self, reason: str) -> None:
        super().__init__("SerpApi Google text search daily quota reached.")
        self.reason = reason


class SearchUsageAccountingService:
    """Keep query text out of SQLite while recording per-HTTP-query metadata."""

    def __init__(
        self, repository: SQLiteUsageRepository, settings: UsageSettings,
        query_service: UsageQueryService, limits: SearchLimitSettings,
        owner_bypass_policy: OwnerBypassPolicy | None = None,
    ) -> None:
        self._repository = repository
        self._settings = settings
        self._query_service = query_service
        self._limits = limits
        self._owner_bypass_policy = owner_bypass_policy

    def _bypasses_user_daily_limits(self, user_id: int) -> bool:
        return bool(
            self._owner_bypass_policy
            and self._owner_bypass_policy.for_user(user_id).bypass_user_daily_limits
        )

    async def reserve_event(
        self, context: SearchExecutionContext, *, ttl_seconds: float
    ) -> SearchQuotaReservation:
        decision = await self._repository.reserve_search_quota(
            parent_request_id=context.request_id, now_utc=context.started_at_utc,
            local_usage_date=self._query_service.local_date(context.started_at_utc),
            guild_id=context.guild_id, user_id=context.user_id,
            reservation_ttl_seconds=ttl_seconds,
            user_limit=(2_147_483_647 if self._bypasses_user_daily_limits(context.user_id)
                        else self._limits.user_requests_per_day),
            guild_limit=self._limits.guild_requests_per_day,
        )
        if not decision.allowed or decision.reservation is None:
            raise SearchQuotaExceededError(decision.reason or "search_quota_denied")
        return decision.reservation

    async def record_success(
        self, response: SearchResponse, context: SearchExecutionContext, *, query_index: int,
        provider_name: str = "brave", operation_type: str = "web_search",
        usable_result_count: int | None = None,
    ) -> bool:
        return await self._record_event(SearchUsageEvent(
            event_id=self._event_id(context, provider_name, operation_type, query_index),
            parent_request_id=context.request_id,
            occurred_at_utc=context.started_at_utc,
            local_usage_date=self._query_service.local_date(context.started_at_utc),
            guild_id=context.guild_id, user_id=context.user_id, provider_name=provider_name,
            operation_type=operation_type, query_index=query_index,
            freshness=(response.query.freshness.value if response.query.freshness else None),
            result_count=len(response.items),
            usable_result_count=(len(response.items) if usable_result_count is None else usable_result_count),
            outcome="success", duration_ms=response.request_duration_ms,
            estimated_cost=self._estimated_cost(provider_name),
            currency=self._settings.pricing.currency, error_category=None,
        ))

    async def record_failure(
        self, query: SearchQuery, context: SearchExecutionContext, *, query_index: int,
        error: BaseException, provider_name: str = "brave", operation_type: str = "web_search",
    ) -> bool:
        return await self._record_event(SearchUsageEvent(
            event_id=self._event_id(context, provider_name, operation_type, query_index),
            parent_request_id=context.request_id,
            occurred_at_utc=context.started_at_utc,
            local_usage_date=self._query_service.local_date(context.started_at_utc),
            guild_id=context.guild_id, user_id=context.user_id, provider_name=provider_name,
            operation_type=operation_type, query_index=query_index,
            freshness=query.freshness.value if query.freshness else None,
            result_count=0, usable_result_count=0, outcome="provider_error",
            duration_ms=None, estimated_cost=self._estimated_cost(provider_name), currency=self._settings.pricing.currency,
            error_category=ErrorClassifier.classify(error).value,
        ))

    async def record_external_result(
        self,
        *,
        context: SearchExecutionContext,
        provider_name: str,
        operation_type: str,
        query_index: int,
        result_count: int,
        usable_result_count: int,
        duration_ms: int | None,
        outcome: str = "success",
        error_category: str | None = None,
    ) -> bool:
        """Record one completed content-free external text-search operation."""
        return await self._record_event(SearchUsageEvent(
            event_id=self._event_id(context, provider_name, operation_type, query_index),
            parent_request_id=context.request_id,
            occurred_at_utc=context.started_at_utc,
            local_usage_date=self._query_service.local_date(context.started_at_utc),
            guild_id=context.guild_id, user_id=context.user_id,
            provider_name=provider_name, operation_type=operation_type,
            query_index=query_index, freshness=None, result_count=result_count,
            usable_result_count=usable_result_count, outcome=outcome,
            duration_ms=duration_ms, estimated_cost=self._estimated_cost(provider_name),
            currency=self._settings.pricing.currency, error_category=error_category,
        ))

    async def record_external_failure(
        self,
        *,
        context: SearchExecutionContext,
        provider_name: str,
        operation_type: str,
        query_index: int,
        error: BaseException,
        duration_ms: int | None = None,
    ) -> bool:
        return await self._record_event(SearchUsageEvent(
            event_id=self._event_id(context, provider_name, operation_type, query_index),
            parent_request_id=context.request_id,
            occurred_at_utc=context.started_at_utc,
            local_usage_date=self._query_service.local_date(context.started_at_utc),
            guild_id=context.guild_id, user_id=context.user_id,
            provider_name=provider_name, operation_type=operation_type,
            query_index=query_index, freshness=None, result_count=0,
            usable_result_count=0, outcome="provider_error", duration_ms=duration_ms,
            estimated_cost=self._estimated_cost(provider_name),
            currency=self._settings.pricing.currency,
            error_category=ErrorClassifier.classify(error).value,
        ))

    def _event_id(
        self, context: SearchExecutionContext, provider_name: str,
        operation_type: str, query_index: int,
    ) -> str:
        """Stable, content-free identity for one provider operation ledger write."""
        return str(uuid5(
            NAMESPACE_URL,
            f"search-usage:{context.request_id}:{provider_name}:{operation_type}:{query_index}",
        ))

    def _estimated_cost(self, provider_name: str) -> Decimal | None:
        if provider_name == "brave":
            return self._settings.pricing.brave_search_per_1000_requests / Decimal("1000")
        return None

    async def _record_event(self, event: SearchUsageEvent) -> bool:
        try:
            return await self._repository.insert_search_event(event)
        except Exception as error:
            # A ledger outage must not repeat or reclassify a completed provider
            # request.  Metadata is deliberately limited to the operation key.
            identity_mismatch = "identity mismatch" in str(error).casefold()
            logger.critical(
                "Search usage ledger write failed parent_request_id=%s provider_name=%s "
                "operation_type=%s query_index=%d event_identity_mismatch=%s "
                "error_type=%s.",
                event.parent_request_id, event.provider_name, event.operation_type,
                event.query_index, identity_mismatch, type(error).__name__,
            )
            return False

    async def commit(self, reservation: SearchQuotaReservation | None) -> None:
        if reservation is not None:
            await self._repository.commit_search_reservation(reservation)

    async def release(self, reservation: SearchQuotaReservation | None) -> None:
        if reservation is not None:
            await self._repository.release_search_reservation(reservation)

    async def reserve_reverse_image_search(
        self, context: SearchExecutionContext, settings: ReverseImageSearchSettings,
        *, ttl_seconds: float,
    ) -> ReverseImageSearchReservation:
        decision = await self._repository.reserve_reverse_image_search_quota(
            request_id=self.reverse_image_reservation_request_id(
                context.request_id, "google_cloud_vision_web_detection"
            ),
            now_utc=context.started_at_utc,
            local_usage_date=self._query_service.local_date(context.started_at_utc),
            guild_id=context.guild_id,
            user_id=context.user_id,
            reservation_ttl_seconds=ttl_seconds,
            user_limit=(2_147_483_647 if self._bypasses_user_daily_limits(context.user_id)
                        else settings.daily_user_limit),
            global_limit=settings.daily_global_limit,
            operation_type="google_cloud_vision_web_detection",
        )
        if not decision.allowed or decision.reservation is None:
            raise ReverseImageSearchQuotaExceededError(
                decision.reason or "reverse_image_search_quota_denied"
            )
        return decision.reservation

    async def commit_reverse_image_search(
        self, reservation: ReverseImageSearchReservation | None
    ) -> None:
        if reservation is not None:
            await self._repository.commit_reverse_image_search_reservation(reservation)

    async def release_reverse_image_search(
        self, reservation: ReverseImageSearchReservation | None
    ) -> None:
        if reservation is not None:
            await self._repository.release_reverse_image_search_reservation(reservation)

    async def reserve_serpapi_lens_search(
        self,
        context: SearchExecutionContext,
        settings: SerpApiLensSettings,
        *,
        ttl_seconds: float,
    ) -> ReverseImageSearchReservation:
        """Reserve one SerpApi-specific daily reverse-image quota slot."""
        decision = await self._repository.reserve_reverse_image_search_quota(
            request_id=self.reverse_image_reservation_request_id(
                context.request_id, "serpapi_lens_search"
            ),
            now_utc=context.started_at_utc,
            local_usage_date=self._query_service.local_date(context.started_at_utc),
            guild_id=context.guild_id,
            user_id=context.user_id,
            reservation_ttl_seconds=ttl_seconds,
            user_limit=(2_147_483_647 if self._bypasses_user_daily_limits(context.user_id)
                        else settings.daily_user_limit),
            global_limit=settings.daily_global_limit,
            operation_type="serpapi_lens_search",
        )
        if not decision.allowed or decision.reservation is None:
            raise SerpApiLensQuotaExceededError(
                decision.reason or "serpapi_lens_quota_denied"
            )
        return decision.reservation

    @staticmethod
    def reverse_image_reservation_request_id(
        parent_request_id: str, operation_type: str,
    ) -> str:
        """Return a content-free stable child reservation identity."""
        if not isinstance(parent_request_id, str) or not parent_request_id.strip():
            raise ValueError("parent_request_id must be non-blank.")
        if operation_type not in {
            "google_cloud_vision_web_detection", "serpapi_lens_search",
        }:
            raise ValueError("operation_type is not a reverse image operation.")
        return str(uuid5(
            IMAGE_RESEARCH_RESERVATION_NAMESPACE,
            f"{parent_request_id}|{operation_type}",
        ))

    async def commit_serpapi_lens_search(
        self, reservation: ReverseImageSearchReservation | None
    ) -> None:
        if reservation is not None:
            await self._repository.commit_reverse_image_search_reservation(reservation)

    async def release_serpapi_lens_search(
        self, reservation: ReverseImageSearchReservation | None
    ) -> None:
        if reservation is not None:
            await self._repository.release_reverse_image_search_reservation(reservation)

    async def reserve_serpapi_google_text_search(
        self,
        context: SearchExecutionContext,
        settings: LyricsSecondaryProviderSettings,
        *,
        ttl_seconds: float,
    ) -> ReverseImageSearchReservation:
        """Reserve an operation distinct from image Lens and Cloud Vision."""
        decision = await self._repository.reserve_reverse_image_search_quota(
            request_id=f"{context.request_id}:serpapi_google_text",
            now_utc=context.started_at_utc,
            local_usage_date=self._query_service.local_date(context.started_at_utc),
            guild_id=context.guild_id,
            user_id=context.user_id,
            reservation_ttl_seconds=ttl_seconds,
            user_limit=(2_147_483_647 if self._bypasses_user_daily_limits(context.user_id)
                        else settings.daily_user_limit),
            global_limit=settings.daily_global_limit,
            operation_type="serpapi_google_text_search",
        )
        if not decision.allowed or decision.reservation is None:
            raise SerpApiGoogleTextSearchQuotaExceededError(
                decision.reason or "serpapi_google_text_search_quota_denied"
            )
        return decision.reservation

    async def commit_serpapi_google_text_search(
        self, reservation: ReverseImageSearchReservation | None,
    ) -> None:
        if reservation is not None:
            await self._repository.commit_reverse_image_search_reservation(reservation)

    async def release_serpapi_google_text_search(
        self, reservation: ReverseImageSearchReservation | None,
    ) -> None:
        if reservation is not None:
            await self._repository.release_reverse_image_search_reservation(reservation)
