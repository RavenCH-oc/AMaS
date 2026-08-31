"""Coordinate content-free quota reservation, cost estimation, and ledger writes."""

import logging
from datetime import datetime, timezone
from decimal import Decimal

from services.config_loader import GPTPremiumSettings, UsageSettings
from services.observability.error_classifier import ErrorClassifier
from services.observability.health_registry import HealthRegistry

from .cost_calculator import CostCalculator, ProviderPricing
from .models import (
    ChatUsageReservation, ChatUsageUpgradeDecision, LLMResult, PremiumReservation,
    ProviderUsage, QuotaReservation, ReservationSettlementDecision, UsageEvent,
)
from .owner_bypass import UsageAdmissionContext
from .sqlite_usage_repository import (
    ChatUsageReservationDecision, PremiumReservationDecision,
    QuotaReservationDecision, SQLiteUsageRepository,
)
from .usage_query_service import CostLimitDecision, UsageQueryService


logger = logging.getLogger(__name__)


_INTERNAL_ZERO_COST_PROVIDERS = frozenset({
    "amas_identity_template", "amas_safety_template", "image_research_template",
    "text_search_template", "continuity_prior_event_template",
    "relationship_continuity_memory_template",
    "relationship_continuity_timing_template",
    "relationship_continuity_return_template",
    "relationship_position_template",
    "relationship_category_boundary_template",
    "user_system_claim_clarification_template",
})


class UsageSettlementRejectedError(RuntimeError):
    """A provider completed, but the usage ledger rejected its settlement."""

    def __init__(
        self,
        decision: ReservationSettlementDecision,
        *,
        provider_name: str,
        reservation_types: tuple[str, ...],
    ) -> None:
        super().__init__(decision.reason or "usage_settlement_rejected")
        self.decision = decision
        self.provider_name = provider_name
        self.reservation_types = reservation_types


class UsageAccountingService:
    """Settle usage once per provider call without retaining any conversation data."""

    def __init__(
        self,
        repository: SQLiteUsageRepository,
        settings: UsageSettings,
        query_service: UsageQueryService,
        gpt_premium_settings: GPTPremiumSettings,
        *,
        cost_calculator: CostCalculator | None = None,
        health_registry: HealthRegistry | None = None,
    ) -> None:
        self._repository = repository
        self._settings = settings
        self._query_service = query_service
        self._gpt_premium_settings = gpt_premium_settings
        self._cost_calculator = cost_calculator or CostCalculator()
        self._health_registry = health_registry

    async def check_cost_limit(
        self, *, user_id: int, guild_id: int | None, now_utc: datetime,
        bypass_user_cost_limit: bool = False,
    ) -> CostLimitDecision:
        try:
            decision = await self._query_service.check_cost_limits(
                user_id=user_id,
                guild_id=guild_id,
                local_usage_date=self._query_service.local_date(now_utc),
            )
            if bypass_user_cost_limit and decision.reason in {
                "user_daily_cost",
                "user_daily_cost_limit",
            }:
                return CostLimitDecision(True, "owner_bypass")
            return decision
        except Exception as error:
            if self._health_registry is not None:
                await self._health_registry.record_database_error(
                    ErrorClassifier.classify(error)
                )
            raise

    async def reserve_image_quota(
        self,
        *,
        request_id: str,
        user_id: int,
        guild_id: int | None,
        image_count: int,
        reservation_ttl_seconds: float,
        now_utc: datetime,
        bypass_user_daily_limit: bool = False,
    ) -> QuotaReservationDecision:
        """Create an image lifecycle hold before Qwen is called.

        Disabling rate limits removes image-count enforcement only; it must not
        remove the hold required for atomic chat-plus-image settlement.
        """
        limits = self._settings.rate_limits
        try:
            expired_count = await self._repository.expire_reservations(now_utc)
            if self._health_registry is not None:
                await self._health_registry.record_expired_reservations_cleaned(
                    expired_count
                )
            if not limits.enabled:
                user_limit = 2_147_483_647
                guild_limit = 2_147_483_647
            elif bypass_user_daily_limit:
                # Image reservations also enforce a guild ceiling; preserve that hard scope.
                user_limit = 2_147_483_647
                guild_limit = limits.guild_images_per_day
            else:
                user_limit = limits.user_images_per_day
                guild_limit = limits.guild_images_per_day
            return await self._repository.reserve_image_quota(
                request_id=request_id,
                now_utc=now_utc,
                local_usage_date=self._query_service.local_date(now_utc),
                guild_id=guild_id,
                user_id=user_id,
                image_count=image_count,
                reservation_ttl_seconds=reservation_ttl_seconds,
                user_limit=user_limit,
                guild_limit=guild_limit,
            )
        except Exception as error:
            if self._health_registry is not None:
                await self._health_registry.record_database_error(
                    ErrorClassifier.classify(error)
                )
            raise

    async def reserve_premium_gpt(
        self,
        *,
        request_id: str,
        user_id: int,
        guild_id: int | None,
        reservation_ttl_seconds: float,
        now_utc: datetime,
        bypass_user_daily_limit: bool = False,
        bypass_gpt_cooldown: bool = False,
    ) -> PremiumReservationDecision:
        """Reserve one GPT Premium attempt before provider or context work."""
        premium = self._gpt_premium_settings
        try:
            expired_count = await self._repository.expire_reservations(now_utc)
            if self._health_registry is not None:
                await self._health_registry.record_expired_reservations_cleaned(expired_count)
            return await self._repository.reserve_premium_gpt(
                request_id=request_id,
                now_utc=now_utc,
                local_usage_date=self._query_service.local_date(now_utc),
                guild_id=guild_id,
                user_id=user_id,
                reservation_ttl_seconds=reservation_ttl_seconds,
                cooldown_hours=premium.cooldown_hours,
                user_limit=(2_147_483_647 if bypass_user_daily_limit else premium.user_requests_per_day),
                guild_limit=premium.guild_requests_per_day,
                bypass_user_cooldown=bypass_gpt_cooldown,
            )
        except Exception as error:
            if self._health_registry is not None:
                await self._health_registry.record_database_error(ErrorClassifier.classify(error))
            raise

    async def reserve_chat_usage(
        self,
        *,
        request_id: str,
        user_id: int,
        guild_id: int | None,
        provider_name: str,
        estimated_input_tokens: int,
        reserved_output_tokens: int,
        reservation_ttl_seconds: float,
        admission: UsageAdmissionContext | None,
        now_utc: datetime,
    ) -> ChatUsageReservationDecision:
        """Atomically reserve daily user and global token budget before a provider call."""
        limits = self._settings.daily_limits
        global_limits = self._settings.global_limits
        context = admission or UsageAdmissionContext(False, False, False, False, False, False)
        try:
            await self._repository.expire_reservations(now_utc)
            return await self._repository.reserve_chat_usage(
                request_id=request_id, now_utc=now_utc,
                local_usage_date=self._query_service.local_date(now_utc), guild_id=guild_id,
                user_id=user_id, provider_name=provider_name,
                estimated_input_tokens=estimated_input_tokens,
                reserved_output_tokens=reserved_output_tokens,
                reservation_ttl_seconds=reservation_ttl_seconds,
                user_request_limit=limits.chat_requests_per_user,
                user_input_token_limit=limits.chat_input_tokens_per_user,
                user_output_token_limit=limits.chat_output_tokens_per_user,
                global_chat_request_limit=global_limits.chat_requests_per_day,
                global_deepseek_input_limit=global_limits.deepseek_input_tokens_per_day,
                global_deepseek_output_limit=global_limits.deepseek_output_tokens_per_day,
                global_qwen_request_limit=global_limits.qwen_requests_per_day,
                global_qwen_text_input_limit=(
                    global_limits.qwen_text_input_tokens_per_day
                ),
                global_qwen_text_output_limit=(
                    global_limits.qwen_text_output_tokens_per_day
                ),
                is_owner=context.is_owner,
                bypass_user_daily_limit=context.bypass_user_daily_limits,
                bypass_user_token_limit=context.bypass_user_token_limits,
                bypass_reason=context.bypass_reason,
            )
        except Exception as error:
            if self._health_registry is not None:
                await self._health_registry.record_database_error(ErrorClassifier.classify(error))
            raise

    async def reserve_chat_request_admission(
        self,
        *,
        request_id: str,
        user_id: int,
        guild_id: int | None,
        reservation_ttl_seconds: float,
        admission: UsageAdmissionContext | None,
        now_utc: datetime,
    ) -> ChatUsageReservationDecision:
        """Reserve one request before provider selection or prompt budgeting.

        This deliberately reserves a request count only.  Provider-specific input
        and output token holds are atomically attached later through
        :meth:`upgrade_chat_usage_reservation`.
        """
        limits = self._settings.daily_limits
        global_limits = self._settings.global_limits
        context = admission or UsageAdmissionContext(False, False, False, False, False, False)
        try:
            await self._repository.expire_reservations(now_utc)
            return await self._repository.reserve_chat_request_admission(
                request_id=request_id,
                now_utc=now_utc,
                local_usage_date=self._query_service.local_date(now_utc),
                guild_id=guild_id,
                user_id=user_id,
                reservation_ttl_seconds=reservation_ttl_seconds,
                user_request_limit=limits.chat_requests_per_user,
                global_chat_request_limit=global_limits.chat_requests_per_day,
                is_owner=context.is_owner,
                bypass_user_daily_limit=context.bypass_user_daily_limits,
                bypass_reason=context.bypass_reason,
            )
        except Exception as error:
            if self._health_registry is not None:
                await self._health_registry.record_database_error(ErrorClassifier.classify(error))
            raise

    async def upgrade_chat_usage_reservation(
        self,
        reservation: ChatUsageReservation,
        *,
        provider_name: str,
        estimated_input_tokens: int,
        reserved_output_tokens: int,
        admission: UsageAdmissionContext | None,
        now_utc: datetime,
    ) -> ChatUsageUpgradeDecision:
        """Attach the selected provider budget to one request-admission hold."""
        limits = self._settings.daily_limits
        global_limits = self._settings.global_limits
        context = admission or UsageAdmissionContext(False, False, False, False, False, False)
        try:
            await self._repository.expire_reservations(now_utc)
            return await self._repository.upgrade_chat_usage_reservation(
                reservation,
                now_utc=now_utc,
                provider_name=provider_name,
                estimated_input_tokens=estimated_input_tokens,
                reserved_output_tokens=reserved_output_tokens,
                user_input_token_limit=limits.chat_input_tokens_per_user,
                user_output_token_limit=limits.chat_output_tokens_per_user,
                global_deepseek_input_limit=global_limits.deepseek_input_tokens_per_day,
                global_deepseek_output_limit=global_limits.deepseek_output_tokens_per_day,
                global_qwen_request_limit=global_limits.qwen_requests_per_day,
                global_qwen_text_input_limit=(
                    global_limits.qwen_text_input_tokens_per_day
                ),
                global_qwen_text_output_limit=(
                    global_limits.qwen_text_output_tokens_per_day
                ),
                bypass_user_token_limit=context.bypass_user_token_limits,
            )
        except Exception as error:
            if self._health_registry is not None:
                await self._health_registry.record_database_error(ErrorClassifier.classify(error))
            raise

    async def record_success(
        self,
        *,
        request_id: str,
        user_id: int,
        guild_id: int | None,
        channel_id: int | None,
        modality: str,
        image_count: int,
        result: LLMResult,
        reservation: QuotaReservation | None,
        chat_reservation: ChatUsageReservation | None = None,
        admission: UsageAdmissionContext | None = None,
        now_utc: datetime,
    ) -> bool:
        """Persist a successful API call exactly once, committing any image hold."""
        event = self._success_event(
            request_id=request_id,
            user_id=user_id,
            guild_id=guild_id,
            channel_id=channel_id,
            modality=modality,
            image_count=image_count,
            result=result,
            now_utc=now_utc,
            chat_reservation=chat_reservation,
            admission=admission,
        )
        provider_pricing = self._provider_pricing(result.provider_name)
        if (
            result.provider_name not in _INTERNAL_ZERO_COST_PROVIDERS
            and provider_pricing is not None
            and not provider_pricing.configured
        ):
            logger.warning(
                "Usage pricing is not configured provider=%s request_id=%s; "
                "estimated_cost=%s is not a final bill.",
                result.provider_name,
                request_id,
                event.estimated_cost,
            )
        try:
            if chat_reservation is not None and reservation is not None:
                decision = await self._repository.commit_chat_and_image_reservations(
                    chat_reservation, reservation, event
                )
                self._require_settlement(
                    decision,
                    provider_name=result.provider_name,
                    reservation_types=("chat", "image"),
                )
                inserted = decision.committed
            elif chat_reservation is not None:
                decision = await self._repository.commit_upgraded_chat_usage_reservation(
                    chat_reservation, event
                )
                self._require_settlement(
                    decision,
                    provider_name=result.provider_name,
                    reservation_types=("chat",),
                )
                inserted = decision.committed
            elif reservation is not None:
                inserted = await self._repository.commit_reservation(reservation, event)
            else:
                inserted = await self._repository.insert_event(event)
        except Exception as error:
            if self._health_registry is not None:
                await self._health_registry.record_database_error(
                    ErrorClassifier.classify(error)
                )
            raise
        if self._health_registry is not None:
            await self._health_registry.record_database_write()
        logger.info(
            "Usage event settled request_id=%s user_id=%s guild_id=%s provider=%s "
            "modality=%s image_count=%d input_tokens=%s output_tokens=%s "
            "cached_input_tokens=%s estimated_cost=%s currency=%s outcome=success "
            "duration_ms=%s usage_event_inserted=%s",
            request_id,
            user_id,
            guild_id,
            result.provider_name,
            modality,
            image_count,
            result.usage.input_tokens,
            result.usage.output_tokens,
            result.usage.cached_input_tokens,
            event.estimated_cost,
            event.currency,
            result.duration_ms,
            inserted,
        )
        return inserted

    async def record_premium_success(
        self,
        *,
        request_id: str,
        user_id: int,
        guild_id: int | None,
        channel_id: int | None,
        modality: str,
        image_count: int,
        result: LLMResult,
        reservation: PremiumReservation,
        chat_reservation: ChatUsageReservation | None = None,
        admission: UsageAdmissionContext | None = None,
        now_utc: datetime,
    ) -> bool:
        """Commit the GPT admission hold and its successful ledger event together."""
        event = self._success_event(
            request_id=request_id, user_id=user_id, guild_id=guild_id,
            channel_id=channel_id, modality=modality, image_count=image_count,
            result=result, now_utc=now_utc,
            chat_reservation=chat_reservation, admission=admission,
        )
        try:
            if chat_reservation is not None:
                decision = await self._repository.commit_chat_and_premium_reservations(
                    chat_reservation, reservation, event
                )
                self._require_settlement(
                    decision,
                    provider_name=result.provider_name,
                    reservation_types=("chat", "premium"),
                )
                inserted = decision.committed
            else:
                inserted = await self._repository.commit_premium_reservation(reservation, event)
        except Exception as error:
            if self._health_registry is not None:
                await self._health_registry.record_database_error(ErrorClassifier.classify(error))
            raise
        if self._health_registry is not None:
            await self._health_registry.record_database_write()
        return inserted

    async def record_failure(
        self,
        *,
        request_id: str,
        user_id: int,
        guild_id: int | None,
        channel_id: int | None,
        modality: str,
        image_count: int,
        provider_name: str,
        model_name: str,
        outcome: str,
        error_category: str,
        duration_ms: int | None,
        reservation: QuotaReservation | None,
        chat_reservation: ChatUsageReservation | None = None,
        admission: UsageAdmissionContext | None = None,
        now_utc: datetime,
    ) -> bool:
        """Write one content-free failed API event after caller-owned cleanup.

        ChatService owns releasing image, premium, and chat holds so each release
        can be attempted independently.  Reservation arguments are retained only
        to preserve the owner/bypass trace in the failure event.
        """
        try:
            usage = ProviderUsage(
                provider_name=provider_name,
                model_name=model_name,
                input_tokens=None,
                output_tokens=None,
                total_tokens=None,
                cached_input_tokens=None,
                image_count=image_count,
                usage_available=False,
            )
            event = UsageEvent(
                request_id=request_id,
                occurred_at_utc=now_utc,
                local_usage_date=self._query_service.local_date(now_utc),
                guild_id=guild_id,
                channel_id=channel_id,
                user_id=user_id,
                provider_name=usage.provider_name,
                model_name=usage.model_name,
                modality=modality,
                image_count=image_count,
                input_tokens=None,
                output_tokens=None,
                total_tokens=None,
                cached_input_tokens=None,
                estimated_cost=None,
                currency=self._settings.pricing.currency,
                outcome=outcome,
                error_category=error_category,
                duration_ms=duration_ms,
                usage_is_estimated=False,
                is_owner=(
                    chat_reservation.is_owner
                    if chat_reservation is not None
                    else bool(admission and admission.is_owner)
                ),
                limit_bypassed=(
                    chat_reservation.limit_bypassed
                    if chat_reservation is not None
                    else bool(admission and admission.limit_bypassed)
                ),
                bypass_reason=(
                    chat_reservation.bypass_reason
                    if chat_reservation is not None and chat_reservation.limit_bypassed
                    else admission.bypass_reason if admission and admission.limit_bypassed else None
                ),
            )
            inserted = await self._repository.insert_event(event)
        except Exception as error:
            if self._health_registry is not None:
                await self._health_registry.record_database_error(
                    ErrorClassifier.classify(error)
                )
            raise
        if self._health_registry is not None:
            await self._health_registry.record_database_write()
        logger.info(
            "Usage event settled request_id=%s user_id=%s guild_id=%s provider=%s "
            "modality=%s image_count=%d outcome=%s error_category=%s duration_ms=%s "
            "usage_event_inserted=%s",
            request_id,
            user_id,
            guild_id,
            provider_name,
            modality,
            image_count,
            outcome,
            error_category,
            duration_ms,
            inserted,
        )
        return inserted

    async def release_reservation(self, reservation: QuotaReservation | None) -> None:
        if reservation is not None:
            try:
                await self._repository.release_reservation(reservation)
            except Exception as error:
                if self._health_registry is not None:
                    await self._health_registry.record_database_error(
                        ErrorClassifier.classify(error)
                    )
                raise

    async def release_chat_usage_reservation(
        self, reservation: ChatUsageReservation | None
    ) -> None:
        if reservation is not None:
            try:
                await self._repository.release_chat_usage_reservation(reservation)
            except Exception as error:
                if self._health_registry is not None:
                    await self._health_registry.record_database_error(ErrorClassifier.classify(error))
                raise

    async def release_premium_reservation(
        self, reservation: PremiumReservation | None
    ) -> None:
        if reservation is not None:
            try:
                await self._repository.release_premium_reservation(reservation)
            except Exception as error:
                if self._health_registry is not None:
                    await self._health_registry.record_database_error(ErrorClassifier.classify(error))
                raise

    def _success_event(
        self,
        *,
        request_id: str,
        user_id: int,
        guild_id: int | None,
        channel_id: int | None,
        modality: str,
        image_count: int,
        result: LLMResult,
        now_utc: datetime,
        chat_reservation: ChatUsageReservation | None = None,
        admission: UsageAdmissionContext | None = None,
    ) -> UsageEvent:
        usage = result.usage
        usage_is_estimated = False
        if not usage.usage_available:
            if chat_reservation is not None:
                usage_is_estimated = True
                estimated_total = (
                    chat_reservation.estimated_input_tokens
                    + chat_reservation.reserved_output_tokens
                )
                usage = ProviderUsage(
                    provider_name=result.provider_name, model_name=result.model_name,
                    input_tokens=chat_reservation.estimated_input_tokens,
                    output_tokens=chat_reservation.reserved_output_tokens,
                    total_tokens=estimated_total, cached_input_tokens=0,
                    image_count=image_count, usage_available=True,
                )
        if result.provider_name in _INTERNAL_ZERO_COST_PROVIDERS:
            estimated_cost = Decimal("0")
        else:
            pricing = self._provider_pricing(result.provider_name)
            if pricing is None:
                raise ValueError("Usage pricing is not configured for this provider.")
            estimated_cost = self._cost_calculator.calculate(usage, pricing)
        return UsageEvent(
            request_id=request_id,
            occurred_at_utc=now_utc,
            local_usage_date=self._query_service.local_date(now_utc),
            guild_id=guild_id,
            channel_id=channel_id,
            user_id=user_id,
            provider_name=result.provider_name,
            model_name=result.model_name,
            modality=modality,
            image_count=image_count,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            estimated_cost=estimated_cost,
            currency=self._settings.pricing.currency,
            outcome="success",
            error_category=None,
            duration_ms=result.duration_ms,
            usage_is_estimated=usage_is_estimated,
            is_owner=(
                chat_reservation.is_owner
                if chat_reservation is not None
                else bool(admission and admission.is_owner)
            ),
            limit_bypassed=(
                chat_reservation.limit_bypassed
                if chat_reservation is not None
                else bool(admission and admission.limit_bypassed)
            ),
            bypass_reason=(
                chat_reservation.bypass_reason
                if chat_reservation is not None and chat_reservation.limit_bypassed
                else admission.bypass_reason if admission and admission.limit_bypassed else None
            ),
        )

    def _provider_pricing(self, provider_name: str) -> ProviderPricing | None:
        return {
            "deepseek": self._settings.pricing.deepseek,
            "qwen_text": self._settings.pricing.qwen_text,
            # Character uses the same existing Qwen account and text price authority.
            "qwen_character": self._settings.pricing.qwen_text,
            "qwen_vision": self._settings.pricing.qwen_vision,
            "openai_gpt": self._settings.pricing.openai_gpt,
        }.get(provider_name)

    @staticmethod
    def _require_settlement(
        decision: ReservationSettlementDecision,
        *,
        provider_name: str,
        reservation_types: tuple[str, ...],
    ) -> None:
        if not decision.committed:
            raise UsageSettlementRejectedError(
                decision,
                provider_name=provider_name,
                reservation_types=reservation_types,
            )


def utc_now() -> datetime:
    """Small injectable seam for all ledger timestamps to remain UTC aware."""
    return datetime.now(tz=timezone.utc)
