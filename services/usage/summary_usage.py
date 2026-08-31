"""Content-free lifecycle accounting for optional DeepSeek conversation summaries."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from services.config_loader import UsageSettings
from services.observability.error_classifier import ErrorClassifier
from services.observability.health_registry import HealthRegistry

from .cost_calculator import CostCalculator
from .models import (
    LLMResult,
    ProviderUsage,
    SummaryExecutionContext,
    SummaryReservationDecision,
    SummarySettlementDecision,
    SummaryUsageEvent,
    SummaryUsageReservation,
)
from .sqlite_usage_repository import SQLiteUsageRepository
from .usage_query_service import UsageQueryService


logger = logging.getLogger(__name__)


class SummaryUsageAccountingService:
    """Own the isolated summary ledger without changing final-chat accounting.

    Summary calls share DeepSeek token capacity with the final answer, while their
    operation IDs, reservations, and events remain separate because one Discord
    request can legitimately make both calls.
    """

    def __init__(
        self,
        repository: SQLiteUsageRepository,
        settings: UsageSettings,
        query_service: UsageQueryService,
        *,
        cost_calculator: CostCalculator | None = None,
        health_registry: HealthRegistry | None = None,
    ) -> None:
        self._repository = repository
        self._settings = settings
        self._query_service = query_service
        self._cost_calculator = cost_calculator or CostCalculator()
        self._health_registry = health_registry

    async def reserve(
        self,
        *,
        context: SummaryExecutionContext,
        estimated_input_tokens: int,
        reserved_output_tokens: int,
        reservation_ttl_seconds: float,
        reservation_now_utc: datetime | None = None,
    ) -> SummaryReservationDecision:
        """Create an isolated summary hold before an outbound DeepSeek call."""
        admission = context.admission
        try:
            now_utc = reservation_now_utc or datetime.now(timezone.utc)
            if now_utc.tzinfo is None or now_utc.utcoffset() is None:
                raise ValueError("reservation_now_utc must be timezone-aware.")
            limits = self._settings.daily_limits
            global_limits = self._settings.global_limits
            cost_limits = self._settings.cost_limits
            return await self._repository.reserve_summary_usage(
                parent_request_id=context.parent_request_id,
                operation_index=context.operation_index,
                operation_type=context.operation_type,
                now_utc=now_utc,
                local_usage_date=self._query_service.local_date(context.started_at_utc),
                guild_id=context.guild_id,
                channel_id=context.channel_id,
                user_id=context.user_id,
                estimated_input_tokens=estimated_input_tokens,
                reserved_output_tokens=reserved_output_tokens,
                reservation_ttl_seconds=reservation_ttl_seconds,
                user_input_token_limit=limits.chat_input_tokens_per_user,
                user_output_token_limit=limits.chat_output_tokens_per_user,
                global_deepseek_input_limit=global_limits.deepseek_input_tokens_per_day,
                global_deepseek_output_limit=global_limits.deepseek_output_tokens_per_day,
                is_owner=bool(admission and admission.is_owner),
                bypass_user_token_limit=bool(
                    admission and admission.bypass_user_token_limits
                ),
                bypass_user_cost_limit=bool(
                    admission and admission.bypass_user_cost_limits
                ),
                bypass_reason=(admission.bypass_reason if admission else None),
                cost_limits_enabled=cost_limits.enabled,
                user_daily_cost_limit=cost_limits.user_daily_cost,
                guild_daily_cost_limit=cost_limits.guild_daily_cost,
                global_daily_cost_limit=cost_limits.global_daily_cost,
                deepseek_pricing=self._settings.pricing.deepseek,
            )
        except Exception as error:
            await self._safe_record_database_error(error)
            raise

    async def commit_success(
        self,
        *,
        context: SummaryExecutionContext,
        reservation: SummaryUsageReservation,
        result: LLMResult,
        summarized_message_count: int,
    ) -> SummarySettlementDecision:
        """Commit actual (or conservatively estimated) provider usage once."""
        try:
            if not self._is_expected_deepseek_result(result):
                await self.release(reservation)
                logger.critical(
                    "Summary provider identity rejected parent_request_id=%s "
                    "operation_index=%d expected_provider=deepseek "
                    "actual_provider=%s action=identity_rejected.",
                    context.parent_request_id,
                    context.operation_index,
                    self._safe_actual_provider(result),
                )
                return SummarySettlementDecision(False, "provider_identity_mismatch")
            usage = result.usage
            usage_is_estimated = False
            if not usage.usage_available:
                usage_is_estimated = True
                usage = ProviderUsage(
                    provider_name="deepseek",
                    model_name=result.model_name,
                    input_tokens=reservation.estimated_input_tokens,
                    output_tokens=reservation.reserved_output_tokens,
                    total_tokens=(
                        reservation.estimated_input_tokens
                        + reservation.reserved_output_tokens
                    ),
                    cached_input_tokens=None,
                    image_count=0,
                    usage_available=True,
                )
            event = SummaryUsageEvent(
                event_id=f"summary-event:{reservation.operation_id}",
                parent_request_id=context.parent_request_id,
                operation_index=context.operation_index,
                occurred_at_utc=context.started_at_utc,
                local_usage_date=self._query_service.local_date(context.started_at_utc),
                guild_id=context.guild_id,
                channel_id=context.channel_id,
                user_id=context.user_id,
                provider_name="deepseek",
                model_name=result.model_name,
                operation_type=context.operation_type,
                summarized_message_count=summarized_message_count,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                total_tokens=usage.total_tokens,
                cached_input_tokens=usage.cached_input_tokens,
                estimated_cost=self._cost_calculator.calculate(
                    usage, self._settings.pricing.deepseek
                ),
                currency=self._settings.pricing.currency,
                outcome="success",
                error_category=None,
                duration_ms=result.duration_ms,
                usage_is_estimated=usage_is_estimated,
                is_owner=reservation.is_owner,
                limit_bypassed=reservation.limit_bypassed,
                bypass_reason=reservation.bypass_reason,
            )
            try:
                decision = await self._repository.commit_summary_usage_reservation(
                    reservation, event
                )
            except Exception as error:
                await self._safe_record_database_error(error)
                decision = await self._reconcile_success_or_release(
                    reservation, event, "settlement_exception"
                )
            else:
                # A normal negative repository decision can still be the
                # observable aftermath of an ambiguous commit.  Re-read once;
                # do not repeat reconciliation after the exception branch has
                # already performed it.
                if not decision.committed:
                    decision = await self._reconcile_success_or_release(
                        reservation, event, decision.reason
                    )
            if decision.committed:
                await self._safe_record_database_write()
            logger.info(
                "Summary usage settlement parent_request_id=%s operation_index=%d "
                "provider_name=deepseek action=commit_success committed=%s idempotent=%s.",
                context.parent_request_id,
                context.operation_index,
                decision.committed,
                decision.idempotent,
            )
            return decision
        except Exception as error:
            await self._safe_record_database_error(error)
            await self.release(reservation)
            logger.critical(
                "Internal DeepSeek usage ledger write failed parent_request_id=%s "
                "operation_type=%s operation_index=%d "
                "provider_name=deepseek action=commit_success error_type=%s.",
                context.parent_request_id,
                context.operation_type,
                context.operation_index,
                type(error).__name__,
            )
            return SummarySettlementDecision(False, "ledger_error")

    @staticmethod
    def _is_expected_deepseek_result(result: LLMResult) -> bool:
        """Accept only a fully self-consistent, text-only DeepSeek result."""
        usage = result.usage
        return (
            result.provider_name == "deepseek"
            and usage.provider_name == "deepseek"
            and usage.image_count == 0
            and isinstance(result.model_name, str)
            and bool(result.model_name.strip())
            and isinstance(usage.model_name, str)
            and bool(usage.model_name.strip())
            and result.model_name == usage.model_name
        )

    @staticmethod
    def _safe_actual_provider(result: LLMResult) -> str:
        """Return only a bounded provider identifier for diagnostics."""
        values = (result.provider_name, result.usage.provider_name)
        for value in values:
            if isinstance(value, str) and value.strip() and value != "deepseek":
                return value.strip()[:64]
        for value in values:
            if isinstance(value, str) and value.strip():
                return value.strip()[:64]
        return "invalid"

    async def record_failure_and_release(
        self,
        *,
        context: SummaryExecutionContext,
        reservation: SummaryUsageReservation,
        model_name: str,
        summarized_message_count: int,
        outcome: str,
        error_category: str,
        duration_ms: int | None,
    ) -> SummarySettlementDecision:
        """Write an attempted-provider failure and release its token hold."""
        try:
            event = SummaryUsageEvent(
                event_id=f"summary-event:{reservation.operation_id}",
                parent_request_id=context.parent_request_id,
                operation_index=context.operation_index,
                occurred_at_utc=context.started_at_utc,
                local_usage_date=self._query_service.local_date(context.started_at_utc),
                guild_id=context.guild_id,
                channel_id=context.channel_id,
                user_id=context.user_id,
                provider_name="deepseek",
                model_name=model_name,
                operation_type=context.operation_type,
                summarized_message_count=summarized_message_count,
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
                is_owner=reservation.is_owner,
                limit_bypassed=reservation.limit_bypassed,
                bypass_reason=reservation.bypass_reason,
            )
            try:
                decision = await self._repository.record_summary_failure_and_release(
                    reservation, event
                )
            except Exception as error:
                await self._safe_record_database_error(error)
                decision = await self._reconcile_failure_or_release(
                    reservation, event, "settlement_exception"
                )
            else:
                if not decision.committed:
                    decision = await self._reconcile_failure_or_release(
                        reservation, event, decision.reason
                    )
            if decision.committed:
                await self._safe_record_database_write()
            return decision
        except Exception as error:
            await self._safe_record_database_error(error)
            await self.release(reservation)
            logger.critical(
                "Internal DeepSeek usage ledger write failed parent_request_id=%s "
                "operation_type=%s operation_index=%d "
                "provider_name=deepseek action=record_failure error_type=%s.",
                context.parent_request_id,
                context.operation_type,
                context.operation_index,
                type(error).__name__,
            )
            return SummarySettlementDecision(False, "ledger_error")

    async def release(self, reservation: SummaryUsageReservation | None) -> bool:
        """Best-effort release for local admission/circuit/queue rejection."""
        if reservation is None:
            return False
        try:
            decision = await self._repository.release_summary_usage_reservation(
                reservation
            )
            if decision.committed:
                await self._safe_record_database_write()
            return decision.committed
        except Exception as error:
            await self._safe_record_database_error(error)
            logger.critical(
                "Internal DeepSeek usage ledger write failed parent_request_id=%s "
                "provider_name=deepseek action=release error_type=%s.",
                reservation.parent_request_id,
                type(error).__name__,
            )
            return False

    async def _reconcile_success_or_release(
        self,
        reservation: SummaryUsageReservation,
        event: SummaryUsageEvent,
        initial_reason: str | None,
    ) -> SummarySettlementDecision:
        """Resolve an ambiguous success write before releasing a stranded hold."""
        try:
            decision = await self._repository.reconcile_summary_success(
                reservation, event
            )
        except Exception as error:
            await self._safe_record_database_error(error)
            decision = SummarySettlementDecision(False, "reconciliation_error")
        if decision.committed:
            return decision
        await self._release_if_summary_operation_reserved(reservation)
        logger.critical(
            "Summary success settlement unresolved parent_request_id=%s "
            "operation_index=%d action=settlement_reconciliation "
            "initial_reason=%s final_reason=%s.",
            reservation.parent_request_id,
            reservation.operation_index,
            initial_reason or "unknown",
            decision.reason or "unknown",
        )
        return decision

    async def _reconcile_failure_or_release(
        self,
        reservation: SummaryUsageReservation,
        event: SummaryUsageEvent,
        initial_reason: str | None,
    ) -> SummarySettlementDecision:
        """Resolve a possibly committed failure event without duplicating it."""
        try:
            decision = await self._repository.reconcile_summary_failure(
                reservation, event
            )
        except Exception as error:
            await self._safe_record_database_error(error)
            decision = SummarySettlementDecision(False, "reconciliation_error")
        if decision.committed:
            return decision
        await self._release_if_summary_operation_reserved(reservation)
        logger.critical(
            "Summary failure settlement unresolved parent_request_id=%s "
            "operation_index=%d action=failure_reconciliation "
            "initial_reason=%s final_reason=%s.",
            reservation.parent_request_id,
            reservation.operation_index,
            initial_reason or "unknown",
            decision.reason or "unknown",
        )
        return decision

    async def _release_if_summary_operation_reserved(
        self, reservation: SummaryUsageReservation
    ) -> None:
        try:
            stored = await self._repository.get_summary_operation_state(
                reservation.operation_id
            )
        except Exception as error:
            await self._safe_record_database_error(error)
            return
        if stored is not None and stored.state == "reserved":
            await self.release(reservation)

    async def _safe_record_database_write(self) -> None:
        if self._health_registry is None:
            return
        try:
            await self._health_registry.record_database_write()
        except Exception as error:
            self._log_observability_failure("database_write", error)

    async def _safe_record_database_error(self, error: BaseException) -> None:
        if self._health_registry is None:
            return
        try:
            await self._health_registry.record_database_error(
                ErrorClassifier.classify(error)
            )
        except Exception as observability_error:
            self._log_observability_failure("database_error", observability_error)

    @staticmethod
    def _log_observability_failure(component: str, error: BaseException) -> None:
        logger.critical(
            "Summary observability update failed provider=deepseek component=%s "
            "error_type=%s.",
            component,
            type(error).__name__,
        )
