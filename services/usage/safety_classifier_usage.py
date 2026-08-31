"""Content-free Usage v5 recorder for DeepSeek safety classifier attempts."""

from __future__ import annotations

import logging

from services.config_loader import DEEPSEEK_FLASH_MODEL, UsageSettings
from services.observability.error_classifier import ErrorClassifier
from services.observability.health_registry import HealthRegistry
from services.safety.classifier_attempt import (
    SafetyClassifierAccountingContext,
    SafetyClassifierAttempt,
)

from .cost_calculator import CostCalculator
from .models import (
    ProviderUsage,
    SafetyClassifierUsageEvent,
    safety_classifier_operation_id,
)
from .sqlite_usage_repository import SQLiteUsageRepository
from .usage_query_service import UsageQueryService


logger = logging.getLogger(__name__)


class SafetyClassifierUsageAccountingService:
    """Persist observed classifier attempts without any quota/reservation side effect."""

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

    async def record(
        self,
        context: SafetyClassifierAccountingContext,
        attempt: SafetyClassifierAttempt,
    ) -> bool:
        """Store one post-attempt row; callers own failure isolation semantics."""
        if not isinstance(context, SafetyClassifierAccountingContext):
            raise TypeError("context must be a SafetyClassifierAccountingContext.")
        if not isinstance(attempt, SafetyClassifierAttempt):
            raise TypeError("attempt must be a SafetyClassifierAttempt.")
        if attempt.attempt_index != context.operation_index:
            raise ValueError("attempt_index must match the accounting context operation_index.")

        event = SafetyClassifierUsageEvent(
            event_id=safety_classifier_operation_id(
                context.request_id, context.operation_index
            ),
            parent_request_id=context.request_id,
            operation_index=context.operation_index,
            occurred_at_utc=context.occurred_at_utc,
            local_usage_date=self._query_service.local_date(context.occurred_at_utc),
            guild_id=context.guild_id,
            channel_id=context.channel_id,
            user_id=context.user_id,
            provider_name=attempt.provider_name,
            model_name=attempt.model_name,
            operation=attempt.operation,
            prompt_version=attempt.prompt_version,
            provider_call_attempted=attempt.provider_call_attempted,
            outcome=attempt.outcome.value,
            error_category=(
                attempt.error_category.value if attempt.error_category is not None else None
            ),
            action=attempt.action.value if attempt.action is not None else None,
            reason=attempt.reason.value if attempt.reason is not None else None,
            input_tokens=attempt.input_tokens,
            output_tokens=attempt.output_tokens,
            total_tokens=attempt.total_tokens,
            cached_input_tokens=attempt.cached_input_tokens,
            estimated_cost=self._estimated_cost(attempt),
            currency=self._settings.pricing.currency,
            duration_ms=attempt.duration_ms,
        )
        try:
            inserted = await self._repository.insert_safety_classifier_event(event)
        except Exception as error:
            await self._safe_record_database_error(error)
            logger.warning(
                "Safety classifier usage ledger write failed provider=%s model=%s "
                "outcome=%s error_type=%s.",
                attempt.provider_name,
                attempt.model_name,
                attempt.outcome.value,
                type(error).__name__,
            )
            raise
        await self._safe_record_database_write()
        logger.info(
            "Safety classifier usage event settled provider=%s model=%s operation=%s "
            "outcome=%s inserted=%s.",
            attempt.provider_name,
            attempt.model_name,
            attempt.operation,
            attempt.outcome.value,
            inserted,
        )
        return inserted

    def _estimated_cost(self, attempt: SafetyClassifierAttempt):
        if attempt.input_tokens is None:
            return None
        if (
            attempt.provider_name != "deepseek"
            or attempt.model_name != DEEPSEEK_FLASH_MODEL
        ):
            return None
        usage = ProviderUsage(
            provider_name=attempt.provider_name,
            model_name=attempt.model_name,
            input_tokens=attempt.input_tokens,
            output_tokens=attempt.output_tokens,
            total_tokens=attempt.total_tokens,
            cached_input_tokens=attempt.cached_input_tokens,
            image_count=0,
            usage_available=True,
        )
        return self._cost_calculator.calculate(usage, self._settings.pricing.deepseek)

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
            await self._health_registry.record_database_error(ErrorClassifier.classify(error))
        except Exception as observability_error:
            self._log_observability_failure("database_error", observability_error)

    @staticmethod
    def _log_observability_failure(component: str, error: BaseException) -> None:
        logger.warning(
            "Safety classifier usage observability update failed component=%s error_type=%s.",
            component,
            type(error).__name__,
        )
