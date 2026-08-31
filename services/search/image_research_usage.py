"""Content-free accounting for internal image-research model operations."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from uuid import NAMESPACE_URL, uuid5

from services.config_loader import UsageSettings
from services.usage.cost_calculator import CostCalculator
from services.usage.models import (
    ImageResearchUsageEvent,
    LLMResult,
    _WRITABLE_IMAGE_RESEARCH_OPERATIONS_BY_PROVIDER,
)
from services.usage.sqlite_usage_repository import SQLiteUsageRepository
from services.usage.usage_query_service import UsageQueryService


logger = logging.getLogger(__name__)


# A fixed namespace makes replays idempotent without deriving any identity from
# images, prompts, candidate names, URLs, or provider output.
IMAGE_RESEARCH_USAGE_NAMESPACE = NAMESPACE_URL


@dataclass(frozen=True, slots=True)
class ImageResearchExecutionContext:
    """One immutable, request-scoped accounting identity for image research."""

    parent_request_id: str
    guild_id: int | None
    channel_id: int | None
    user_id: int
    started_at_utc: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.parent_request_id, str) or not self.parent_request_id.strip():
            raise ValueError("parent_request_id must be non-blank.")
        for name in ("guild_id", "channel_id"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be positive or None.")
        if type(self.user_id) is not int or self.user_id <= 0:
            raise ValueError("user_id must be positive.")
        if (
            not isinstance(self.started_at_utc, datetime)
            or self.started_at_utc.tzinfo is None
            or self.started_at_utc.utcoffset() is None
        ):
            raise ValueError("started_at_utc must be timezone-aware.")


class ImageResearchUsageRecorder:
    """Record only internal Qwen/DeepSeek image-research calls.

    External Cloud Vision and SerpApi Lens HTTP calls belong to
    ``search_usage_events``.  Final answer generation belongs to
    ``usage_events``.  This class intentionally owns neither of those paths.
    """

    def __init__(
        self,
        repository: SQLiteUsageRepository,
        settings: UsageSettings,
        query_service: UsageQueryService,
        *,
        cost_calculator: CostCalculator | None = None,
    ) -> None:
        self._repository = repository
        self._settings = settings
        self._query_service = query_service
        self._cost_calculator = cost_calculator or CostCalculator()

    async def record(
        self,
        *,
        context: ImageResearchExecutionContext,
        operation_type: str,
        provider_name: str,
        operation_index: int,
        image_count: int,
        visible_text_count: int = 0,
        candidate_count: int = 0,
        query_count: int = 0,
        source_count: int = 0,
        resolution_status: str | None = None,
        consistency_level: str | None = None,
        evidence_status: str | None = None,
        result: LLMResult | None = None,
        outcome: str = "success",
        error_category: str | None = None,
        duration_ms: int | None = None,
    ) -> bool:
        """Best-effort, stable-id recording for one actual internal call."""
        if type(operation_index) is not int or operation_index < 1:
            raise ValueError("operation_index must be positive.")
        try:
            writable_operations = _WRITABLE_IMAGE_RESEARCH_OPERATIONS_BY_PROVIDER.get(
                provider_name
            )
            if writable_operations is None or operation_type not in writable_operations:
                raise ValueError("provider_name and operation_type are not writable.")
            usage = result.usage if result is not None else None
            event = ImageResearchUsageEvent(
                event_id=str(uuid5(
                    IMAGE_RESEARCH_USAGE_NAMESPACE,
                    f"image-research-usage:{context.parent_request_id}:{provider_name}:"
                    f"{operation_type}:{operation_index}",
                )),
                parent_request_id=context.parent_request_id,
                occurred_at_utc=context.started_at_utc,
                local_usage_date=self._query_service.local_date(context.started_at_utc),
                guild_id=context.guild_id,
                channel_id=context.channel_id,
                user_id=context.user_id,
                provider_name=provider_name,
                operation_type=operation_type,
                image_count=image_count,
                visible_text_count=visible_text_count,
                candidate_count=candidate_count,
                query_count=query_count,
                source_count=source_count,
                resolution_status=resolution_status,
                consistency_level=consistency_level,
                evidence_status=evidence_status,
                input_tokens=(
                    usage.input_tokens if usage is not None and usage.usage_available else None
                ),
                output_tokens=(
                    usage.output_tokens if usage is not None and usage.usage_available else None
                ),
                cached_input_tokens=(
                    usage.cached_input_tokens
                    if usage is not None and usage.usage_available else None
                ),
                estimated_cost=self._estimated_cost(provider_name, result),
                currency=self._settings.pricing.currency,
                outcome=outcome,
                error_category=error_category,
                duration_ms=(result.duration_ms if result is not None else duration_ms),
            )
            inserted = await self._repository.insert_image_research_event(event)
            logger.info(
                "Image research internal usage recorded parent_request_id=%s "
                "provider_name=%s operation_type=%s operation_index=%d inserted=%s.",
                context.parent_request_id,
                provider_name,
                operation_type,
                operation_index,
                inserted,
            )
            return inserted
        except Exception as error:
            # A ledger fault must not repeat a provider call or obscure its result.
            logger.critical(
                "Image research usage ledger write failed parent_request_id=%s "
                "provider_name=%s operation_type=%s operation_index=%d "
                "action=record error_type=%s.",
                context.parent_request_id,
                provider_name,
                operation_type,
                operation_index,
                type(error).__name__,
            )
            return False

    def _estimated_cost(
        self, provider_name: str, result: LLMResult | None,
    ):
        if result is None or not result.usage.usage_available:
            return None
        pricing = (
            self._settings.pricing.qwen_vision
            if provider_name == "qwen_vision"
            else self._settings.pricing.deepseek
            if provider_name == "deepseek"
            else None
        )
        return self._cost_calculator.calculate(result.usage, pricing) if pricing else None
