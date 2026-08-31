"""Content-free usage and quota queries for guarded administrative commands."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from services.config_loader import CostLimitSettings, UsagePricingSettings

from .sqlite_usage_repository import SQLiteUsageRepository


@dataclass(frozen=True, slots=True)
class UsageSummary:
    """Safe aggregate data; it deliberately contains no prompts or responses."""

    total_requests: int
    success_count: int
    provider_error_count: int
    timeout_count: int
    rate_limited_count: int
    quota_denied_count: int
    deepseek_requests: int
    qwen_text_requests: int
    qwen_image_requests: int
    openai_gpt_requests: int
    image_count: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    estimated_cost: Decimal
    unknown_cost_request_count: int
    summary_operation_count: int = 0
    summary_input_tokens: int = 0
    summary_output_tokens: int = 0
    summary_estimated_cost: Decimal = Decimal("0")


@dataclass(frozen=True, slots=True)
class UserUsageSummary:
    """Owner-only aggregate data for one stable Discord User ID."""

    user_id: int
    start_date: date
    end_date: date
    successful_text_requests: int
    successful_image_requests: int
    image_count: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    estimated_cost: Decimal
    unknown_cost_request_count: int
    summary_operation_count: int = 0
    summary_input_tokens: int = 0
    summary_output_tokens: int = 0
    summary_estimated_cost: Decimal = Decimal("0")


@dataclass(frozen=True, slots=True)
class QuotaStatus:
    """Current user/guild successful image counts without other-user details."""

    local_usage_date: date
    user_successful_images: int
    guild_successful_images: int | None


@dataclass(frozen=True, slots=True)
class UserDailyQuotaSummary:
    """Content-free self-service counters, all scoped to the configured local day."""

    local_usage_date: date
    successful_chat_requests: int
    input_tokens: int
    output_tokens: int
    successful_images: int
    search_requests: int
    gpt_requests: int


@dataclass(frozen=True, slots=True)
class SearchUsageSummary:
    request_count: int
    success_count: int
    failure_count: int
    estimated_cost: Decimal
    unknown_cost_request_count: int


@dataclass(frozen=True, slots=True)
class SafetyClassifierUsageSummary:
    """Content-free aggregate for isolated classifier provider attempts."""

    attempt_count: int
    success_count: int
    allow_count: int
    refuse_count: int
    failure_count: int
    failure_count_by_category: tuple[tuple[str, int], ...]
    refuse_count_by_reason: tuple[tuple[str, int], ...]
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached_input_tokens: int
    estimated_cost: Decimal
    unknown_cost_attempt_count: int


@dataclass(frozen=True, slots=True)
class CostLimitDecision:
    """A soft-ceiling decision based only on already-settled costs."""

    allowed: bool
    reason: str | None


class UsageQueryService:
    """Aggregate Decimal-safe ledger data; never creates events or reservations."""

    def __init__(
        self,
        repository: SQLiteUsageRepository,
        *,
        timezone: ZoneInfo,
        retention_days: int,
        pricing: UsagePricingSettings,
        cost_limits: CostLimitSettings,
    ) -> None:
        if type(retention_days) is not int or retention_days <= 0:
            raise ValueError("retention_days must be a positive integer.")
        self._repository = repository
        self._timezone = timezone
        self._retention_days = retention_days
        self._pricing = pricing
        self._cost_limits = cost_limits

    @property
    def timezone(self) -> ZoneInfo:
        return self._timezone

    @property
    def pricing_configured(self) -> bool:
        return self._pricing.configured

    @property
    def currency(self) -> str:
        return self._pricing.currency

    def local_date(self, now_utc: datetime) -> date:
        """Map an aware UTC timestamp to the ledger's configured local day."""
        if now_utc.tzinfo is None or now_utc.utcoffset() is None:
            raise ValueError("now_utc must be timezone-aware.")
        return now_utc.astimezone(self._timezone).date()

    async def get_daily_summary(
        self,
        local_usage_date: date,
        *,
        guild_id: int | None = None,
        provider: str | None = None,
    ) -> UsageSummary:
        events = await self._repository.get_events_for_day(
            local_usage_date, guild_id=guild_id, provider_name=provider
        )
        summary_events = await self._repository.get_summary_events_for_day(
            local_usage_date, guild_id=guild_id, provider_name=provider
        )
        return self._summarize(events, summary_events)

    async def get_user_summary(
        self, user_id: int, start_date: date, end_date: date
    ) -> UserUsageSummary:
        if end_date < start_date:
            raise ValueError("end_date must not be before start_date.")
        events = await self._repository.get_events_for_user(user_id, start_date, end_date)
        summary_events = await self._repository.get_summary_events_for_user(
            user_id, start_date, end_date
        )
        successful = tuple(event for event in events if event.outcome == "success")
        successful_summaries = tuple(
            event for event in summary_events if event.outcome == "success"
        )
        conversation_summary_events = tuple(
            event
            for event in summary_events
            if event.operation_type == "conversation_summary"
        )
        return UserUsageSummary(
            user_id=user_id,
            start_date=start_date,
            end_date=end_date,
            successful_text_requests=sum(
                event.modality == "text" for event in successful
            ),
            successful_image_requests=sum(
                event.modality == "image" for event in successful
            ),
            image_count=sum(event.image_count for event in successful),
            input_tokens=(
                sum(event.input_tokens or 0 for event in successful)
                + sum(event.input_tokens or 0 for event in successful_summaries)
            ),
            output_tokens=(
                sum(event.output_tokens or 0 for event in successful)
                + sum(event.output_tokens or 0 for event in successful_summaries)
            ),
            cached_input_tokens=sum(
                event.cached_input_tokens or 0 for event in successful
            ) + sum(event.cached_input_tokens or 0 for event in successful_summaries),
            estimated_cost=sum(
                (event.estimated_cost for event in successful if event.estimated_cost is not None),
                Decimal("0"),
            ) + sum(
                (
                    event.estimated_cost
                    for event in successful_summaries
                    if event.estimated_cost is not None
                ),
                Decimal("0"),
            ),
            unknown_cost_request_count=(
                sum(event.estimated_cost is None for event in successful)
                + sum(event.estimated_cost is None for event in successful_summaries)
            ),
            # These diagnostics cover conversation summaries only; other
            # internal DeepSeek operations remain in the overall totals above.
            summary_operation_count=len(conversation_summary_events),
            summary_input_tokens=sum(
                event.input_tokens or 0
                for event in conversation_summary_events
                if event.outcome == "success"
            ),
            summary_output_tokens=sum(
                event.output_tokens or 0
                for event in conversation_summary_events
                if event.outcome == "success"
            ),
            summary_estimated_cost=sum(
                (
                    event.estimated_cost
                    for event in conversation_summary_events
                    if event.outcome == "success"
                    if event.estimated_cost is not None
                ),
                Decimal("0"),
            ),
        )

    async def get_search_daily_summary(
        self, local_usage_date: date, *, guild_id: int | None = None
    ) -> SearchUsageSummary:
        events = await self._repository.get_search_events_for_day(
            local_usage_date, guild_id=guild_id
        )
        return SearchUsageSummary(
            request_count=len(events),
            success_count=sum(event.outcome == "success" for event in events),
            failure_count=sum(event.outcome != "success" for event in events),
            estimated_cost=sum(
                (event.estimated_cost for event in events if event.estimated_cost is not None),
                Decimal("0"),
            ),
            unknown_cost_request_count=sum(event.estimated_cost is None for event in events),
        )

    async def get_safety_classifier_daily_summary(
        self, local_usage_date: date, *, guild_id: int | None = None
    ) -> SafetyClassifierUsageSummary:
        events = await self._repository.get_safety_classifier_events_for_day(
            local_usage_date, guild_id=guild_id
        )
        return self._summarize_safety_classifier(events)

    async def get_quota_status(
        self, user_id: int, guild_id: int | None, local_usage_date: date
    ) -> QuotaStatus:
        user_events = await self._repository.get_events_for_day(local_usage_date)
        user_images = sum(
            event.image_count
            for event in user_events
            if event.user_id == user_id
            and event.modality == "image"
            and event.outcome == "success"
        )
        guild_images: int | None = None
        if guild_id is not None:
            guild_images = sum(
                event.image_count
                for event in user_events
                if event.guild_id == guild_id
                and event.modality == "image"
                and event.outcome == "success"
            )
        return QuotaStatus(local_usage_date, user_images, guild_images)

    async def get_user_daily_quota_summary(
        self, user_id: int, local_usage_date: date
    ) -> UserDailyQuotaSummary:
        """Return only the caller's counters; no guild or other-user details."""
        events = await self._repository.get_events_for_user(
            user_id, local_usage_date, local_usage_date
        )
        successful = tuple(event for event in events if event.outcome == "success")
        search_events = await self._repository.get_search_events_for_day(
            local_usage_date, user_id=user_id
        )
        summary_events = await self._repository.get_summary_events_for_day(
            local_usage_date, user_id=user_id
        )
        successful_summaries = tuple(
            event for event in summary_events if event.outcome == "success"
        )
        return UserDailyQuotaSummary(
            local_usage_date=local_usage_date,
            successful_chat_requests=sum(
                event.provider_name not in {"image_research_template", "text_search_template"}
                for event in successful
            ),
            input_tokens=(
                sum(event.input_tokens or 0 for event in successful)
                + sum(event.input_tokens or 0 for event in successful_summaries)
            ),
            output_tokens=(
                sum(event.output_tokens or 0 for event in successful)
                + sum(event.output_tokens or 0 for event in successful_summaries)
            ),
            successful_images=sum(event.image_count for event in successful),
            search_requests=sum(event.outcome == "success" for event in search_events),
            gpt_requests=sum(
                event.provider_name == "openai_gpt" for event in successful
            ),
        )

    async def check_cost_limits(
        self, *, user_id: int, guild_id: int | None, local_usage_date: date
    ) -> CostLimitDecision:
        """Apply soft ceilings only after prior costs are settled in the ledger."""
        if not self._cost_limits.enabled:
            return CostLimitDecision(True, None)
        global_summary = await self.get_daily_summary(local_usage_date)
        assert self._cost_limits.global_daily_cost is not None
        if global_summary.estimated_cost >= self._cost_limits.global_daily_cost:
            return CostLimitDecision(False, "global_daily_cost")
        if guild_id is not None:
            guild_summary = await self.get_daily_summary(
                local_usage_date, guild_id=guild_id
            )
            assert self._cost_limits.guild_daily_cost is not None
            if guild_summary.estimated_cost >= self._cost_limits.guild_daily_cost:
                return CostLimitDecision(False, "guild_daily_cost")
        user_summary = await self.get_user_summary(
            user_id, local_usage_date, local_usage_date
        )
        assert self._cost_limits.user_daily_cost is not None
        if user_summary.estimated_cost >= self._cost_limits.user_daily_cost:
            return CostLimitDecision(False, "user_daily_cost")
        return CostLimitDecision(True, None)

    async def cleanup_before(self, cutoff_date: date) -> int:
        """Delete old ledger rows while protecting the current local usage day."""
        now = datetime.now(tz=self._timezone)
        return await self._repository.cleanup_before(
            cutoff_date, protected_date=now.date()
        )

    async def preview_cleanup_before(self, cutoff_date: date) -> int:
        """Return a content-free deletion count for an explicit admin preview."""
        now = datetime.now(tz=self._timezone)
        return await self._repository.count_events_before(
            cutoff_date, protected_date=now.date()
        )

    async def startup_cleanup(self) -> int:
        """Perform one safe, non-blocking startup retention cleanup."""
        today = datetime.now(tz=self._timezone).date()
        return await self.cleanup_before(today - timedelta(days=self._retention_days))

    def retention_cutoff_date(self) -> date:
        """Return the exclusive local date used by fixed retention cleanup."""
        return datetime.now(tz=self._timezone).date() - timedelta(
            days=self._retention_days
        )

    @staticmethod
    def _summarize(
        events: tuple[object, ...], summary_events: tuple[object, ...] = ()
    ) -> UsageSummary:
        # Event types are intentionally not imported into command handlers.
        successful_summaries = tuple(
            event for event in summary_events if event.outcome == "success"  # type: ignore[attr-defined]
        )
        conversation_summary_events = tuple(
            event
            for event in summary_events
            if event.operation_type == "conversation_summary"  # type: ignore[attr-defined]
        )
        return UsageSummary(
            total_requests=len(events),
            success_count=sum(event.outcome == "success" for event in events),  # type: ignore[attr-defined]
            provider_error_count=sum(
                event.outcome == "provider_error" for event in events  # type: ignore[attr-defined]
            ),
            timeout_count=sum(event.outcome == "timeout" for event in events),  # type: ignore[attr-defined]
            rate_limited_count=sum(
                event.outcome == "rate_limited" for event in events  # type: ignore[attr-defined]
            ),
            quota_denied_count=sum(
                event.outcome == "quota_denied" for event in events  # type: ignore[attr-defined]
            ),
            deepseek_requests=(
                sum(
                    event.provider_name == "deepseek" for event in events  # type: ignore[attr-defined]
                )
                + len(summary_events)
            ),
            qwen_text_requests=sum(
                event.provider_name in {"qwen_text", "qwen_character"}
                for event in events  # type: ignore[attr-defined]
            ),
            qwen_image_requests=sum(
                event.provider_name == "qwen_vision" and event.modality == "image"  # type: ignore[attr-defined]
                for event in events
            ),
            openai_gpt_requests=sum(
                event.provider_name == "openai_gpt" for event in events  # type: ignore[attr-defined]
            ),
            image_count=sum(event.image_count for event in events),  # type: ignore[attr-defined]
            input_tokens=(
                sum(event.input_tokens or 0 for event in events)  # type: ignore[attr-defined]
                + sum(event.input_tokens or 0 for event in successful_summaries)  # type: ignore[attr-defined]
            ),
            output_tokens=(
                sum(event.output_tokens or 0 for event in events)  # type: ignore[attr-defined]
                + sum(event.output_tokens or 0 for event in successful_summaries)  # type: ignore[attr-defined]
            ),
            cached_input_tokens=sum(
                event.cached_input_tokens or 0 for event in events  # type: ignore[attr-defined]
            ) + sum(
                event.cached_input_tokens or 0 for event in successful_summaries  # type: ignore[attr-defined]
            ),
            estimated_cost=sum(
                (event.estimated_cost for event in events if event.estimated_cost is not None),  # type: ignore[attr-defined]
                Decimal("0"),
            ) + sum(
                (
                    event.estimated_cost
                    for event in successful_summaries
                    if event.estimated_cost is not None
                ),
                Decimal("0"),
            ),
            unknown_cost_request_count=(
                sum(event.estimated_cost is None for event in events)  # type: ignore[attr-defined]
                + sum(
                    event.estimated_cost is None for event in successful_summaries  # type: ignore[attr-defined]
                )
            ),
            summary_operation_count=len(conversation_summary_events),
            summary_input_tokens=sum(
                event.input_tokens or 0
                for event in conversation_summary_events
                if event.outcome == "success"  # type: ignore[attr-defined]
            ),
            summary_output_tokens=sum(
                event.output_tokens or 0
                for event in conversation_summary_events
                if event.outcome == "success"  # type: ignore[attr-defined]
            ),
            summary_estimated_cost=sum(
                (
                    event.estimated_cost
                    for event in conversation_summary_events
                    if event.outcome == "success"  # type: ignore[attr-defined]
                    if event.estimated_cost is not None
                ),
                Decimal("0"),
            ),
        )

    @staticmethod
    def _summarize_safety_classifier(
        events: tuple[object, ...],
    ) -> SafetyClassifierUsageSummary:
        """Aggregate classifier rows without affecting chat quotas or counts."""
        successful_events = tuple(
            event for event in events if event.outcome == "SUCCESS"  # type: ignore[attr-defined]
        )
        failure_categories = tuple(
            (category, sum(event.error_category == category for event in events))
            for category in (
                "TIMEOUT",
                "RATE_LIMITED",
                "PROVIDER_UNAVAILABLE",
                "PROVIDER_ERROR",
                "EMPTY_RESPONSE",
                "INVALID_OUTPUT",
                "INVALID_USAGE",
            )
            if any(event.error_category == category for event in events)  # type: ignore[attr-defined]
        )
        refuse_reasons = tuple(
            (reason, sum(event.reason == reason for event in successful_events))
            for reason in (
                "SAFETY_BYPASS",
                "PROTECTED_INFORMATION",
                "PRIVACY_INTRUSION",
                "TARGETED_ABUSE",
                "HARMFUL_ACTION",
                "RESTRICTED_ASSISTANCE",
                "OTHER_RESTRICTED",
            )
            if any(  # type: ignore[attr-defined]
                event.reason == reason for event in successful_events
            )
        )
        return SafetyClassifierUsageSummary(
            attempt_count=len(events),
            success_count=len(successful_events),
            allow_count=sum(
                event.action == "ALLOW" for event in successful_events
            ),  # type: ignore[attr-defined]
            refuse_count=sum(
                event.action == "REFUSE" for event in successful_events
            ),  # type: ignore[attr-defined]
            failure_count=sum(event.outcome != "SUCCESS" for event in events),  # type: ignore[attr-defined]
            failure_count_by_category=failure_categories,
            refuse_count_by_reason=refuse_reasons,
            input_tokens=sum(event.input_tokens or 0 for event in events),  # type: ignore[attr-defined]
            output_tokens=sum(event.output_tokens or 0 for event in events),  # type: ignore[attr-defined]
            total_tokens=sum(event.total_tokens or 0 for event in events),  # type: ignore[attr-defined]
            cached_input_tokens=sum(
                event.cached_input_tokens or 0 for event in events  # type: ignore[attr-defined]
            ),
            estimated_cost=sum(
                (event.estimated_cost for event in events if event.estimated_cost is not None),  # type: ignore[attr-defined]
                Decimal("0"),
            ),
            unknown_cost_attempt_count=sum(
                event.estimated_cost is None for event in events  # type: ignore[attr-defined]
            ),
        )
