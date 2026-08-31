"""Guard-independent usage-query adapter without Discord SQL access."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from services.config_loader import DailyUsageLimitSettings, RateLimitSettings
from services.usage.usage_query_service import (
    QuotaStatus,
    SearchUsageSummary,
    SafetyClassifierUsageSummary,
    UserDailyQuotaSummary,
    UsageQueryService,
    UsageSummary,
    UserUsageSummary,
)


class InvalidUsageDaysError(ValueError):
    """Raised when an administrative user report exceeds its safe date range."""


@dataclass(frozen=True, slots=True)
class QuotaConfigurationStatus:
    """Content-free configuration values visible only behind the admin guard."""

    user_requests_per_minute: int
    user_images_per_minute: int
    user_images_per_day: int
    guild_images_per_day: int
    deepseek_max_concurrent: int
    qwen_text_max_concurrent: int
    qwen_max_concurrent: int
    gpt_max_concurrent: int
    user_gpt_requests_per_minute: int
    cost_limits_enabled: bool
    retention_days: int
    chat_requests_per_user: int
    chat_input_tokens_per_user: int
    chat_output_tokens_per_user: int


class AdminUsageHandler:
    """Use query services only; this handler never holds Discord or SQL objects."""

    def __init__(
        self,
        query_service: UsageQueryService,
        rate_limits: RateLimitSettings,
        *,
        cost_limits_enabled: bool,
        retention_days: int,
        daily_limits: DailyUsageLimitSettings | None = None,
    ) -> None:
        self._query_service = query_service
        self._rate_limits = rate_limits
        self._cost_limits_enabled = cost_limits_enabled
        self._retention_days = retention_days
        self._daily_limits = daily_limits or DailyUsageLimitSettings()

    async def today(
        self, *, local_date: date, guild_id: int | None, provider: str | None
    ) -> UsageSummary:
        return await self._query_service.get_daily_summary(
            local_date, guild_id=guild_id, provider=provider
        )

    async def user(
        self, *, user_id: int, days: int, local_date: date
    ) -> UserUsageSummary:
        if type(days) is not int or not 1 <= days <= 30:
            raise InvalidUsageDaysError("days must be an integer from 1 through 30.")
        return await self._query_service.get_user_summary(
            user_id, local_date - timedelta(days=days - 1), local_date
        )

    async def quota_status(
        self, *, user_id: int, guild_id: int | None, local_date: date
    ) -> QuotaStatus:
        return await self._query_service.get_quota_status(
            user_id, guild_id, local_date
        )

    async def user_daily_quota(
        self, *, user_id: int, local_date: date
    ) -> UserDailyQuotaSummary:
        return await self._query_service.get_user_daily_quota_summary(
            user_id, local_date
        )

    async def search_today(
        self, *, local_date: date, guild_id: int | None
    ) -> SearchUsageSummary:
        return await self._query_service.get_search_daily_summary(
            local_date, guild_id=guild_id
        )

    async def safety_classifier_today(
        self, *, local_date: date, guild_id: int | None
    ) -> SafetyClassifierUsageSummary:
        """Return the isolated classifier-attempt category for admin presentation."""
        return await self._query_service.get_safety_classifier_daily_summary(
            local_date, guild_id=guild_id
        )

    def configuration_status(self) -> QuotaConfigurationStatus:
        return QuotaConfigurationStatus(
            user_requests_per_minute=self._rate_limits.user_requests_per_minute,
            user_images_per_minute=self._rate_limits.user_images_per_minute,
            user_images_per_day=self._rate_limits.user_images_per_day,
            guild_images_per_day=self._rate_limits.guild_images_per_day,
            deepseek_max_concurrent=self._rate_limits.deepseek_max_concurrent,
            qwen_text_max_concurrent=self._rate_limits.qwen_text_max_concurrent,
            qwen_max_concurrent=self._rate_limits.qwen_max_concurrent,
            gpt_max_concurrent=self._rate_limits.gpt_max_concurrent,
            user_gpt_requests_per_minute=self._rate_limits.user_gpt_requests_per_minute,
            cost_limits_enabled=self._cost_limits_enabled,
            retention_days=self._retention_days,
            chat_requests_per_user=self._daily_limits.chat_requests_per_user,
            chat_input_tokens_per_user=self._daily_limits.chat_input_tokens_per_user,
            chat_output_tokens_per_user=self._daily_limits.chat_output_tokens_per_user,
        )

    def current_local_date(self) -> date:
        """Return today's date in the configured usage-ledger timezone."""
        return self._query_service.local_date(datetime.now(timezone.utc))

    @property
    def currency(self) -> str:
        return self._query_service.currency

    @property
    def pricing_configured(self) -> bool:
        return self._query_service.pricing_configured

    async def cleanup(self, *, confirm: bool) -> tuple[int, bool]:
        cutoff = self._query_service.retention_cutoff_date()
        if not confirm:
            return await self._query_service.preview_cleanup_before(cutoff), False
        return await self._query_service.cleanup_before(cutoff), True
