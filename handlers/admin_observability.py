"""Guard-independent safe health, version and aggregate-error query adapter."""

from services.application.lifecycle import ApplicationLifecycle
from services.observability.health_registry import (
    HealthRegistry,
    HealthSnapshot,
    RecentErrorSummary,
)
from services.usage.sqlite_usage_repository import SQLiteUsageRepository
from services.version_info import VersionInfo, VersionInfoService


class InvalidRecentErrorHoursError(ValueError):
    """Raised when an admin error-summary range is outside the bounded window."""


class AdminObservabilityHandler:
    """Expose read-only, content-free operational summaries to guarded commands."""

    def __init__(
        self,
        registry: HealthRegistry,
        lifecycle: ApplicationLifecycle,
        repository: SQLiteUsageRepository,
        version_service: VersionInfoService,
        *,
        config_schema_version: int,
        text_model: str,
        vision_model: str,
    ) -> None:
        self._registry = registry
        self._lifecycle = lifecycle
        self._repository = repository
        self._version_service = version_service
        self._config_schema_version = config_schema_version
        self._text_model = text_model
        self._vision_model = vision_model

    async def health(self) -> HealthSnapshot:
        return await self._registry.snapshot()

    async def version(self) -> VersionInfo:
        return self._version_service.get(
            config_schema_version=self._config_schema_version,
            usage_db_schema_version=await self._repository.schema_version(),
            text_model=self._text_model,
            vision_model=self._vision_model,
            started_at_utc=self._lifecycle.started_at_utc,
        )

    async def recent_errors(self, *, hours: int) -> tuple[RecentErrorSummary, ...]:
        if type(hours) is not int or not 1 <= hours <= 24:
            raise InvalidRecentErrorHoursError("hours must be an integer from 1 through 24.")
        return await self._registry.recent_errors(hours=hours)
