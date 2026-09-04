"""Project in-memory runtime state into the narrow admin-status allowlist."""

from __future__ import annotations

from dataclasses import dataclass

from services.application.lifecycle import ApplicationState
from services.command_metadata import COMMAND_METADATA, HelpVisibility
from services.observability.health_registry import HealthRegistry, HealthSnapshot
from services.public_status.models import Availability, PublicStatusSnapshot
from services.public_status.projection import PublicStatusProjectionService

from .models import (
    AdminAvailability,
    AdminLifecycle,
    AdminStatusSnapshot,
    MaintenanceState,
)


@dataclass(frozen=True, slots=True)
class _CommandCounts:
    """Named, finite command counts used while building the final allowlist."""

    public: int
    admin: int
    executable: int
    admin_help: int
    user_help: int
    internal: int
    legacy: int


class AdminStatusProjectionService:
    """Reuse B1 public status, then add only normalized admin-safe state."""

    def __init__(
        self,
        public_status_projection: PublicStatusProjectionService,
        health_registry: HealthRegistry,
        *,
        character_experience_available: bool,
        user_help_available: bool,
    ) -> None:
        if type(character_experience_available) is not bool:
            raise TypeError("character_experience_available must be a boolean.")
        if type(user_help_available) is not bool:
            raise TypeError("user_help_available must be a boolean.")
        self._public_status_projection = public_status_projection
        self._health_registry = health_registry
        self._character_experience_available = character_experience_available
        self._user_help_available = user_help_available

    async def project(self) -> AdminStatusSnapshot:
        """Read local memory only; source failures become controlled states."""
        public_status = await self._project_public_status()
        health = await self._snapshot_health()
        counts = self._command_counts()

        return AdminStatusSnapshot(
            lifecycle=self._lifecycle(health),
            maintenance=self._maintenance(public_status),
            conversation=self._public_availability(
                None if public_status is None else public_status.conversation
            ),
            character_experience_available=self._character_experience_available,
            image_understanding=self._public_availability(
                None if public_status is None else public_status.image_understanding
            ),
            web_search=self._public_availability(
                None if public_status is None else public_status.web_search
            ),
            sourced_answers=self._public_availability(
                None if public_status is None else public_status.sourced_answers
            ),
            memory_persistence_enabled=(
                False if public_status is None else public_status.durable_memory_enabled
            ),
            quota_surface=self._public_availability(
                None if public_status is None else public_status.quota_command
            ),
            chat_runtime=self._public_availability(
                None if public_status is None else public_status.conversation
            ),
            image_runtime=self._public_availability(
                None if public_status is None else public_status.image_understanding
            ),
            search_runtime=self._public_availability(
                None if public_status is None else public_status.web_search
            ),
            page_research=self._page_research_availability(health),
            durable_memory=self._memory_availability(health),
            usage_quota=self._public_availability(
                None if public_status is None else public_status.quota_command
            ),
            public_status=self._public_availability(
                None if public_status is None else public_status.service
            ),
            user_help=(
                AdminAvailability.HEALTHY
                if self._user_help_available
                else AdminAvailability.UNAVAILABLE
            ),
            public_command_count=counts.public,
            admin_command_count=counts.admin,
            executable_command_count=counts.executable,
            admin_help_visible_count=counts.admin_help,
            user_help_visible_count=counts.user_help,
            internal_only_count=counts.internal,
            legacy_retired_count=counts.legacy,
        )

    async def _project_public_status(self) -> PublicStatusSnapshot | None:
        try:
            return await self._public_status_projection.project()
        except Exception:
            return None

    async def _snapshot_health(self) -> HealthSnapshot | None:
        try:
            return await self._health_registry.snapshot()
        except Exception:
            return None

    @staticmethod
    def _lifecycle(health: HealthSnapshot | None) -> AdminLifecycle:
        if health is None:
            return AdminLifecycle.UNKNOWN
        return {
            ApplicationState.READY: AdminLifecycle.READY,
            ApplicationState.DEGRADED: AdminLifecycle.DEGRADED,
            ApplicationState.STARTING: AdminLifecycle.STARTING,
            ApplicationState.DRAINING: AdminLifecycle.DRAINING,
            ApplicationState.STOPPED: AdminLifecycle.STOPPING,
        }.get(health.application_state, AdminLifecycle.UNKNOWN)

    @staticmethod
    def _maintenance(public_status: PublicStatusSnapshot | None) -> MaintenanceState:
        if public_status is None:
            return MaintenanceState.UNKNOWN
        return (
            MaintenanceState.ACTIVE
            if public_status.maintenance_active
            else MaintenanceState.INACTIVE
        )

    @staticmethod
    def _public_availability(value: Availability | None) -> AdminAvailability:
        return {
            Availability.AVAILABLE: AdminAvailability.HEALTHY,
            Availability.DEGRADED: AdminAvailability.DEGRADED,
            Availability.DISABLED: AdminAvailability.DISABLED,
            Availability.MAINTENANCE: AdminAvailability.DEGRADED,
        }.get(value, AdminAvailability.UNAVAILABLE)

    @staticmethod
    def _page_research_availability(
        health: HealthSnapshot | None,
    ) -> AdminAvailability:
        if health is None:
            return AdminAvailability.UNAVAILABLE
        page = health.page_fetch_status
        if not page.enabled:
            return AdminAvailability.DISABLED
        if not page.initialized:
            return AdminAvailability.UNAVAILABLE
        if page.last_error_category is not None:
            return AdminAvailability.DEGRADED
        return AdminAvailability.HEALTHY

    @staticmethod
    def _memory_availability(health: HealthSnapshot | None) -> AdminAvailability:
        if health is None:
            return AdminAvailability.UNAVAILABLE
        memory = health.memory_status
        if not memory.enabled:
            return AdminAvailability.DISABLED
        if not memory.initialized:
            return AdminAvailability.UNAVAILABLE
        if memory.last_failure_at_utc is not None:
            return AdminAvailability.DEGRADED
        return AdminAvailability.HEALTHY

    @staticmethod
    def _command_counts() -> _CommandCounts:
        """Count only fixed metadata dimensions; no command content is projected."""
        public = sum(
            record.help_visibility is HelpVisibility.USER_HELP
            for record in COMMAND_METADATA
        )
        admin_help = sum(
            record.help_visibility is HelpVisibility.ADMIN_HELP
            for record in COMMAND_METADATA
        )
        user_help = public
        internal = sum(
            record.help_visibility is HelpVisibility.INTERNAL_ONLY
            for record in COMMAND_METADATA
        )
        legacy = sum(
            record.help_visibility is HelpVisibility.LEGACY_RETIRED
            for record in COMMAND_METADATA
        )
        executable = len(COMMAND_METADATA)
        return _CommandCounts(
            public=public,
            admin=executable - public,
            executable=executable,
            admin_help=admin_help,
            user_help=user_help,
            internal=internal,
            legacy=legacy,
        )
