"""Derive a deliberately narrow public projection from local runtime state."""

from __future__ import annotations

from dataclasses import dataclass

from services.maintenance.service import MaintenanceModeService
from services.observability.health_registry import HealthRegistry, ProviderHealth

from .models import Availability, PublicStatusNote, PublicStatusSnapshot


@dataclass(frozen=True, slots=True)
class PublicStatusCapabilities:
    """Boolean capability inputs that are safe to classify for the public view."""

    natural_invocation_enabled: bool
    reply_to_bot_enabled: bool
    image_intake_enabled: bool
    quota_command_enabled: bool

    def __post_init__(self) -> None:
        for field_name in self.__dataclass_fields__:
            if type(getattr(self, field_name)) is not bool:
                raise TypeError(f"{field_name} must be a boolean.")


class PublicStatusProjectionService:
    """Translate local readiness signals into only public normalized outcomes."""

    def __init__(
        self,
        health_registry: HealthRegistry,
        maintenance_service: MaintenanceModeService,
        capabilities: PublicStatusCapabilities,
    ) -> None:
        self._health_registry = health_registry
        self._maintenance_service = maintenance_service
        self._capabilities = capabilities

    async def project(self) -> PublicStatusSnapshot:
        """Read in-memory state only; no provider, network, or storage call occurs."""
        health = await self._health_registry.snapshot()
        maintenance_active = self._maintenance_service.is_active()

        conversation = self._provider_availability(health.deepseek_status)
        image_understanding = self._provider_availability(health.qwen_status)
        web_search = self._search_availability(
            enabled=health.search_status.enabled,
            explicit_command_enabled=health.search_status.explicit_command_enabled,
            policy_initialized=health.search_status.policy_initialized,
            provider_configured=health.search_status.provider_configured,
            provider_initialized=health.search_status.provider_initialized,
            fake_provider_active=health.search_status.fake_provider_active,
            has_recent_failure=health.search_status.last_search_failure_at_utc is not None,
        )
        quota_command = (
            Availability.AVAILABLE
            if self._capabilities.quota_command_enabled and health.database_status.initialized
            else Availability.DEGRADED
            if self._capabilities.quota_command_enabled
            else Availability.DISABLED
        )

        if maintenance_active:
            service = Availability.MAINTENANCE
            conversation = Availability.MAINTENANCE
            image_understanding = self._when_enabled(
                self._capabilities.image_intake_enabled, Availability.MAINTENANCE
            )
            web_search = self._when_enabled(
                health.search_status.enabled
                and health.search_status.explicit_command_enabled,
                Availability.MAINTENANCE,
            )
            quota_command = self._when_enabled(
                self._capabilities.quota_command_enabled, Availability.MAINTENANCE
            )
        else:
            service = (
                Availability.AVAILABLE
                if conversation is Availability.AVAILABLE and health.discord_status.ready
                else Availability.DEGRADED
            )
            image_understanding = self._when_enabled(
                self._capabilities.image_intake_enabled, image_understanding
            )

        natural_invocation = self._dependent_availability(
            self._capabilities.natural_invocation_enabled,
            conversation,
        )
        reply_to_bot = self._dependent_availability(
            self._capabilities.reply_to_bot_enabled,
            conversation,
        )

        return PublicStatusSnapshot(
            service=service,
            maintenance_active=maintenance_active,
            conversation=conversation,
            natural_invocation=natural_invocation,
            reply_to_bot=reply_to_bot,
            image_understanding=image_understanding,
            web_search=web_search,
            sourced_answers=web_search,
            durable_memory_enabled=(
                health.memory_status.enabled and health.memory_status.initialized
            ),
            quota_command=quota_command,
            notes=(
                PublicStatusNote.AVAILABILITY_MAY_VARY,
                PublicStatusNote.SEARCH_MAY_BE_INCONCLUSIVE,
                PublicStatusNote.DEPLOYMENT_DETAILS_NOT_SHOWN,
            ),
        )

    @staticmethod
    def _provider_availability(provider: ProviderHealth) -> Availability:
        if not provider.enabled:
            return Availability.DISABLED
        if not provider.initialized or provider.last_failure_at_utc is not None:
            return Availability.DEGRADED
        return Availability.AVAILABLE

    @staticmethod
    def _search_availability(
        *,
        enabled: bool,
        explicit_command_enabled: bool,
        policy_initialized: bool,
        provider_configured: bool,
        provider_initialized: bool,
        fake_provider_active: bool,
        has_recent_failure: bool,
    ) -> Availability:
        if not enabled or not explicit_command_enabled:
            return Availability.DISABLED
        if (
            not policy_initialized
            or not provider_configured
            or not provider_initialized
            or fake_provider_active
            or has_recent_failure
        ):
            return Availability.DEGRADED
        return Availability.AVAILABLE

    @staticmethod
    def _when_enabled(enabled: bool, available: Availability) -> Availability:
        return available if enabled else Availability.DISABLED

    @staticmethod
    def _dependent_availability(
        enabled: bool, conversation: Availability
    ) -> Availability:
        return conversation if enabled else Availability.DISABLED
