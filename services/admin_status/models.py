"""Immutable allowlist for the administrative runtime-status surface."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class AdminLifecycle(StrEnum):
    """Small, normalized process lifecycle vocabulary."""

    READY = "READY"
    DEGRADED = "DEGRADED"
    STARTING = "STARTING"
    DRAINING = "DRAINING"
    STOPPING = "STOPPING"
    UNKNOWN = "UNKNOWN"


class MaintenanceState(StrEnum):
    """Controlled maintenance status without actor or transition details."""

    ACTIVE = "ACTIVE"
    INACTIVE = "INACTIVE"
    UNKNOWN = "UNKNOWN"


class AdminAvailability(StrEnum):
    """The only normalized subsystem/capability states rendered to admins."""

    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    DISABLED = "DISABLED"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True, slots=True)
class AdminStatusSnapshot:
    """Complete, immutable allowlist consumed by ``AdminStatusRenderer`` only.

    This deliberately contains no generic metadata bag, identifiers, provider or
    model identity, configuration, paths, raw failures, or deployment details.
    """

    lifecycle: AdminLifecycle
    maintenance: MaintenanceState
    conversation: AdminAvailability
    character_experience_available: bool
    image_understanding: AdminAvailability
    web_search: AdminAvailability
    sourced_answers: AdminAvailability
    memory_persistence_enabled: bool
    quota_surface: AdminAvailability
    chat_runtime: AdminAvailability
    image_runtime: AdminAvailability
    search_runtime: AdminAvailability
    page_research: AdminAvailability
    durable_memory: AdminAvailability
    usage_quota: AdminAvailability
    public_status: AdminAvailability
    user_help: AdminAvailability
    public_command_count: int
    admin_command_count: int
    executable_command_count: int
    admin_help_visible_count: int
    user_help_visible_count: int
    internal_only_count: int
    legacy_retired_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.lifecycle, AdminLifecycle):
            raise TypeError("lifecycle must be an AdminLifecycle.")
        if not isinstance(self.maintenance, MaintenanceState):
            raise TypeError("maintenance must be a MaintenanceState.")
        for field_name in (
            "conversation",
            "image_understanding",
            "web_search",
            "sourced_answers",
            "quota_surface",
            "chat_runtime",
            "image_runtime",
            "search_runtime",
            "page_research",
            "durable_memory",
            "usage_quota",
            "public_status",
            "user_help",
        ):
            if not isinstance(getattr(self, field_name), AdminAvailability):
                raise TypeError(f"{field_name} must be an AdminAvailability.")
        for field_name in (
            "character_experience_available",
            "memory_persistence_enabled",
        ):
            if type(getattr(self, field_name)) is not bool:
                raise TypeError(f"{field_name} must be a boolean.")
        for field_name in (
            "public_command_count",
            "admin_command_count",
            "executable_command_count",
            "admin_help_visible_count",
            "user_help_visible_count",
            "internal_only_count",
            "legacy_retired_count",
        ):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise TypeError(f"{field_name} must be a non-negative integer.")
