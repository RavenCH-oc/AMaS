"""Value objects intentionally limited to public-status rendering data."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Availability(StrEnum):
    """The only normalized capability states shown in the public message."""

    AVAILABLE = "AVAILABLE"
    DEGRADED = "DEGRADED"
    DISABLED = "DISABLED"
    MAINTENANCE = "MAINTENANCE"


class PublicStatusNote(StrEnum):
    """Fixed, public-safe caveats; no runtime text is admitted here."""

    AVAILABILITY_MAY_VARY = "AVAILABILITY_MAY_VARY"
    SEARCH_MAY_BE_INCONCLUSIVE = "SEARCH_MAY_BE_INCONCLUSIVE"
    DEPLOYMENT_DETAILS_NOT_SHOWN = "DEPLOYMENT_DETAILS_NOT_SHOWN"


@dataclass(frozen=True, slots=True)
class PublicStatusSnapshot:
    """The complete allowlist consumed by the public renderer.

    This model deliberately has no generic metadata, diagnostics, IDs, provider
    descriptors, exceptions, paths, or configuration objects. A renderer can
    receive only these normalized values and fixed public notes.
    """

    service: Availability
    maintenance_active: bool
    conversation: Availability
    natural_invocation: Availability
    reply_to_bot: Availability
    image_understanding: Availability
    web_search: Availability
    sourced_answers: Availability
    durable_memory_enabled: bool
    quota_command: Availability
    notes: tuple[PublicStatusNote, ...]

    def __post_init__(self) -> None:
        for field_name in (
            "service",
            "conversation",
            "natural_invocation",
            "reply_to_bot",
            "image_understanding",
            "web_search",
            "sourced_answers",
            "quota_command",
        ):
            if not isinstance(getattr(self, field_name), Availability):
                raise TypeError(f"{field_name} must be an Availability.")
        if type(self.maintenance_active) is not bool:
            raise TypeError("maintenance_active must be a boolean.")
        if type(self.durable_memory_enabled) is not bool:
            raise TypeError("durable_memory_enabled must be a boolean.")
        if (
            not isinstance(self.notes, tuple)
            or not all(isinstance(note, PublicStatusNote) for note in self.notes)
        ):
            raise TypeError("notes must be a tuple of PublicStatusNote values.")
