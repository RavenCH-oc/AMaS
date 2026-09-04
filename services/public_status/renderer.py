"""Deterministic Discord-safe rendering for the allowlisted public snapshot."""

from __future__ import annotations

from .models import Availability, PublicStatusNote, PublicStatusSnapshot


class PublicStatusRenderer:
    """Render only a PublicStatusSnapshot, never runtime objects."""

    _AVAILABILITY_LABELS = {
        Availability.AVAILABLE: "Available",
        Availability.DEGRADED: "Limited",
        Availability.DISABLED: "Unavailable",
        Availability.MAINTENANCE: "Maintenance",
    }
    _NOTE_LABELS = {
        PublicStatusNote.AVAILABILITY_MAY_VARY: (
            "Availability can vary with maintenance, request limits, and validation."
        ),
        PublicStatusNote.SEARCH_MAY_BE_INCONCLUSIVE: (
            "Search and research can report uncertainty or insufficient evidence."
        ),
        PublicStatusNote.DEPLOYMENT_DETAILS_NOT_SHOWN: (
            "Deployment details are not shown here."
        ),
    }

    def render(self, snapshot: PublicStatusSnapshot) -> str:
        if not isinstance(snapshot, PublicStatusSnapshot):
            raise TypeError("PublicStatusRenderer requires a PublicStatusSnapshot.")
        lines = (
            "AMaS Current Status",
            "",
            f"Service: {self._availability(snapshot.service)}",
            "",
            "Capabilities",
            f"- Conversation: {self._availability(snapshot.conversation)}",
            f"- Name or mention: {self._availability(snapshot.natural_invocation)}",
            f"- Reply to AMaS: {self._availability(snapshot.reply_to_bot)}",
            f"- Images: {self._availability(snapshot.image_understanding)}",
            f"- Web search: {self._availability(snapshot.web_search)}",
            f"- Sourced answers: {self._availability(snapshot.sourced_answers)}",
            (
                "- Conversation memory: "
                f"{'Enabled' if snapshot.durable_memory_enabled else 'Disabled'}"
            ),
            f"- Self-service quota (/quota): {self._availability(snapshot.quota_command)}",
            "",
            "Notes",
            *(f"- {self._NOTE_LABELS[note]}" for note in snapshot.notes),
        )
        rendered = "\n".join(lines)
        if len(rendered) > 1_800:
            raise RuntimeError("Public status rendering exceeded its Discord safety margin.")
        return rendered

    def _availability(self, value: Availability) -> str:
        return self._AVAILABILITY_LABELS[value]
