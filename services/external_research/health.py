"""Structural readiness snapshot for future external-research wiring."""

from __future__ import annotations

from dataclasses import dataclass

from .usage import ExternalResearchUsageObservation


@dataclass(frozen=True, slots=True)
class ExternalResearchHealthSnapshot:
    research_provider_configured: bool
    research_adapter_ready: bool
    last_research_outcome: str | None
    last_failure_class: str | None
    last_grounded: bool | None
    last_source_count: int | None
    last_duration_ms: int | None


def external_research_health_snapshot(
    *,
    research_provider_configured: bool,
    research_adapter_ready: bool = True,
    last_observation: ExternalResearchUsageObservation | None = None,
) -> ExternalResearchHealthSnapshot:
    """Build finite health metadata without API calls or retained research content."""

    if type(research_provider_configured) is not bool:
        raise TypeError("research_provider_configured must be a boolean")
    if type(research_adapter_ready) is not bool:
        raise TypeError("research_adapter_ready must be a boolean")
    if last_observation is not None and not isinstance(
        last_observation, ExternalResearchUsageObservation
    ):
        raise TypeError("last_observation must be an ExternalResearchUsageObservation")
    return ExternalResearchHealthSnapshot(
        research_provider_configured=research_provider_configured,
        research_adapter_ready=research_adapter_ready,
        last_research_outcome=(
            last_observation.outcome.value if last_observation is not None else None
        ),
        last_failure_class=(
            last_observation.failure_category if last_observation is not None else None
        ),
        last_grounded=(last_observation.grounded if last_observation is not None else None),
        last_source_count=(
            last_observation.source_count if last_observation is not None else None
        ),
        last_duration_ms=(
            last_observation.duration_ms if last_observation is not None else None
        ),
    )
