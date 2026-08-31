"""Content-free operation observations pending a compatible usage ledger."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Protocol

from services.research import ResearchResult

USAGE_INTEGRATION = "DEFERRED_SCHEMA_CONSTRAINT"
USAGE_SCHEMA_CONSTRAINT = (
    "usage_events has no operation field; search_usage_events has no model/token fields "
    "and enforces a closed provider/operation matrix"
)
REQUEST_LEVEL_QUOTA_POLICY = (
    "one_user_request_one_reservation; classifier_and_research_are_child_observations"
)

_SAFE_CATEGORY = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")


class ExternalResearchOperation(StrEnum):
    SEARCH_DECISION_CLASSIFICATION = "search_decision_classification"
    EXTERNAL_RESEARCH = "external_research"


class ExternalResearchUsageOutcome(StrEnum):
    SUCCESS = "success"
    PROVIDER_ERROR = "provider_error"
    TIMEOUT = "timeout"
    RATE_LIMITED = "rate_limited"
    VALIDATION_ERROR = "validation_error"


class SearchDecisionObservationLike(Protocol):
    provider_name: str
    model_name: str
    duration_ms: int
    input_tokens: int | None
    output_tokens: int | None
    cached_input_tokens: int | None
    total_tokens: int | None


@dataclass(frozen=True, slots=True)
class ExternalResearchUsageObservation:
    """One content-free internal operation record; it is not persisted in 7D."""

    operation: ExternalResearchOperation
    provider: str
    model: str
    duration_ms: int | None
    input_tokens: int | None
    output_tokens: int | None
    cached_input_tokens: int | None
    total_tokens: int | None
    search_query_count: int
    source_count: int
    citation_count: int
    search_used: bool
    grounded: bool
    outcome: ExternalResearchUsageOutcome
    failure_category: str | None = None
    provider_request_count: int = 1
    cost_status: str = "not_calculated"

    def __post_init__(self) -> None:
        if not isinstance(self.operation, ExternalResearchOperation):
            raise TypeError("operation must be an ExternalResearchOperation")
        for name in ("provider", "model"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-blank string")
        for name in (
            "duration_ms",
            "input_tokens",
            "output_tokens",
            "cached_input_tokens",
            "total_tokens",
        ):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a non-negative integer or None")
        for name in ("search_query_count", "source_count", "citation_count"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if type(self.search_used) is not bool or type(self.grounded) is not bool:
            raise TypeError("search_used and grounded must be booleans")
        if not isinstance(self.outcome, ExternalResearchUsageOutcome):
            raise TypeError("outcome must be an ExternalResearchUsageOutcome")
        if self.failure_category is not None and not _SAFE_CATEGORY.fullmatch(
            self.failure_category
        ):
            raise ValueError("failure_category must be a bounded structural identifier")
        if self.provider_request_count != 1:
            raise ValueError("one observation represents exactly one provider request")
        if self.cost_status != "not_calculated":
            raise ValueError("7D does not calculate monetary provider cost")

    @classmethod
    def from_research_result(
        cls,
        result: ResearchResult,
        *,
        duration_ms: int | None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cached_input_tokens: int | None = None,
        total_tokens: int | None = None,
    ) -> ExternalResearchUsageObservation:
        if not isinstance(result, ResearchResult):
            raise TypeError("result must be a ResearchResult")
        return cls(
            operation=ExternalResearchOperation.EXTERNAL_RESEARCH,
            provider=result.provider,
            model=result.model,
            duration_ms=duration_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input_tokens,
            total_tokens=total_tokens,
            search_query_count=len(result.search_queries),
            source_count=len(result.sources),
            citation_count=len(result.citations),
            search_used=result.search_used,
            grounded=result.grounded,
            outcome=ExternalResearchUsageOutcome.SUCCESS,
        )

    @classmethod
    def from_search_decision_observation(
        cls, observation: SearchDecisionObservationLike
    ) -> ExternalResearchUsageObservation:
        return cls(
            operation=ExternalResearchOperation.SEARCH_DECISION_CLASSIFICATION,
            provider=observation.provider_name,
            model=observation.model_name,
            duration_ms=observation.duration_ms,
            input_tokens=observation.input_tokens,
            output_tokens=observation.output_tokens,
            cached_input_tokens=observation.cached_input_tokens,
            total_tokens=observation.total_tokens,
            search_query_count=0,
            source_count=0,
            citation_count=0,
            search_used=False,
            grounded=False,
            outcome=ExternalResearchUsageOutcome.SUCCESS,
        )

    def to_structural_record(self) -> dict[str, object]:
        """Return only bounded counts/identities suitable for future persistence."""

        record = asdict(self)
        record["operation"] = self.operation.value
        record["outcome"] = self.outcome.value
        return record
