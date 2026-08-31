"""Search-decision compatibility without executing research or answer models."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from services.search_decision.models import (
    SearchDecision,
    SearchDecisionMode,
    SearchDecisionReason,
)

from .errors import (
    ExternalResearchEvidenceBudgetError,
    ExternalResearchIntegrationError,
    RequiredExternalResearchError,
)
from .models import ExternalResearchEvidence


class ExternalResearchDisposition(StrEnum):
    NO_EVIDENCE = "no_evidence"
    EVIDENCE_USABLE = "evidence_usable"
    PARAMETRIC_FALLBACK_ALLOWED = "parametric_fallback_allowed"


@dataclass(frozen=True, slots=True)
class ExternalResearchPlan:
    disposition: ExternalResearchDisposition
    evidence: ExternalResearchEvidence | None
    reason: str


def plan_external_research_evidence(
    decision: SearchDecision,
    *,
    evidence: ExternalResearchEvidence | None = None,
    budget_error: ExternalResearchEvidenceBudgetError | None = None,
) -> ExternalResearchPlan:
    """Return future integration semantics without provider or LLM execution."""

    if not isinstance(decision, SearchDecision):
        raise TypeError("decision must be a SearchDecision")
    if evidence is not None and not isinstance(evidence, ExternalResearchEvidence):
        raise TypeError("evidence must be ExternalResearchEvidence or None")
    if budget_error is not None and not isinstance(
        budget_error, ExternalResearchEvidenceBudgetError
    ):
        raise TypeError("budget_error must be ExternalResearchEvidenceBudgetError or None")
    if evidence is not None and budget_error is not None:
        raise ValueError("evidence and budget_error are mutually exclusive")

    if decision.mode is SearchDecisionMode.NO_SEARCH:
        if evidence is not None or budget_error is not None:
            raise ExternalResearchIntegrationError("no_search_with_external_evidence")
        return ExternalResearchPlan(
            disposition=ExternalResearchDisposition.NO_EVIDENCE,
            evidence=None,
            reason="search_not_requested",
        )

    usable = evidence is not None and evidence.usable_grounded
    if decision.mode is SearchDecisionMode.SEARCH_PREFERRED:
        if usable:
            return ExternalResearchPlan(
                disposition=ExternalResearchDisposition.EVIDENCE_USABLE,
                evidence=evidence,
                reason="grounded_evidence_available",
            )
        return ExternalResearchPlan(
            disposition=ExternalResearchDisposition.PARAMETRIC_FALLBACK_ALLOWED,
            evidence=None,
            reason="budget_failure" if budget_error is not None else "no_grounded_evidence",
        )

    if budget_error is not None:
        raise RequiredExternalResearchError("irreducible_budget")
    if not usable:
        raise RequiredExternalResearchError("no_grounded_evidence")
    if (
        SearchDecisionReason.EXPLICIT_VERIFICATION in decision.reason_codes
        and not evidence.sources
    ):
        raise RequiredExternalResearchError("no_source_evidence")
    return ExternalResearchPlan(
        disposition=ExternalResearchDisposition.EVIDENCE_USABLE,
        evidence=evidence,
        reason="grounded_evidence_available",
    )
