"""Request-local text-research coordination for the future chat seam.

The coordinator owns policy ordering only.  It does not know Discord, legacy
search evidence contracts, provider SDK objects, or final-answer generation.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from services.research import ResearchError, ResearchRequest, ResearchService
from services.search_decision import (
    RequiredSearchQueryResolutionError,
    SearchDecision,
    SearchDecisionInput,
    SearchDecisionMode,
    SearchDecisionPolicy,
)

from .adapter import ExternalResearchEvidenceAdapter
from .budget import ExternalResearchBudgetResult, ExternalResearchEvidenceBudgeter
from .errors import (
    ExternalResearchEvidenceAdapterError,
    ExternalResearchEvidenceBudgetError,
    RequiredExternalResearchError,
)
from .outcome import (
    ExternalResearchDisposition,
    ExternalResearchPlan,
    plan_external_research_evidence,
)
from .usage import ExternalResearchUsageObservation

logger = logging.getLogger(__name__)


class TextResearchRuntimeDisposition(StrEnum):
    """Safe application-facing result categories for one text request."""

    NO_RESEARCH = "no_research"
    EVIDENCE_AVAILABLE = "evidence_available"
    PARAMETRIC_FALLBACK = "parametric_fallback"
    REQUIRED_RESEARCH_FAILED = "required_research_failed"


@dataclass(frozen=True, slots=True)
class TextResearchCoordinationResult:
    """One bounded result with no provider response or user content."""

    disposition: TextResearchRuntimeDisposition
    decision: SearchDecision | None
    plan: ExternalResearchPlan | None
    budget_result: ExternalResearchBudgetResult | None
    failure_category: str | None
    usage_observations: tuple[ExternalResearchUsageObservation, ...] = ()

    @property
    def rendered_evidence(self) -> str | None:
        return (
            self.budget_result.rendered_text
            if self.budget_result is not None
            else None
        )

    @property
    def research_performed(self) -> bool:
        return any(
            observation.operation.value == "external_research"
            for observation in self.usage_observations
        )


class TextResearchCoordinator:
    """Execute decision then at most one research call for text-only requests."""

    def __init__(
        self,
        decision_policy: SearchDecisionPolicy,
        research_service: ResearchService,
        budgeter: ExternalResearchEvidenceBudgeter,
        *,
        decision_observation_getter: Callable[[], object | None] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(decision_policy, SearchDecisionPolicy):
            raise TypeError("decision_policy must be SearchDecisionPolicy")
        if not isinstance(research_service, ResearchService):
            raise TypeError("research_service must be ResearchService")
        if not isinstance(budgeter, ExternalResearchEvidenceBudgeter):
            raise TypeError("budgeter must be ExternalResearchEvidenceBudgeter")
        if decision_observation_getter is not None and not callable(
            decision_observation_getter
        ):
            raise TypeError("decision_observation_getter must be callable or None")
        if not callable(monotonic):
            raise TypeError("monotonic must be callable")
        self._decision_policy = decision_policy
        self._research_service = research_service
        self._budgeter = budgeter
        self._decision_observation_getter = decision_observation_getter
        self._monotonic = monotonic

    async def coordinate(
        self, decision_input: SearchDecisionInput
    ) -> TextResearchCoordinationResult:
        if not isinstance(decision_input, SearchDecisionInput):
            raise TypeError("decision_input must be SearchDecisionInput")

        try:
            decision = await self._decision_policy.decide(decision_input)
        except RequiredSearchQueryResolutionError as error:
            return self._required_failure(
                decision=None,
                failure_category=f"query_resolution_{error.reason}",
                observations=(),
            )

        observations = self._decision_observations()
        if decision.mode is SearchDecisionMode.NO_SEARCH:
            plan = plan_external_research_evidence(decision)
            return self._result(
                TextResearchRuntimeDisposition.NO_RESEARCH,
                decision=decision,
                plan=plan,
                observations=observations,
            )

        assert decision.standalone_query is not None
        started = self._monotonic()
        try:
            research_result = await self._research_service.research(
                ResearchRequest(original_query=decision.standalone_query)
            )
        except ResearchError as error:
            failure = f"research_{error.failure_class.value}"
            return self._research_failure(
                decision,
                failure_category=failure,
                observations=observations,
            )

        duration_ms = max(0, round((self._monotonic() - started) * 1000))
        observations = (
            *observations,
            ExternalResearchUsageObservation.from_research_result(
                research_result,
                duration_ms=duration_ms,
            ),
        )
        try:
            evidence = ExternalResearchEvidenceAdapter.from_research_result(
                research_result
            )
        except ExternalResearchEvidenceAdapterError:
            return self._research_failure(
                decision,
                failure_category="evidence_adapter_validation",
                observations=observations,
            )

        try:
            budget_result = self._budgeter.fit(evidence)
        except ExternalResearchEvidenceBudgetError as error:
            try:
                plan = plan_external_research_evidence(
                    decision,
                    budget_error=error,
                )
            except RequiredExternalResearchError as required_error:
                return self._required_failure(
                    decision=decision,
                    failure_category=required_error.reason,
                    observations=observations,
                )
            return self._result(
                TextResearchRuntimeDisposition.PARAMETRIC_FALLBACK,
                decision=decision,
                plan=plan,
                failure_category="irreducible_budget",
                observations=observations,
            )

        try:
            plan = plan_external_research_evidence(
                decision,
                evidence=budget_result.evidence,
            )
        except RequiredExternalResearchError as error:
            return self._required_failure(
                decision=decision,
                failure_category=error.reason,
                observations=observations,
            )
        if plan.disposition is ExternalResearchDisposition.PARAMETRIC_FALLBACK_ALLOWED:
            return self._result(
                TextResearchRuntimeDisposition.PARAMETRIC_FALLBACK,
                decision=decision,
                plan=plan,
                failure_category=plan.reason,
                observations=observations,
            )
        return self._result(
            TextResearchRuntimeDisposition.EVIDENCE_AVAILABLE,
            decision=decision,
            plan=plan,
            budget_result=budget_result,
            observations=observations,
        )

    def _decision_observations(
        self,
    ) -> tuple[ExternalResearchUsageObservation, ...]:
        if self._decision_observation_getter is None:
            return ()
        observation = self._decision_observation_getter()
        if observation is None:
            return ()
        return (
            ExternalResearchUsageObservation.from_search_decision_observation(
                observation
            ),
        )

    def _research_failure(
        self,
        decision: SearchDecision,
        *,
        failure_category: str,
        observations: tuple[ExternalResearchUsageObservation, ...],
    ) -> TextResearchCoordinationResult:
        if decision.mode is SearchDecisionMode.SEARCH_REQUIRED:
            return self._required_failure(
                decision=decision,
                failure_category=failure_category,
                observations=observations,
            )
        plan = plan_external_research_evidence(decision)
        return self._result(
            TextResearchRuntimeDisposition.PARAMETRIC_FALLBACK,
            decision=decision,
            plan=plan,
            failure_category=failure_category,
            observations=observations,
        )

    def _required_failure(
        self,
        *,
        decision: SearchDecision | None,
        failure_category: str,
        observations: tuple[ExternalResearchUsageObservation, ...],
    ) -> TextResearchCoordinationResult:
        return self._result(
            TextResearchRuntimeDisposition.REQUIRED_RESEARCH_FAILED,
            decision=decision,
            plan=None,
            failure_category=failure_category,
            observations=observations,
        )

    @staticmethod
    def _result(
        disposition: TextResearchRuntimeDisposition,
        *,
        decision: SearchDecision | None,
        plan: ExternalResearchPlan | None,
        budget_result: ExternalResearchBudgetResult | None = None,
        failure_category: str | None = None,
        observations: tuple[ExternalResearchUsageObservation, ...],
    ) -> TextResearchCoordinationResult:
        result = TextResearchCoordinationResult(
            disposition=disposition,
            decision=decision,
            plan=plan,
            budget_result=budget_result,
            failure_category=failure_category,
            usage_observations=observations,
        )
        logger.info(
            "Text research coordinated mode=%s disposition=%s evidence_chars=%d "
            "usage_observation_count=%d failure_category=%s.",
            decision.mode.value if decision is not None else "required_unresolved",
            disposition.value,
            len(result.rendered_evidence or ""),
            len(observations),
            failure_category or "none",
        )
        return result
