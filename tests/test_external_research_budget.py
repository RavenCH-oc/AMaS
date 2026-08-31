"""Atomic external research budgeting and decision compatibility tests."""

from __future__ import annotations

import unittest
from dataclasses import replace
from datetime import datetime, timezone

from services.external_research import (
    ExternalResearchDisposition,
    ExternalResearchEvidenceAdapter,
    ExternalResearchEvidenceBudgeter,
    ExternalResearchEvidenceBudgetError,
    ExternalResearchEvidenceRenderer,
    ExternalResearchIntegrationError,
    RequiredExternalResearchError,
    plan_external_research_evidence,
)
from services.research import ResearchCitation, ResearchResult, ResearchSource
from services.search_decision.models import (
    DecisionSource,
    ResearchFreshness,
    SearchDecision,
    SearchDecisionMode,
    SearchDecisionReason,
    SourcePreference,
)

SEARCHED_AT = datetime(2026, 8, 26, tzinfo=timezone.utc)


def evidence_for(
    *,
    text: str = "Grounded evidence.",
    sources: tuple[ResearchSource, ...] = (),
    citations: tuple[ResearchCitation, ...] = (),
    search_used: bool = True,
    grounded: bool = True,
):
    return ExternalResearchEvidenceAdapter.from_research_result(
        ResearchResult(
            original_query="synthetic query",
            grounded_text=text,
            provider="fake_research",
            model="fake-model",
            search_queries=("synthetic query",),
            sources=sources,
            citations=citations,
            searched_at=SEARCHED_AT,
            search_used=search_used,
            grounded=grounded,
        )
    )


def decision(
    mode: SearchDecisionMode,
    *,
    reason: SearchDecisionReason | None = None,
) -> SearchDecision:
    no_search = mode is SearchDecisionMode.NO_SEARCH
    return SearchDecision(
        mode=mode,
        standalone_query=None if no_search else "synthetic query",
        freshness=ResearchFreshness.NONE if no_search else ResearchFreshness.RECENT,
        source_preference=SourcePreference.GENERAL,
        reason_codes=(
            reason
            or (
                SearchDecisionReason.TRUSTED_DATE_ONLY
                if no_search
                else SearchDecisionReason.CLASSIFIER_EXTERNAL_RESEARCH_NEEDED
            ),
        ),
        confidence=None,
        decision_source=DecisionSource.DETERMINISTIC,
    )


class ExternalResearchBudgetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.renderer = ExternalResearchEvidenceRenderer()

    def test_small_grounded_evidence_and_multiple_sources_fit_unchanged(self) -> None:
        evidence = evidence_for(
            sources=(
                ResearchSource(source_id="s1", uri="https://one.example.test"),
                ResearchSource(source_id="s2", uri="https://two.example.test"),
            )
        )
        rendered = self.renderer.render(evidence)
        result = ExternalResearchEvidenceBudgeter(len(rendered)).fit(evidence)
        self.assertIs(result.evidence, evidence)
        self.assertEqual(result.rendered_text, rendered)
        self.assertEqual(result.removed_source_count, 0)
        self.assertEqual(result.removed_citation_count, 0)

    def test_uncited_source_is_removed_before_cited_source(self) -> None:
        evidence = evidence_for(
            sources=(
                ResearchSource(source_id="cited", uri="https://cited.example.test"),
                ResearchSource(
                    source_id="uncited",
                    title="low-priority " * 20,
                    uri="https://uncited.example.test/full-path",
                ),
            ),
            citations=(ResearchCitation(source_id="cited", text="linked"),),
        )
        expected = replace(evidence, sources=(evidence.sources[0],))
        budget = len(self.renderer.render(expected))
        result = ExternalResearchEvidenceBudgeter(budget).fit(evidence)
        self.assertEqual(tuple(source.source_id for source in result.evidence.sources), ("cited",))
        self.assertEqual(result.evidence.citations, evidence.citations)
        self.assertEqual(result.removed_source_count, 1)

    def test_source_and_associated_citation_are_removed_atomically(self) -> None:
        evidence = evidence_for(
            sources=(ResearchSource(source_id="s1", uri="https://example.test/full"),),
            citations=(ResearchCitation(source_id="s1", text="linked citation"),),
        )
        expected = replace(evidence, sources=(), citations=())
        budget = len(self.renderer.render(expected))
        result = ExternalResearchEvidenceBudgeter(budget).fit(evidence)
        self.assertEqual(result.evidence.sources, ())
        self.assertEqual(result.evidence.citations, ())
        self.assertEqual(result.removed_source_count, 1)
        self.assertEqual(result.removed_citation_count, 1)

    def test_optional_metadata_is_removed_without_slicing_uri_or_title(self) -> None:
        uri = "https://example.test/complete/path?with=query"
        title = "Complete source title"
        evidence = evidence_for(
            sources=(
                ResearchSource(
                    source_id="s1",
                    title=title,
                    uri=uri,
                    publisher="P" * 300,
                ),
            ),
            citations=(ResearchCitation(source_id="s1", text="linked"),),
        )
        expected_source = replace(evidence.sources[0], publisher=None)
        expected = replace(evidence, sources=(expected_source,))
        budget = len(self.renderer.render(expected))
        result = ExternalResearchEvidenceBudgeter(budget).fit(evidence)
        source = result.evidence.sources[0]
        self.assertIsNone(source.publisher)
        self.assertEqual(source.title, title)
        self.assertEqual(source.uri, uri)
        self.assertEqual(result.removed_metadata_field_count, 1)

    def test_irreducible_grounded_text_raises_typed_failure_without_slicing(self) -> None:
        grounded_text = "不可任意截斷的完整事實段落" * 100
        evidence = evidence_for(text=grounded_text)
        with self.assertRaises(ExternalResearchEvidenceBudgetError) as raised:
            ExternalResearchEvidenceBudgeter(100).fit(evidence)
        self.assertEqual(evidence.grounded_text, grounded_text)
        self.assertEqual(raised.exception.max_evidence_chars, 100)
        self.assertGreater(raised.exception.minimum_chars, 100)

    def test_traditional_chinese_and_deterministic_output_are_preserved(self) -> None:
        evidence = evidence_for(
            text="臺灣的研究證據完整保留，不會切開中文字元。",
            sources=(ResearchSource(source_id="s1", uri="https://例子.test/完整"),),
        )
        budget = len(self.renderer.render(evidence))
        first = ExternalResearchEvidenceBudgeter(budget).fit(evidence)
        second = ExternalResearchEvidenceBudgeter(budget).fit(evidence)
        self.assertEqual(first, second)
        self.assertIn(evidence.grounded_text, first.rendered_text)
        self.assertIn("https://例子.test/完整", first.rendered_text)


class ExternalResearchOutcomeTests(unittest.TestCase):
    def test_no_search_without_evidence_returns_no_evidence(self) -> None:
        plan = plan_external_research_evidence(decision(SearchDecisionMode.NO_SEARCH))
        self.assertEqual(plan.disposition, ExternalResearchDisposition.NO_EVIDENCE)
        self.assertIsNone(plan.evidence)

    def test_no_search_with_evidence_is_invalid_integration_state(self) -> None:
        with self.assertRaises(ExternalResearchIntegrationError):
            plan_external_research_evidence(
                decision(SearchDecisionMode.NO_SEARCH), evidence=evidence_for()
            )

    def test_preferred_grounded_evidence_is_usable(self) -> None:
        evidence = evidence_for()
        plan = plan_external_research_evidence(
            decision(SearchDecisionMode.SEARCH_PREFERRED), evidence=evidence
        )
        self.assertEqual(plan.disposition, ExternalResearchDisposition.EVIDENCE_USABLE)
        self.assertIs(plan.evidence, evidence)

    def test_preferred_missing_or_budget_failed_allows_parametric_fallback(self) -> None:
        missing = plan_external_research_evidence(
            decision(SearchDecisionMode.SEARCH_PREFERRED)
        )
        budget_failure = plan_external_research_evidence(
            decision(SearchDecisionMode.SEARCH_PREFERRED),
            budget_error=ExternalResearchEvidenceBudgetError(
                max_evidence_chars=10, minimum_chars=20
            ),
        )
        self.assertEqual(
            missing.disposition, ExternalResearchDisposition.PARAMETRIC_FALLBACK_ALLOWED
        )
        self.assertEqual(
            budget_failure.disposition,
            ExternalResearchDisposition.PARAMETRIC_FALLBACK_ALLOWED,
        )

    def test_required_grounded_evidence_is_usable(self) -> None:
        plan = plan_external_research_evidence(
            decision(SearchDecisionMode.SEARCH_REQUIRED), evidence=evidence_for()
        )
        self.assertEqual(plan.disposition, ExternalResearchDisposition.EVIDENCE_USABLE)

    def test_explicit_verification_requires_at_least_one_source(self) -> None:
        with_source = evidence_for(
            sources=(ResearchSource(source_id="s1", uri="https://example.test"),)
        )
        explicit = decision(
            SearchDecisionMode.SEARCH_REQUIRED,
            reason=SearchDecisionReason.EXPLICIT_VERIFICATION,
        )
        plan = plan_external_research_evidence(explicit, evidence=with_source)
        self.assertEqual(plan.disposition, ExternalResearchDisposition.EVIDENCE_USABLE)

        with self.assertRaises(RequiredExternalResearchError) as raised:
            plan_external_research_evidence(explicit, evidence=evidence_for())
        self.assertEqual(raised.exception.reason, "no_source_evidence")

    def test_non_verification_required_and_preferred_keep_source_optional(self) -> None:
        source_free = evidence_for()
        current_fact = decision(
            SearchDecisionMode.SEARCH_REQUIRED,
            reason=SearchDecisionReason.CURRENT_NEWS_OR_LIVE_EVENT,
        )
        required_plan = plan_external_research_evidence(
            current_fact, evidence=source_free
        )
        preferred_plan = plan_external_research_evidence(
            decision(SearchDecisionMode.SEARCH_PREFERRED), evidence=source_free
        )
        self.assertEqual(
            required_plan.disposition, ExternalResearchDisposition.EVIDENCE_USABLE
        )
        self.assertEqual(
            preferred_plan.disposition, ExternalResearchDisposition.EVIDENCE_USABLE
        )

    def test_budgeted_source_loss_fails_closed_for_explicit_verification(self) -> None:
        evidence = evidence_for(
            sources=(ResearchSource(source_id="s1", uri="https://example.test"),),
            citations=(ResearchCitation(source_id="s1", text="linked"),),
        )
        source_free = replace(evidence, sources=(), citations=())
        budgeted = ExternalResearchEvidenceBudgeter(
            len(ExternalResearchEvidenceRenderer().render(source_free))
        ).fit(evidence)
        self.assertEqual(budgeted.evidence.sources, ())
        self.assertEqual(budgeted.evidence.citations, ())

        with self.assertRaises(RequiredExternalResearchError) as raised:
            plan_external_research_evidence(
                decision(
                    SearchDecisionMode.SEARCH_REQUIRED,
                    reason=SearchDecisionReason.EXPLICIT_VERIFICATION,
                ),
                evidence=budgeted.evidence,
            )
        self.assertEqual(raised.exception.reason, "no_source_evidence")

    def test_required_missing_ungrounded_or_budget_failed_fails_closed(self) -> None:
        cases = (
            {},
            {"evidence": evidence_for(grounded=False)},
            {
                "budget_error": ExternalResearchEvidenceBudgetError(
                    max_evidence_chars=10, minimum_chars=20
                )
            },
        )
        for kwargs in cases:
            with self.subTest(kwargs=tuple(kwargs)), self.assertRaises(
                RequiredExternalResearchError
            ):
                plan_external_research_evidence(
                    decision(SearchDecisionMode.SEARCH_REQUIRED), **kwargs
                )


if __name__ == "__main__":
    unittest.main()
