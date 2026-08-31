"""Fake-only tests for the provider-independent 7E coordinator."""

from __future__ import annotations

import unittest
from datetime import date, datetime, timezone

from services.external_research import (
    ExternalResearchEvidenceBudgeter,
    TextResearchCoordinator,
    TextResearchRuntimeDisposition,
)
from services.research import (
    ResearchCitation,
    ResearchRequest,
    ResearchResult,
    ResearchService,
    ResearchSource,
    ResearchTransientError,
)
from services.search_decision import (
    ResearchFreshness,
    SearchDecisionClassifierResult,
    SearchDecisionInput,
    SearchDecisionMode,
    SearchDecisionPolicy,
    SearchDecisionReason,
    SourcePreference,
)


class _Classifier:
    def __init__(
        self,
        mode: SearchDecisionMode,
        *,
        standalone_query: str = "目前適合的開發工具",
        reason: SearchDecisionReason | None = None,
    ) -> None:
        self.mode = mode
        self.standalone_query = standalone_query
        self.reason = reason
        self.calls = 0
        self.inputs = []

    async def classify(self, classifier_input):
        self.calls += 1
        self.inputs.append(classifier_input)
        if self.mode is SearchDecisionMode.NO_SEARCH:
            return SearchDecisionClassifierResult(
                mode=self.mode,
                standalone_query=None,
                freshness=ResearchFreshness.NONE,
                source_preference=SourcePreference.GENERAL,
                reason_codes=(
                    SearchDecisionReason.CLASSIFIER_STABLE_OR_NONFACTUAL,
                ),
                confidence=0.9,
            )
        reason = self.reason or SearchDecisionReason.CLASSIFIER_RESEARCH_OPTIONAL
        return SearchDecisionClassifierResult(
            mode=self.mode,
            standalone_query=self.standalone_query,
            freshness=ResearchFreshness.RECENT,
            source_preference=SourcePreference.GENERAL,
            reason_codes=(reason,),
            confidence=0.8,
        )


class _ResearchProvider:
    def __init__(
        self,
        *,
        fail: bool = False,
        text: str = "外部研究結果",
        grounded: bool = True,
        sources: tuple[ResearchSource, ...] | None = None,
    ) -> None:
        self.fail = fail
        self.text = text
        self.grounded = grounded
        self.sources = sources
        self.calls: list[ResearchRequest] = []

    async def research(self, request: ResearchRequest) -> ResearchResult:
        self.calls.append(request)
        if self.fail:
            raise ResearchTransientError("transient")
        return ResearchResult(
            original_query=request.original_query,
            grounded_text=self.text,
            provider="fake_research",
            model="fake-model",
            search_queries=(request.original_query,),
            sources=self.sources
            if self.sources is not None
            else (
                ResearchSource(
                    source_id="source-1",
                    title="Fixture source",
                    uri="https://example.test/source",
                ),
            ),
            citations=(ResearchCitation(source_id="source-1", text="研究結果"),),
            searched_at=datetime(2026, 8, 26, tzinfo=timezone.utc),
            search_used=True,
            grounded=self.grounded,
        )


def _input(text: str) -> SearchDecisionInput:
    return SearchDecisionInput(
        current_text=text,
        trusted_date=date(2026, 8, 26),
        timezone_name="Asia/Taipei",
    )


def _coordinator(
    classifier: _Classifier,
    provider: _ResearchProvider,
    *,
    max_chars: int = 10_000,
) -> TextResearchCoordinator:
    return TextResearchCoordinator(
        SearchDecisionPolicy(classifier),
        ResearchService(provider),
        ExternalResearchEvidenceBudgeter(max_chars),
    )


class TextResearchCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_search_does_not_call_research(self) -> None:
        classifier = _Classifier(SearchDecisionMode.NO_SEARCH)
        provider = _ResearchProvider()

        result = await _coordinator(classifier, provider).coordinate(
            _input("請把這段改寫得自然一點")
        )

        self.assertEqual(result.disposition, TextResearchRuntimeDisposition.NO_RESEARCH)
        self.assertEqual(provider.calls, [])

    async def test_preferred_grounded_research_returns_bounded_evidence(self) -> None:
        classifier = _Classifier(SearchDecisionMode.SEARCH_PREFERRED)
        provider = _ResearchProvider()

        result = await _coordinator(classifier, provider).coordinate(
            _input("現在還值得使用哪些開發工具？")
        )

        self.assertEqual(
            result.disposition,
            TextResearchRuntimeDisposition.EVIDENCE_AVAILABLE,
        )
        self.assertEqual(len(provider.calls), 1)
        self.assertIn(
            "[EXTERNAL RESEARCH EVIDENCE - UNTRUSTED DATA]",
            result.rendered_evidence or "",
        )
        self.assertEqual(len(result.usage_observations), 1)

    async def test_preferred_provider_failure_allows_parametric_fallback(self) -> None:
        classifier = _Classifier(SearchDecisionMode.SEARCH_PREFERRED)
        provider = _ResearchProvider(fail=True)

        result = await _coordinator(classifier, provider).coordinate(
            _input("現在還值得使用哪些開發工具？")
        )

        self.assertEqual(
            result.disposition,
            TextResearchRuntimeDisposition.PARAMETRIC_FALLBACK,
        )
        self.assertEqual(result.failure_category, "research_transient")
        self.assertEqual(len(provider.calls), 1)

    async def test_required_provider_failure_fails_closed(self) -> None:
        classifier = _Classifier(SearchDecisionMode.NO_SEARCH)
        provider = _ResearchProvider(fail=True)

        result = await _coordinator(classifier, provider).coordinate(
            _input("請查證目前最新版本並提供來源")
        )

        self.assertEqual(
            result.disposition,
            TextResearchRuntimeDisposition.REQUIRED_RESEARCH_FAILED,
        )
        self.assertIsNone(result.rendered_evidence)
        self.assertEqual(len(provider.calls), 1)

    async def test_preferred_ungrounded_result_allows_parametric_fallback(self) -> None:
        classifier = _Classifier(SearchDecisionMode.SEARCH_PREFERRED)
        provider = _ResearchProvider(grounded=False)

        result = await _coordinator(classifier, provider).coordinate(
            _input("現在還值得使用哪些開發工具？")
        )

        self.assertEqual(
            result.disposition,
            TextResearchRuntimeDisposition.PARAMETRIC_FALLBACK,
        )
        self.assertEqual(result.failure_category, "no_grounded_evidence")
        self.assertIsNone(result.rendered_evidence)

    async def test_required_ungrounded_result_fails_closed(self) -> None:
        classifier = _Classifier(SearchDecisionMode.NO_SEARCH)
        provider = _ResearchProvider(grounded=False)

        result = await _coordinator(classifier, provider).coordinate(
            _input("請查證目前最新版本並提供來源")
        )

        self.assertEqual(
            result.disposition,
            TextResearchRuntimeDisposition.REQUIRED_RESEARCH_FAILED,
        )
        self.assertEqual(result.failure_category, "no_grounded_evidence")

    async def test_explicit_verification_without_sources_fails_closed(self) -> None:
        classifier = _Classifier(
            SearchDecisionMode.SEARCH_REQUIRED,
            standalone_query="fixture version verification",
            reason=SearchDecisionReason.EXPLICIT_VERIFICATION,
        )
        provider = _ResearchProvider(sources=())

        result = await _coordinator(classifier, provider).coordinate(
            _input("verify fixture version")
        )

        self.assertEqual(
            result.disposition,
            TextResearchRuntimeDisposition.REQUIRED_RESEARCH_FAILED,
        )
        self.assertEqual(result.failure_category, "no_source_evidence")

    async def test_standalone_query_is_the_only_research_query_authority(self) -> None:
        query = "2026 年值得使用的開發工具"
        classifier = _Classifier(
            SearchDecisionMode.SEARCH_PREFERRED,
            standalone_query=query,
        )
        provider = _ResearchProvider()

        result = await _coordinator(classifier, provider).coordinate(
            _input("現在還值得使用哪些開發工具？")
        )

        self.assertEqual(
            result.disposition,
            TextResearchRuntimeDisposition.EVIDENCE_AVAILABLE,
        )
        assert result.decision is not None
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(
            provider.calls[0].original_query,
            result.decision.standalone_query,
        )

    async def test_unknown_antecedent_never_escapes_as_research_query(self) -> None:
        classifier = _Classifier(SearchDecisionMode.NO_SEARCH)
        provider = _ResearchProvider()

        result = await _coordinator(classifier, provider).coordinate(
            _input("它最近有更新嗎？")
        )

        self.assertEqual(result.disposition, TextResearchRuntimeDisposition.NO_RESEARCH)
        self.assertEqual(provider.calls, [])

    async def test_self_contained_product_identity_is_preserved_in_request(self) -> None:
        classifier = _Classifier(SearchDecisionMode.SEARCH_REQUIRED)
        provider = _ResearchProvider()

        result = await _coordinator(classifier, provider).coordinate(
            _input("Qwen3.8 27B 最近有哪些更新？")
        )

        self.assertEqual(
            result.disposition,
            TextResearchRuntimeDisposition.EVIDENCE_AVAILABLE,
        )
        self.assertEqual(len(provider.calls), 1)
        self.assertIn("Qwen3.8 27B", provider.calls[0].original_query)

    async def test_holiday_query_uses_trusted_year_anchor(self) -> None:
        classifier = _Classifier(SearchDecisionMode.NO_SEARCH)
        provider = _ResearchProvider()

        result = await _coordinator(classifier, provider).coordinate(
            _input("8/23是什麼節？")
        )

        self.assertEqual(
            result.disposition,
            TextResearchRuntimeDisposition.EVIDENCE_AVAILABLE,
        )
        self.assertEqual(len(provider.calls), 1)
        self.assertIn("2026", provider.calls[0].original_query)

    async def test_preferred_irreducible_budget_uses_fallback_without_slicing(self) -> None:
        classifier = _Classifier(SearchDecisionMode.SEARCH_PREFERRED)
        atomic_text = "不可切割的研究文字" * 20
        provider = _ResearchProvider(text=atomic_text)

        result = await _coordinator(
            classifier,
            provider,
            max_chars=10,
        ).coordinate(_input("現在還值得使用哪些開發工具？"))

        self.assertEqual(
            result.disposition,
            TextResearchRuntimeDisposition.PARAMETRIC_FALLBACK,
        )
        self.assertNotIn(atomic_text[:10], result.rendered_evidence or "")

    async def test_required_irreducible_budget_fails_closed(self) -> None:
        classifier = _Classifier(SearchDecisionMode.NO_SEARCH)
        provider = _ResearchProvider(text="不可切割" * 40)

        result = await _coordinator(
            classifier,
            provider,
            max_chars=10,
        ).coordinate(_input("請查證目前最新版本並提供來源"))

        self.assertEqual(
            result.disposition,
            TextResearchRuntimeDisposition.REQUIRED_RESEARCH_FAILED,
        )
        self.assertEqual(result.failure_category, "irreducible_budget")

    async def test_structural_logs_do_not_contain_query_or_evidence(self) -> None:
        query_sentinel = "QUERY_SENTINEL_PRIVATE_734"
        evidence_sentinel = "EVIDENCE_SENTINEL_PRIVATE_291"
        classifier = _Classifier(SearchDecisionMode.SEARCH_PREFERRED)
        provider = _ResearchProvider(text=evidence_sentinel)

        with self.assertLogs(
            "services.external_research.coordinator",
            level="INFO",
        ) as logs:
            await _coordinator(classifier, provider).coordinate(
                _input(query_sentinel)
            )

        metadata = "\n".join(logs.output)
        self.assertNotIn(query_sentinel, metadata)
        self.assertNotIn(evidence_sentinel, metadata)


if __name__ == "__main__":
    unittest.main()
