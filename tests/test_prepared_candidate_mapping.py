"""Offline coverage for formal candidate-plan to page-relevance mapping."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

from services.search.entity_models import CandidateSearchPlan, EntityCandidate, EntityCandidateType
from services.search.models import (
    EvidenceLevel,
    ResearchScratchState,
    SearchDecision,
    SearchEvidenceBundle,
    SearchEvidenceItem,
    SearchMode,
    SearchPlan,
    SearchQuery,
    SourceType,
)
from services.search.search_orchestrator import (
    SearchExecutionFailedError,
    SearchOrchestrator,
    _map_prepared_candidates,
)
from services.search.source_selector import SourceSelector


def _decision() -> SearchDecision:
    return SearchDecision(
        SearchMode.REQUIRED, ("test",), (), "high", False, False
    )


def _candidate(index: int, name: str, *, aliases: tuple[str, ...] = ()) -> EntityCandidate:
    return EntityCandidate(
        candidate_id=f"candidate-{index}",
        candidate_type=EntityCandidateType.PRODUCT,
        canonical_name=name,
        aliases=aliases,
        originating_clue_ids=(f"clue-{index}",),
        generation_source="exact_visible_text",
        initial_score=0.70,
        direct_text_support=True,
        visual_feature_support=False,
        date_support=False,
        uncertainty_notes=(),
    )


def _candidate_plan(candidates: tuple[EntityCandidate, ...]) -> CandidateSearchPlan:
    query = SearchQuery("candidate-query", "candidate fixture", "fake_test", 0)
    return CandidateSearchPlan(
        "candidate fixture", candidates, (query,), (), None, False
    )


def _bundle() -> SearchEvidenceBundle:
    item = SearchEvidenceItem(
        citation_id=1,
        title="Maker Alpha AB100 technical coverage",
        source_domain="independent.example",
        url="https://independent.example/alpha",
        snippet="Independent coverage for Maker Alpha AB100.",
        published_at=None,
        rank=1,
        source_type=SourceType.NEWS,
        originating_query_index=1,
        result_id="result-1",
    )
    return SearchEvidenceBundle(
        "candidate fixture", EvidenceLevel.MODERATE, (item,),
        datetime.now(timezone.utc), (), (),
    )


def _six_item_bundle() -> SearchEvidenceBundle:
    names = (
        "AMD Radeon RX 9050 official announcement",
        "Unrelated seasonal cooking guide",
        "Independent networking overview",
        "General office software article",
        "Travel destination update",
        "Home gardening reference",
    )
    items = tuple(
        SearchEvidenceItem(
            citation_id=index,
            title=title,
            source_domain=f"source-{index}.example",
            url=f"https://source-{index}.example/result",
            snippet=(
                "AMD Radeon RX 9050 direct model details."
                if index == 1 else "Text that does not mention a fixture candidate."
            ),
            published_at=None,
            rank=index,
            source_type=SourceType.NEWS,
            originating_query_index=1,
            result_id=f"result-{index}",
        )
        for index, title in enumerate(names, start=1)
    )
    return SearchEvidenceBundle(
        "candidate fixture", EvidenceLevel.MODERATE, items,
        datetime.now(timezone.utc), (), (),
    )


class PreparedCandidateMappingTests(unittest.TestCase):
    def test_candidate_plan_preserves_five_formal_candidates_for_assessment(self) -> None:
        candidates = (
            _candidate(1, "Maker Alpha AB100", aliases=("Alpha AB 100",)),
            _candidate(2, "Maker Beta CD200"),
            _candidate(3, "Maker Gamma EF300"),
            _candidate(4, "Maker Delta GH400"),
            _candidate(5, "Maker Epsilon IJ500"),
        )
        scratch = ResearchScratchState(
            decision=_decision(), candidate_search_plan=_candidate_plan(candidates)
        )

        mapping = _map_prepared_candidates(scratch)
        selection = SourceSelector(max_pages=4).select_with_diagnostics(
            _bundle(), candidate_inputs=mapping.candidate_inputs
        )

        self.assertEqual("EntityCandidate", mapping.diagnostics.candidate_input_type)
        self.assertEqual(5, mapping.diagnostics.candidate_objects_received_count)
        self.assertEqual(5, mapping.diagnostics.candidate_names_extracted_count)
        self.assertEqual(1, mapping.diagnostics.candidate_aliases_extracted_count)
        self.assertEqual(0, mapping.diagnostics.empty_candidate_name_count)
        self.assertEqual(5, mapping.diagnostics.brand_token_count)
        self.assertEqual(5, mapping.diagnostics.family_token_count)
        self.assertEqual(10, mapping.diagnostics.model_token_count)
        self.assertEqual("Maker Alpha AB100", mapping.candidate_inputs[0].canonical_name)
        self.assertEqual(("Alpha AB 100",), mapping.candidate_inputs[0].aliases)
        self.assertGreater(selection.diagnostics.model_match_count, 0)
        self.assertGreater(selection.diagnostics.page_fetch_candidate_count, 0)

    def test_five_entity_candidates_and_six_evidence_items_evaluate_thirty_pairs(self) -> None:
        candidates = (
            _candidate(1, "AMD Radeon RX 9050"),
            _candidate(2, "NVIDIA GeForce RTX 5090"),
            _candidate(3, "Apple iPhone 17 Pro"),
            _candidate(4, "AMD Ryzen 9 9950X3D", aliases=("Ryzen 9950X3D",)),
            _candidate(5, "Qwen3.7-Flash"),
        )
        scratch = ResearchScratchState(
            decision=_decision(), candidate_search_plan=_candidate_plan(candidates)
        )

        mapping = _map_prepared_candidates(scratch)
        selection = SourceSelector(max_pages=4).select_with_diagnostics(
            _six_item_bundle(), candidate_inputs=mapping.candidate_inputs
        )

        comparison = selection.diagnostics.comparison
        self.assertEqual(30, comparison.candidate_evidence_pair_count)
        self.assertEqual(30, comparison.normalized_candidate_name_nonempty_count)
        self.assertEqual(30, comparison.normalized_evidence_title_nonempty_count)
        self.assertEqual(30, comparison.normalized_evidence_snippet_nonempty_count)
        self.assertEqual(138, comparison.candidate_token_comparison_count)
        self.assertEqual(24, comparison.brand_token_comparison_count)
        self.assertEqual(24, comparison.family_token_comparison_count)
        self.assertEqual(30, comparison.model_token_group_evaluated_count)
        self.assertEqual(1, comparison.model_token_group_matched_count)
        self.assertEqual(30, comparison.compact_model_comparison_count)
        self.assertEqual(1, comparison.compact_model_match_count)
        self.assertEqual(30, comparison.model_identity_group_count)
        self.assertEqual(84, comparison.model_identity_token_count)
        self.assertEqual(0, comparison.invalid_model_identity_group_count)
        self.assertEqual(0, comparison.oversized_model_identity_group_count)
        self.assertEqual(30, comparison.compact_model_identity_nonempty_count)
        self.assertEqual(1, comparison.model_identity_full_match_count)
        self.assertEqual(0, comparison.model_identity_partial_match_count)
        self.assertEqual(1, selection.diagnostics.model_match_count)
        self.assertEqual(1, selection.diagnostics.relevance_accepted_count)
        self.assertEqual(1, selection.diagnostics.page_fetch_candidate_count)

    def test_malformed_candidate_mapping_is_detectable_before_results_are_scored(self) -> None:
        malformed_plan = object.__new__(CandidateSearchPlan)
        object.__setattr__(malformed_plan, "candidates", (object(),) * 5)
        malformed_scratch = SimpleNamespace(
            candidate_search_plan=malformed_plan,
            entity_candidates=(),
        )

        mapping = _map_prepared_candidates(malformed_scratch)  # type: ignore[arg-type]

        self.assertEqual(5, mapping.diagnostics.candidate_objects_received_count)
        self.assertEqual(0, mapping.diagnostics.candidate_names_extracted_count)
        self.assertEqual(5, mapping.diagnostics.empty_candidate_name_count)


class PreparedCandidateMappingFailFastTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_mapping_raises_before_any_provider_search(self) -> None:
        malformed_plan = object.__new__(CandidateSearchPlan)
        object.__setattr__(malformed_plan, "candidates", (object(),) * 5)
        malformed_scratch = SimpleNamespace(
            candidate_search_plan=malformed_plan,
            entity_candidates=(),
        )
        decision = _decision()
        plan = SearchPlan(decision, (_candidate_plan((_candidate(1, "Maker Alpha AB100"),)).queries[0],), False, (), False)
        recorder = _FailFastRecorder()

        with self.assertLogs("services.search.search_orchestrator", level="ERROR") as logs:
            with self.assertRaises(SearchExecutionFailedError):
                await SearchOrchestrator.run_prepared(
                    recorder,  # type: ignore[arg-type]
                    decision=decision,
                    plan=plan,
                    context=SimpleNamespace(request_id="candidate-mapping-test"),
                    user_query="candidate fixture",
                    scratch_seed=malformed_scratch,  # type: ignore[arg-type]
                )

        self.assertEqual([SearchMode.REQUIRED], recorder.recorded_requests)
        self.assertEqual(1, recorder.recorded_failures)
        self.assertIn("error_category=candidate_mapping_empty", "\n".join(logs.output))


class _FailFastRecorder:
    _settings = SimpleNamespace(enabled=True)

    def __init__(self) -> None:
        self.recorded_requests: list[SearchMode] = []
        self.recorded_failures = 0

    async def _record_request(self, mode: SearchMode) -> None:
        self.recorded_requests.append(mode)

    async def _record_failure(self, category: object) -> None:
        del category
        self.recorded_failures += 1
