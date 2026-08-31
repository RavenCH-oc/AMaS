"""Offline coverage for Brave-result text through relevance selection."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from services.config_loader import SearchExecutionSettings, SearchSourcePreferences
from services.search.brave_response_parser import parse_brave_web_response
from services.search.evidence_bundle_builder import EvidenceBundleBuilder
from services.search.evidence_assessment import (
    assess_candidate_page_relevance_with_diagnostics,
)
from services.search.models import (
    EvidenceLevel,
    SearchDecision,
    SearchEvidenceBundle,
    SearchEvidenceItem,
    SearchMode,
    SearchPlan,
    SearchQuery,
    SearchResponse,
    SourceType,
)
from services.search.search_evidence_evaluator import SearchEvidenceEvaluator
from services.search.search_result_normalizer import SearchResultNormalizer
from services.search.source_selector import (
    CandidatePageInput,
    EvidenceTextMappingError,
    SourceSelector,
    inspect_evidence_text,
)


def _execution() -> SearchExecutionSettings:
    return SearchExecutionSettings(2, 10, 4, True, 1, 4_000, 200, 6)


def _decision() -> SearchDecision:
    return SearchDecision(SearchMode.REQUIRED, ("test",), (), "high", False, False)


def _plan(query: SearchQuery) -> SearchPlan:
    return SearchPlan(_decision(), (query,), False, (), False)


def _bundle(*, title: str, snippet: str) -> SearchEvidenceBundle:
    item = SearchEvidenceItem(
        citation_id=1,
        title=title,
        source_domain="example.test",
        url="https://example.test/result",
        snippet=snippet,
        published_at=None,
        rank=1,
        source_type=SourceType.UNKNOWN,
        originating_query_index=1,
        result_id="result-1",
    )
    return SearchEvidenceBundle(
        "fixture", EvidenceLevel.MODERATE, (item,),
        datetime.now(timezone.utc), (), (),
    )


class EvidenceTextMappingTests(unittest.TestCase):
    def test_model_token_group_matches_spaced_compact_and_hyphenated_forms(self) -> None:
        candidate = "AMD Radeon RX 9050"

        for title in (
            "AMD Radeon RX 9050 product page",
            "AMD Radeon RX9050 product page",
            "AMD Radeon RX-9050 product page",
        ):
            with self.subTest(title=title):
                assessment, diagnostics = assess_candidate_page_relevance_with_diagnostics(
                    candidate, title=title
                )
                self.assertTrue(assessment.model_match)
                self.assertTrue(assessment.title_match)
                self.assertEqual(1, diagnostics.model_token_group_evaluated_count)
                self.assertEqual(1, diagnostics.model_token_group_matched_count)
                self.assertEqual(1, diagnostics.compact_model_comparison_count)
                self.assertEqual(1, diagnostics.compact_model_match_count)

    def test_snippet_model_tokens_match_but_nearby_model_does_not(self) -> None:
        candidate = "AMD Radeon RX 9050"
        matching, matching_diagnostics = assess_candidate_page_relevance_with_diagnostics(
            candidate, title="Independent review", passages=("Radeon RX 9050 details.",)
        )
        nearby, nearby_diagnostics = assess_candidate_page_relevance_with_diagnostics(
            candidate, title="AMD Radeon RX 9000 series overview"
        )

        self.assertTrue(matching.passage_match)
        self.assertTrue(matching.model_match)
        self.assertGreater(matching.relevance_score, 0)
        self.assertEqual(1, matching_diagnostics.model_token_group_matched_count)
        self.assertFalse(nearby.model_match)
        self.assertLess(nearby.relevance_score, 0.50)
        self.assertEqual(0, nearby_diagnostics.model_token_group_matched_count)

    def test_brand_and_family_without_model_remain_below_high_relevance(self) -> None:
        assessment, diagnostics = assess_candidate_page_relevance_with_diagnostics(
            "AMD Radeon RX 9050", title="AMD Radeon graphics overview"
        )

        self.assertTrue(assessment.brand_match)
        self.assertTrue(assessment.family_match)
        self.assertFalse(assessment.model_match)
        self.assertLess(assessment.relevance_score, 0.50)
        self.assertEqual(0, diagnostics.model_token_group_matched_count)

    def test_compact_model_matching_is_generic_across_product_domains(self) -> None:
        cases = (
            ("NVIDIA GeForce RTX 5090", (), "RTX-5090 specifications"),
            ("Apple iPhone 17 Pro", (), "iPhone17 Pro official specifications"),
            ("Ryzen 9 9950X3D", (), "Ryzen 9950X3D technical overview"),
            ("Qwen3.7-Flash", (), "Qwen 3.7 Flash release notes"),
        )

        for candidate, aliases, title in cases:
            with self.subTest(candidate=candidate):
                assessment, diagnostics = assess_candidate_page_relevance_with_diagnostics(
                    candidate, aliases=aliases, title=title
                )
                self.assertTrue(assessment.model_match)
                self.assertGreater(assessment.relevance_score, 0)
                self.assertEqual(1, diagnostics.compact_model_match_count)

    def test_model_identity_excludes_capacity_and_category_suffixes(self) -> None:
        assessment, diagnostics = assess_candidate_page_relevance_with_diagnostics(
            "Generic Brand ZX 5000 8GB Graphics Card",
            title="ZX5000 product specifications",
        )

        self.assertTrue(assessment.model_match)
        self.assertEqual(2, diagnostics.model_identity_token_count)
        self.assertEqual(1, diagnostics.model_identity_full_match_count)
        self.assertEqual(0, diagnostics.model_identity_partial_match_count)

    def test_nearby_model_identifiers_do_not_match_the_model_identity_group(self) -> None:
        candidate = "AMD Radeon RX 9050"
        for title in (
            "RX 9000 series overview",
            "RX 9060 product page",
            "RX 9500 product page",
            "Radeon 9050 product page",
        ):
            with self.subTest(title=title):
                assessment, diagnostics = assess_candidate_page_relevance_with_diagnostics(
                    candidate, title=title
                )
                self.assertFalse(assessment.model_match)
                self.assertEqual(0, diagnostics.model_identity_full_match_count)

    def test_each_candidate_model_identity_is_scored_independently(self) -> None:
        result = SourceSelector(max_pages=2).select_with_diagnostics(
            _bundle(
                title="Vendor One AX 1234 official product page",
                snippet="",
            ),
            candidate_inputs=(
                CandidatePageInput("Vendor One AX 1234"),
                CandidatePageInput("Vendor Two BY 5678"),
            ),
        )

        self.assertEqual(2, result.diagnostics.comparison.model_identity_group_count)
        self.assertEqual(1, result.diagnostics.comparison.model_identity_full_match_count)
        self.assertEqual(1, result.diagnostics.model_match_count)
        self.assertEqual(1, result.diagnostics.page_fetch_candidate_count)

    def test_alias_can_link_a_non_latin_display_name_to_an_english_official_name(self) -> None:
        assessment, diagnostics = assess_candidate_page_relevance_with_diagnostics(
            "星光手機",
            aliases=("Starlight Phone X1",),
            title="Starlight Phone X1 official product page",
        )

        self.assertTrue(assessment.alias_match)
        self.assertGreater(assessment.relevance_score, 0)
        self.assertEqual(1, diagnostics.title_used_for_comparison_count)

    def test_brave_title_description_and_extra_snippets_reach_final_evidence_fields(self) -> None:
        query = SearchQuery("q1", "Maker Alpha AB100", "fake_test", 0)
        parsed = parse_brave_web_response(
            {
                "web": {
                    "results": [{
                        "title": "Maker Alpha AB100 product page",
                        "url": "https://example.test/product",
                        "description": "The AB100 specification is available.",
                        "extra_snippets": ["Maker Alpha AB100 release details."],
                    }]
                }
            },
            query=query,
            snippet_character_limit=500,
        )
        response = SearchResponse(query, parsed, "brave", 1, True)
        normalized = SearchResultNormalizer(
            _execution(), SearchSourcePreferences(), max_total_results=20
        ).normalize((response,))
        bundle = EvidenceBundleBuilder(_execution()).build(
            _plan(query), normalized,
            SearchEvidenceEvaluator().assess(_decision(), _plan(query), normalized),
        )

        self.assertEqual("Maker Alpha AB100 product page", bundle.items[0].title)
        self.assertIn("AB100 specification", bundle.items[0].snippet)
        self.assertIn("AB100 release details", bundle.items[0].snippet)

    def test_typed_evidence_diagnostics_report_the_actual_relevance_fields(self) -> None:
        bundle = _bundle(
            title="Maker Alpha AB100 product page",
            snippet="Maker Alpha AB100 documentation.",
        )

        diagnostics = inspect_evidence_text(bundle)

        self.assertEqual("SearchEvidenceItem", diagnostics.evidence_input_type)
        self.assertEqual(1, diagnostics.evidence_objects_received_count)
        self.assertEqual(1, diagnostics.nonempty_title_count)
        self.assertEqual(1, diagnostics.nonempty_snippet_count)
        self.assertEqual(0, diagnostics.nonempty_extra_snippet_count)
        self.assertEqual(len(bundle.items[0].title), diagnostics.title_character_count_total)
        self.assertEqual(len(bundle.items[0].snippet), diagnostics.snippet_character_count_total)
        self.assertEqual(0, diagnostics.extra_snippet_character_count_total)
        self.assertEqual("SearchEvidenceItem.title", diagnostics.title_field_name_used)
        self.assertEqual("SearchEvidenceItem.snippet", diagnostics.snippet_field_name_used)

    def test_title_model_text_reaches_the_assessor(self) -> None:
        result = SourceSelector(max_pages=2).select_with_diagnostics(
            _bundle(title="Maker Alpha AB100 product page", snippet=""),
            candidate_inputs=(CandidatePageInput("Maker Alpha AB100"),),
        )

        self.assertEqual(1, result.diagnostics.title_match_count)
        self.assertEqual(1, result.diagnostics.model_match_count)
        self.assertEqual(1, result.diagnostics.page_fetch_candidate_count)

    def test_snippet_model_text_reaches_the_assessor(self) -> None:
        result = SourceSelector(max_pages=2).select_with_diagnostics(
            _bundle(title="Independent specification review", snippet="AB100 benchmark details."),
            candidate_inputs=(CandidatePageInput("Maker Alpha AB100"),),
        )

        self.assertEqual(1, result.diagnostics.snippet_match_count)
        self.assertEqual(1, result.diagnostics.model_match_count)
        self.assertEqual(1, result.diagnostics.page_fetch_candidate_count)

    def test_empty_text_mapping_fails_before_low_relevance_rejection(self) -> None:
        # Exercise a corrupted upstream object shape without weakening the
        # immutable production models, whose validation normally prevents this.
        item = object.__new__(SearchEvidenceItem)
        object.__setattr__(item, "title", "")
        object.__setattr__(item, "snippet", "")
        bundle = object.__new__(SearchEvidenceBundle)
        object.__setattr__(bundle, "items", (item,))

        with self.assertRaises(EvidenceTextMappingError):
            SourceSelector(max_pages=2).select_with_diagnostics(
                bundle,  # type: ignore[arg-type]
                candidate_inputs=(CandidatePageInput("Maker Alpha AB100"),),
            )

    def test_unrelated_evidence_remains_below_the_relevance_boundary(self) -> None:
        result = SourceSelector(max_pages=2).select_with_diagnostics(
            _bundle(title="Unrelated cooking guide", snippet="Seasonal recipe details."),
            candidate_inputs=(CandidatePageInput("Maker Alpha AB100"),),
        )

        self.assertEqual(0, result.diagnostics.model_match_count)
        self.assertEqual(0, result.diagnostics.page_fetch_candidate_count)
        self.assertEqual(
            (("candidate_relevance_below_threshold", 1),),
            result.diagnostics.rejection_reason_counts,
        )
