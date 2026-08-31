"""Offline deterministic tests for Phase 17B normalization, evidence, and citations."""

import unittest
from datetime import datetime, timezone

from services.config_loader import SearchExecutionSettings, SearchSourcePreferences
from services.search.citation_validator import CitationValidator
from services.search.evidence_bundle_builder import EvidenceBundleBuilder
from services.search.models import (
    EvidenceLevel, SearchDecision, SearchMode, SearchPlan, SearchQuery, SearchResponse,
    SearchResultItem,
)
from services.search.search_evidence_evaluator import SearchEvidenceEvaluator
from services.search.search_result_normalizer import SearchResultNormalizer


def execution() -> SearchExecutionSettings:
    return SearchExecutionSettings(2, 10, 4, True, 1, 4_000, 200, 6)


def decision() -> SearchDecision:
    return SearchDecision(SearchMode.REQUIRED, ("current_news",), (), "high", False, True)


def item(title: str, url: str, snippet: str, *, rank: int = 1) -> SearchResultItem:
    return SearchResultItem(
        result_id=f"r{rank}", title=title, url=url, snippet=snippet,
        source_domain=url.split("/")[2], published_at=datetime(2026, 7, 1, tzinfo=timezone.utc),
        retrieved_at_utc=datetime.now(timezone.utc), rank=rank, source_type="unknown",
        provider_name="brave",
    )


class SearchEvidenceTests(unittest.TestCase):
    def test_normalizer_deduplicates_without_collapsing_independent_domains(self) -> None:
        query = SearchQuery("q1", "Widget latest", "user_explicit", 1)
        response = SearchResponse(
            query=query, provider_name="brave", request_duration_ms=1, success=True,
            items=(
                item("Widget announcement", "https://example.com/a", "Widget released"),
                item("Widget announcement", "https://example.com/a", "duplicate", rank=2),
                item("Widget announcement", "https://other.example/a", "Widget corroboration", rank=3),
            ),
        )
        normalizer = SearchResultNormalizer(
            execution(), SearchSourcePreferences(official_domains=("example.com",)), max_total_results=20
        )
        result = normalizer.normalize((response,))
        self.assertEqual(result.usable_result_count, 2)
        self.assertEqual(result.duplicate_count, 1)
        self.assertEqual(result.source_domain_count, 2)
        self.assertEqual(result.items[0].source_type.value, "official")

    def test_evaluator_and_bundle_remain_snippet_level(self) -> None:
        query = SearchQuery("q1", "Widget latest", "user_explicit", 1)
        plan = SearchPlan(decision(), (query,), False, ("official",), False)
        response = SearchResponse(query, (item("Widget official update", "https://example.com/u", "Widget latest update"),), "brave", 1, True)
        normalized = SearchResultNormalizer(
            execution(), SearchSourcePreferences(official_domains=("example.com",)), max_total_results=20
        ).normalize((response,))
        assessment = SearchEvidenceEvaluator().assess(decision(), plan, normalized)
        bundle = EvidenceBundleBuilder(execution()).build(plan, normalized, assessment)
        self.assertEqual(assessment.evidence_level, EvidenceLevel.STRONG)
        self.assertEqual(bundle.items[0].citation_id, 1)
        self.assertIn("full pages were not read", bundle.limitations[0])

    def test_citation_validator_removes_fabricated_markers_and_urls(self) -> None:
        query = SearchQuery("q1", "Widget", "user_explicit", 1)
        plan = SearchPlan(decision(), (query,), False, (), False)
        response = SearchResponse(query, (item("Widget", "https://example.com/u", "Widget"),), "brave", 1, True)
        normalized = SearchResultNormalizer(execution(), SearchSourcePreferences(), max_total_results=20).normalize((response,))
        bundle = EvidenceBundleBuilder(execution()).build(
            plan, normalized, SearchEvidenceEvaluator().assess(decision(), plan, normalized)
        )
        result = CitationValidator().validate("answer [1] [99] https://made-up.example/", bundle)
        footer = CitationValidator.format_sources(bundle, result, maximum=6)
        self.assertEqual(result.cited_ids, (1,))
        self.assertNotIn("[99]", result.text)
        self.assertNotIn("made-up", result.text)
        self.assertIn("https://example.com/u", footer)
