"""Content-free research operation usage and health snapshot tests."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

from services.external_research import (
    REQUEST_LEVEL_QUOTA_POLICY,
    USAGE_INTEGRATION,
    USAGE_SCHEMA_CONSTRAINT,
    ExternalResearchEvidenceAdapter,
    ExternalResearchEvidenceBudgeter,
    ExternalResearchEvidenceBudgetError,
    ExternalResearchOperation,
    ExternalResearchUsageObservation,
    external_research_health_snapshot,
)
from services.research import ResearchCitation, ResearchResult, ResearchSource


def private_result() -> ResearchResult:
    return ResearchResult(
        original_query="PRIVATE_ORIGINAL_QUERY_SENTINEL",
        grounded_text="PRIVATE_GROUNDED_TEXT_SENTINEL",
        provider="fake_research",
        model="fake-model",
        search_queries=("PRIVATE_SEARCH_QUERY_SENTINEL",),
        sources=(
            ResearchSource(
                source_id="s1",
                title="PRIVATE_SOURCE_TITLE_SENTINEL",
                uri="https://example.test/PRIVATE_SOURCE_URL_SENTINEL",
            ),
        ),
        citations=(
            ResearchCitation(
                source_id="s1", text="PRIVATE_CITATION_TEXT_SENTINEL"
            ),
        ),
        searched_at=datetime(2026, 8, 26, tzinfo=timezone.utc),
        search_used=True,
        grounded=True,
    )


class ExternalResearchUsageTests(unittest.TestCase):
    def test_research_usage_contains_counts_not_content_or_http_tool_guessing(self) -> None:
        result = private_result()
        observation = ExternalResearchUsageObservation.from_research_result(
            result,
            duration_ms=321,
            input_tokens=10,
            output_tokens=20,
            cached_input_tokens=3,
            total_tokens=30,
        )
        record = observation.to_structural_record()
        serialized = repr(record)
        for sentinel in (
            result.original_query,
            result.grounded_text,
            result.search_queries[0],
            result.sources[0].title,
            result.sources[0].uri,
            result.citations[0].text,
        ):
            self.assertNotIn(sentinel, serialized)
        self.assertEqual(record["operation"], "external_research")
        self.assertEqual(record["search_query_count"], 1)
        self.assertEqual(record["source_count"], 1)
        self.assertEqual(record["citation_count"], 1)
        self.assertEqual(record["provider_request_count"], 1)
        self.assertNotIn("tool_query_count", record)
        self.assertEqual(record["cost_status"], "not_calculated")

    def test_search_decision_observation_maps_to_stable_operation(self) -> None:
        source = SimpleNamespace(
            provider_name="deepseek",
            model_name="deepseek-v4-flash",
            duration_ms=42,
            input_tokens=11,
            output_tokens=7,
            cached_input_tokens=2,
            total_tokens=18,
        )
        observation = ExternalResearchUsageObservation.from_search_decision_observation(
            source
        )
        self.assertEqual(
            observation.operation,
            ExternalResearchOperation.SEARCH_DECISION_CLASSIFICATION,
        )
        self.assertEqual(observation.provider, "deepseek")
        self.assertEqual(observation.total_tokens, 18)
        self.assertEqual(observation.provider_request_count, 1)
        self.assertFalse(observation.search_used)

    def test_operation_observations_do_not_reserve_or_double_charge_request_quota(self) -> None:
        research = ExternalResearchUsageObservation.from_research_result(
            private_result(), duration_ms=100
        )
        decision = ExternalResearchUsageObservation.from_search_decision_observation(
            SimpleNamespace(
                provider_name="deepseek",
                model_name="model",
                duration_ms=10,
                input_tokens=None,
                output_tokens=None,
                cached_input_tokens=None,
                total_tokens=None,
            )
        )
        records = (research.to_structural_record(), decision.to_structural_record())
        self.assertEqual(
            {record["operation"] for record in records},
            {"external_research", "search_decision_classification"},
        )
        for record in records:
            self.assertFalse(any("quota" in key or "reservation" in key for key in record))
        self.assertEqual(
            REQUEST_LEVEL_QUOTA_POLICY,
            "one_user_request_one_reservation; "
            "classifier_and_research_are_child_observations",
        )

    def test_existing_persistence_contract_is_explicitly_deferred_without_migration(self) -> None:
        self.assertEqual(USAGE_INTEGRATION, "DEFERRED_SCHEMA_CONSTRAINT")
        self.assertIn("no operation field", USAGE_SCHEMA_CONSTRAINT)
        self.assertIn("closed provider/operation matrix", USAGE_SCHEMA_CONSTRAINT)

    def test_health_snapshot_is_structural_only(self) -> None:
        observation = ExternalResearchUsageObservation.from_research_result(
            private_result(), duration_ms=88
        )
        snapshot = external_research_health_snapshot(
            research_provider_configured=True,
            last_observation=observation,
        )
        serialized = repr(snapshot)
        self.assertTrue(snapshot.research_provider_configured)
        self.assertTrue(snapshot.research_adapter_ready)
        self.assertEqual(snapshot.last_research_outcome, "success")
        self.assertTrue(snapshot.last_grounded)
        self.assertEqual(snapshot.last_source_count, 1)
        self.assertEqual(snapshot.last_duration_ms, 88)
        for sentinel in (
            "PRIVATE_ORIGINAL_QUERY_SENTINEL",
            "PRIVATE_GROUNDED_TEXT_SENTINEL",
            "PRIVATE_SOURCE_URL_SENTINEL",
        ):
            self.assertNotIn(sentinel, serialized)

    def test_budget_failure_logging_does_not_leak_external_content(self) -> None:
        evidence = ExternalResearchEvidenceAdapter.from_research_result(private_result())
        with self.assertLogs(
            "services.external_research.observability", level="WARNING"
        ) as logs, self.assertRaises(ExternalResearchEvidenceBudgetError):
            ExternalResearchEvidenceBudgeter(10).fit(evidence)
        output = "\n".join(logs.output)
        for sentinel in (
            "PRIVATE_GROUNDED_TEXT_SENTINEL",
            "PRIVATE_SEARCH_QUERY_SENTINEL",
            "PRIVATE_SOURCE_URL_SENTINEL",
            "PRIVATE_SOURCE_TITLE_SENTINEL",
            "PRIVATE_CITATION_TEXT_SENTINEL",
        ):
            self.assertNotIn(sentinel, output)
        self.assertIn("external_research_evidence_budget_failed", output)


if __name__ == "__main__":
    unittest.main()
