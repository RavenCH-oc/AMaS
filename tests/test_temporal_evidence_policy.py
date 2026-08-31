"""Offline regression tests for generic temporal text-search evidence handling."""

import unittest
from datetime import date, datetime, timezone

from services.config_loader import SearchExecutionSettings, SearchPolicySettings
from services.chat_service import ChatService
from services.search.citation_validator import CitationValidator
from services.search.evidence_bundle_builder import EvidenceBundleBuilder
from services.search.models import (
    EvidenceAssessment,
    EvidenceLevel,
    NormalizedSearchEvidence,
    SearchDecision,
    SearchMode,
    SearchPlan,
    SearchQuery,
    SearchEvidenceBundle,
    SearchEvidenceItem,
    SearchFreshness,
    SearchResultItem,
    SourceType,
)
from services.search.search_plan_builder import SearchPlanBuilder
from services.search.temporal_evidence import TemporalEvidencePolicy
from services.search.temporal_types import TemporalStatus
from services.usage.models import LLMResult, ProviderUsage


_NOW = datetime(2026, 8, 2, tzinfo=timezone.utc)


def _policy_settings() -> SearchPolicySettings:
    return SearchPolicySettings(
        automatic_detection_enabled=True,
        explicit_command_enabled=True,
        image_clue_extraction_enabled=True,
        force_search_on_correction_request=True,
        force_search_on_verification_request=True,
        force_search_on_recent_time_terms=True,
        force_search_on_price_terms=True,
        force_search_on_version_terms=True,
        force_search_on_law_policy_terms=True,
        force_search_on_news_terms=True,
        auto_search_on_unknown_entity=True,
        max_query_count=4,
        max_query_characters=240,
        max_clue_characters=2_000,
    )


def _execution() -> SearchExecutionSettings:
    return SearchExecutionSettings(2, 5, 4, True, 1, 4_000, 400, 6)


def _decision() -> SearchDecision:
    return SearchDecision(
        SearchMode.REQUIRED,
        ("product_release_timing",),
        ("release_timing",),
        "high",
        False,
        False,
    )


def _item(
    identifier: str,
    *,
    title: str,
    snippet: str,
    published_at: datetime | None,
    source_type: SourceType,
    rank: int,
) -> SearchResultItem:
    return SearchResultItem(
        result_id=identifier,
        title=title,
        url=f"https://{identifier}.example/article",
        snippet=snippet,
        source_domain=f"{identifier}.example",
        published_at=published_at,
        retrieved_at_utc=_NOW,
        rank=rank,
        source_type=source_type,
        provider_name="fake_search",
    )


def _normalized(items: tuple[SearchResultItem, ...]) -> NormalizedSearchEvidence:
    return NormalizedSearchEvidence(
        items=items,
        original_result_count=len(items),
        usable_result_count=len(items),
        duplicate_count=0,
        deduplicated_result_count=len(items),
        blocked_result_count=0,
        result_limit_rejected_count=0,
        query_count=1,
        source_domain_count=len(items),
        official_source_count=sum(item.source_type is SourceType.OFFICIAL for item in items),
        newest_published_at=max(
            (item.published_at for item in items if item.published_at is not None),
            default=None,
        ),
        evidence_character_count=sum(len(item.title) + len(item.snippet) for item in items),
    )


def _assessment() -> EvidenceAssessment:
    return EvidenceAssessment(True, EvidenceLevel.MODERATE, (), 1, 1, False, True, True)


class TemporalEvidencePolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporal = TemporalEvidencePolicy(now_provider=lambda: _NOW)
        self.builder = EvidenceBundleBuilder(_execution(), temporal_policy=self.temporal)

    def test_current_question_plan_has_current_month_and_temporal_followup(self) -> None:
        plan = SearchPlanBuilder(
            _policy_settings(), temporal_policy=self.temporal
        ).build(
            _decision(),
            "型號預計什麼時候推出",
            current_local_date=date(2026, 8, 2),
        )

        self.assertEqual(plan.queries[0].source, "user_explicit")
        self.assertEqual(plan.queries[1].source, "temporal_followup")
        self.assertIn("2026年8月", plan.queries[1].text)
        self.assertIn("最新", plan.queries[1].text)
        self.assertIn("更新", plan.queries[1].text)

    def test_today_terms_share_current_question_and_day_freshness_contract(self) -> None:
        for text in ("今天是什麼節日", "今日有什麼活動", "what holidays are today"):
            with self.subTest(text=text):
                self.assertTrue(self.temporal.is_current_question(text))
                plan = SearchPlanBuilder(
                    _policy_settings(), temporal_policy=self.temporal
                ).build(
                    _decision(),
                    text,
                    current_local_date=date(2026, 8, 22),
                )
                self.assertEqual(plan.queries[1].source, "temporal_followup")
                self.assertIn("2026年8月22日", plan.queries[1].text)
                self.assertTrue(all(
                    query.freshness is SearchFreshness.DAY for query in plan.queries
                ))

    def test_prediction_before_today_is_expired_prediction(self) -> None:
        item = _item(
            "older-prediction",
            title="Earlier report",
            snippet="官方預計於 2026年6月亮相。",
            published_at=datetime(2026, 5, 1, tzinfo=timezone.utc),
            source_type=SourceType.NEWS,
            rank=1,
        )

        assessed = self.temporal.assess(item)

        self.assertEqual(assessed.temporal_status, TemporalStatus.EXPIRED_PREDICTION)
        self.assertEqual(assessed.expired_prediction_date.isoformat(), "2026-06-30")

    def test_current_question_ranks_recent_source_before_old_report(self) -> None:
        old = _item(
            "old", title="Earlier report", snippet="Earlier details.",
            published_at=datetime(2026, 4, 1, tzinfo=timezone.utc),
            source_type=SourceType.NEWS, rank=1,
        )
        recent = _item(
            "recent", title="Latest update", snippet="Current update.",
            published_at=datetime(2026, 7, 30, tzinfo=timezone.utc),
            source_type=SourceType.NEWS, rank=2,
        )
        plan = SearchPlan(_decision(), (SearchQuery("q1", "產品最新消息", "user_explicit", 1),), False, (), False)

        bundle = self.builder.build(plan, _normalized((old, recent)), _assessment())

        self.assertEqual(bundle.items[0].result_id, "recent")
        self.assertEqual(bundle.items[0].temporal_status, TemporalStatus.CURRENT)
        self.assertEqual(bundle.items[1].temporal_status, TemporalStatus.OLD)

    def test_old_official_and_recent_forum_are_ranked_by_quality_and_freshness(self) -> None:
        old_official = _item(
            "old-official", title="Official archive", snippet="Archived announcement.",
            published_at=datetime(2026, 3, 1, tzinfo=timezone.utc),
            source_type=SourceType.OFFICIAL, rank=1,
        )
        recent_forum = _item(
            "recent-forum", title="Community update", snippet="Recent discussion.",
            published_at=datetime(2026, 7, 31, tzinfo=timezone.utc),
            source_type=SourceType.COMMUNITY, rank=2,
        )
        plan = SearchPlan(_decision(), (SearchQuery("q1", "產品目前狀態", "user_explicit", 1),), False, (), False)

        bundle = self.builder.build(plan, _normalized((old_official, recent_forum)), _assessment())

        self.assertEqual(bundle.items[0].result_id, "recent-forum")
        self.assertEqual(bundle.items[1].result_id, "old-official")

    def test_only_old_evidence_is_marked_as_lacking_followup_update(self) -> None:
        old = _item(
            "old", title="Earlier report", snippet="Expected launch in June 2026.",
            published_at=datetime(2026, 4, 1, tzinfo=timezone.utc),
            source_type=SourceType.NEWS, rank=1,
        )
        plan = SearchPlan(
            _decision(),
            (
                SearchQuery("q1", "產品何時推出", "user_explicit", 1),
                SearchQuery("q2", "產品最新 更新", "temporal_followup", 2),
            ),
            False, (), False,
        )

        bundle = self.builder.build(plan, _normalized((old,)), _assessment())

        self.assertTrue(bundle.only_stale_temporal_sources)
        self.assertEqual(bundle.old_source_count, 1)
        self.assertEqual(bundle.followup_temporal_query_count, 1)

    def test_non_temporal_question_keeps_original_source_order(self) -> None:
        old = _item(
            "old", title="Older reference", snippet="Background.",
            published_at=datetime(2026, 3, 1, tzinfo=timezone.utc),
            source_type=SourceType.NEWS, rank=1,
        )
        recent = _item(
            "recent", title="Newer reference", snippet="Background.",
            published_at=datetime(2026, 7, 31, tzinfo=timezone.utc),
            source_type=SourceType.NEWS, rank=2,
        )
        plan = SearchPlan(_decision(), (SearchQuery("q1", "解釋產品架構", "user_explicit", 1),), False, (), False)

        bundle = self.builder.build(plan, _normalized((old, recent)), _assessment())

        self.assertEqual(tuple(item.result_id for item in bundle.items), ("old", "recent"))
        self.assertFalse(bundle.temporal_question)

    def test_only_stale_evidence_adds_one_safe_temporal_notice(self) -> None:
        item = SearchEvidenceItem(
            citation_id=1,
            title="Earlier prediction",
            source_domain="news.example",
            url="https://news.example/article",
            snippet="Expected launch in June.",
            published_at=datetime(2026, 4, 1, tzinfo=timezone.utc),
            rank=1,
            source_type=SourceType.NEWS,
            originating_query_index=1,
            result_id="old",
            age_days=123,
            temporal_status=TemporalStatus.EXPIRED_PREDICTION,
        )
        bundle = SearchEvidenceBundle(
            "Current request",
            EvidenceLevel.WEAK,
            (item,),
            _NOW,
            (),
            (),
            temporal_question=True,
            dated_source_count=1,
            old_source_count=0,
            expired_prediction_count=1,
            only_stale_temporal_sources=True,
        )
        service = object.__new__(ChatService)
        service._citation_validator = CitationValidator()
        service._search_orchestrator = None
        result = LLMResult(
            "It is currently launching in June [1]",
            "fake",
            "fake",
            ProviderUsage("fake", "fake", None, None, None, None, 0, False),
            None,
            1,
        )

        finalized, _ = service._finalize_search_answer(
            result,
            bundle,
            search_performed=True,
            snippet_evidence_count=1,
            page_evidence_adequate=False,
            only_stale_temporal_sources=True,
        )

        self.assertIn("目前找到的主要是較早期報導／預測", finalized.text)
        self.assertIn("不得將較早期預測視為目前狀態", finalized.text)
        self.assertNotIn("currently launching", finalized.text)
        self.assertNotIn("目前只取得部分網頁段落", finalized.text)
        self.assertNotIn("目前僅能根據搜尋摘要", finalized.text)


if __name__ == "__main__":
    unittest.main()
