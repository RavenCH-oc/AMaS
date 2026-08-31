"""Deterministic Phase 17A policy and planning tests; no network or LLM calls."""

import unittest
from dataclasses import replace
from datetime import date

from services.config_loader import SearchPolicySettings
from services.search.models import (
    ImageClueExtractionResult,
    ImageClueExtractionStatus,
    ImageSearchClue,
    SearchMode,
    SearchOverride,
    SearchPolicyInput,
    SearchFreshness,
)
from services.search.search_plan_builder import SearchPlanBuilder
from services.search.search_policy_engine import SearchPolicyEngine
from services.search.temporal_evidence import TemporalEvidencePolicy
from services.search.image_clue_extractor import validate_visible_clues


def settings() -> SearchPolicySettings:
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
        max_clue_characters=2000,
    )


class SearchPolicyEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = SearchPolicyEngine(settings())

    def test_explicit_command_is_always_required(self) -> None:
        decision = self.engine.decide(SearchPolicyInput("Python", is_explicit_search_command=True))
        self.assertEqual(decision.mode, SearchMode.REQUIRED)
        self.assertIn("explicit_search_command", decision.reason_codes)

    def test_current_price_version_law_and_news_are_required(self) -> None:
        for text in ("現在價格多少", "最新版本是什麼", "這項法律目前規定", "今天新聞"):
            with self.subTest(text=text):
                self.assertEqual(self.engine.decide(SearchPolicyInput(text)).mode, SearchMode.REQUIRED)

    def test_date_only_current_queries_use_trusted_runtime_date_without_search(self) -> None:
        queries = (
            "今天幾月幾日？",
            "今天日期是什麼？",
            "今天幾號？",
            "今天是幾號？",
            "今日日期？",
            "今天星期幾？",
            "今天禮拜幾？",
            "what date is it today?",
            "what's today's date?",
        )

        for text in queries:
            with self.subTest(text=text):
                decision = self.engine.decide(SearchPolicyInput(text))
                self.assertEqual(decision.mode, SearchMode.NONE)
                self.assertEqual(decision.reason_codes, ("trusted_current_local_date",))
                self.assertNotIn("recent_time_sensitive", decision.reason_codes)

    def test_date_scoped_external_fact_queries_require_search(self) -> None:
        queries = (
            "今天是什麼節日？",
            "今天有甚麼節日嗎",
            "今天有什麼特殊節日？",
            "8 月 22 日是什麼節日？",
            "2026 年 8 月 22 日有什麼節日？",
            "2026-08-22 有什麼節日？",
            "August 22 holidays?",
        )

        for text in queries:
            with self.subTest(text=text):
                decision = self.engine.decide(SearchPolicyInput(text))
                self.assertEqual(decision.mode, SearchMode.REQUIRED)
                self.assertIn("date_scoped_external_fact", decision.reason_codes)
                self.assertIn("holiday_or_observance", decision.reason_codes)

    def test_date_only_exemption_does_not_suppress_current_external_facts(self) -> None:
        queries = (
            "今天新聞",
            "今天最新消息",
            "今日有什麼活動？",
            "現在 RTX 6090 的價格？",
            "目前最新 Qwen 模型？",
            "今天台北天氣如何？",
            "今天日期是什麼，順便告訴我新聞？",
        )

        for text in queries:
            with self.subTest(text=text):
                self.assertEqual(
                    self.engine.decide(SearchPolicyInput(text)).mode,
                    SearchMode.REQUIRED,
                )

    def test_explicit_search_still_overrides_date_only_classification(self) -> None:
        decision = self.engine.decide(SearchPolicyInput("幫我查今天幾號？"))

        self.assertEqual(decision.mode, SearchMode.REQUIRED)
        self.assertIn("explicit_search_language", decision.reason_codes)

    def test_explicit_restaurant_search_language_requires_search(self) -> None:
        decision = self.engine.decide(
            SearchPolicyInput("ami，你可以幫我搜尋赤富士日式燒肉鍋物這家店嗎")
        )

        self.assertEqual(decision.mode, SearchMode.REQUIRED)
        self.assertIn("explicit_search_language", decision.reason_codes)

    def test_model_like_product_release_timing_is_required(self) -> None:
        for text in (
            "RX9050預計在什麼時候推出",
            "RTX5090何時上市",
            "Qwen3.7 Flash最新消息",
            "iPhone17預計發布時間",
            "Ryzen 9950X3D目前價格",
        ):
            with self.subTest(text=text):
                decision = self.engine.decide(SearchPolicyInput(text))
                self.assertEqual(decision.mode, SearchMode.REQUIRED)
                self.assertIn("product_release_timing", decision.reason_codes)
                self.assertIn("current_product_question", decision.reason_codes)

    def test_model_like_entity_without_timing_uses_unknown_entity_search_fallback(self) -> None:
        decision = self.engine.decide(SearchPolicyInput("RX 9050是什麼"))

        self.assertEqual(decision.mode, SearchMode.AUTO)
        self.assertEqual(decision.reason_codes, ("unknown_entity",))
        self.assertNotIn("stable_general_knowledge", decision.reason_codes)

    def test_general_stable_knowledge_remains_without_search(self) -> None:
        decision = self.engine.decide(SearchPolicyInput("什麼是顯示卡"))

        self.assertEqual(decision.mode, SearchMode.NONE)
        self.assertEqual(decision.reason_codes, ("stable_general_knowledge",))

    def test_creative_translation_rewrite_and_stable_questions_do_not_search(self) -> None:
        for text in ("幫我寫一首詩", "請翻譯這段", "改寫這段文字", "1+1 等於多少"):
            with self.subTest(text=text):
                self.assertEqual(self.engine.decide(SearchPolicyInput(text)).mode, SearchMode.NONE)

    def test_image_identification_requires_visible_clue_extraction(self) -> None:
        decision = self.engine.decide(SearchPolicyInput("這是什麼品牌？", has_images=True, image_count=1))
        self.assertEqual(decision.mode, SearchMode.REQUIRED)
        self.assertTrue(decision.image_clue_extraction_required)

    def test_ambiguous_current_request_requires_more_evidence(self) -> None:
        decision = self.engine.decide(SearchPolicyInput("最新產品"))
        self.assertEqual(decision.mode, SearchMode.INSUFFICIENT_EVIDENCE)
        self.assertEqual(decision.reason_codes, ("insufficient_search_clues",))

    def test_force_and_disable_override_are_transport_only(self) -> None:
        source = SearchPolicyInput("寫一首詩")
        self.assertEqual(self.engine.decide(source, override=SearchOverride.FORCE_SEARCH).mode, SearchMode.REQUIRED)
        self.assertEqual(self.engine.decide(source, override=SearchOverride.DISABLE_SEARCH).mode, SearchMode.NONE)

    def test_decision_is_deterministic_except_timestamp(self) -> None:
        first = self.engine.decide(SearchPolicyInput("現在新聞"))
        second = self.engine.decide(SearchPolicyInput("現在新聞"))
        self.assertEqual(first.mode, second.mode)
        self.assertEqual(first.reason_codes, second.reason_codes)
        self.assertEqual(first.matched_signals, second.matched_signals)


class SearchPlanBuilderTests(unittest.TestCase):
    def test_explicit_query_is_bounded_and_stably_ordered(self) -> None:
        decision = SearchPolicyEngine(settings()).decide(SearchPolicyInput("ExamplePhone X2 release date", is_explicit_search_command=True))
        plan = SearchPlanBuilder(settings()).build(decision, "ExamplePhone X2 release date")
        self.assertEqual(plan.queries[0].text, "ExamplePhone X2 release date")
        self.assertFalse(plan.allow_direct_answer_on_failure)

    def test_direct_visible_clues_can_add_queries_without_inferred_clues(self) -> None:
        decision = SearchPolicyEngine(settings()).decide(SearchPolicyInput("這是什麼", has_images=True, image_count=1))
        clues = ImageClueExtractionResult(
            ImageClueExtractionStatus.SUFFICIENT,
            (ImageSearchClue("model_number", "ExamplePhone X2", "high", 0, True),),
            ("ExamplePhone X2 release date",),
            "Visible model number.",
        )
        plan = SearchPlanBuilder(settings()).build(decision, "這是什麼", image_clues=clues)
        self.assertEqual([query.text for query in plan.queries], ["這是什麼", "ExamplePhone X2 release date", "ExamplePhone X2"])

    def test_insufficient_mode_makes_no_query(self) -> None:
        decision = SearchPolicyEngine(settings()).decide(SearchPolicyInput("x", user_claims_information_is_new=True))
        plan = SearchPlanBuilder(settings()).build(decision, "x")
        self.assertEqual(plan.queries[0].text, "x")

    def test_inferred_image_clue_is_rejected_before_search(self) -> None:
        result = ImageClueExtractionResult(
            ImageClueExtractionStatus.SUFFICIENT,
            (ImageSearchClue("brand", "VisibleBrand", "high", 0, False),),
            ("VisibleBrand current price",),
            "Brand-like text.",
        )
        with self.assertRaises(ValueError):
            validate_visible_clues(result)

    def test_today_external_fact_plan_reuses_trusted_request_date(self) -> None:
        policy = settings()
        decision = SearchPolicyEngine(policy).decide(
            SearchPolicyInput("今天是什麼節日？")
        )
        temporal = TemporalEvidencePolicy(
            now_provider=lambda: (_ for _ in ()).throw(
                AssertionError("search planning must not read a second clock")
            )
        )

        plan = SearchPlanBuilder(policy, temporal_policy=temporal).build(
            decision,
            "今天是什麼節日？",
            current_local_date=date(2026, 8, 22),
        )

        self.assertEqual(plan.queries[0].text, "今天是什麼節日？")
        self.assertEqual(plan.queries[0].freshness, SearchFreshness.DAY)
        self.assertEqual(plan.queries[1].source, "temporal_followup")
        self.assertIn("2026年8月22日", plan.queries[1].text)
        self.assertEqual(plan.queries[1].freshness, SearchFreshness.DAY)

    def test_today_plan_without_trusted_date_never_uses_a_fallback_clock(self) -> None:
        policy = settings()
        decision = SearchPolicyEngine(policy).decide(
            SearchPolicyInput("今天是什麼節日？")
        )
        temporal = TemporalEvidencePolicy(
            now_provider=lambda: (_ for _ in ()).throw(
                AssertionError("search planning must not read a fallback clock")
            )
        )

        plan = SearchPlanBuilder(policy, temporal_policy=temporal).build(
            decision,
            "今天是什麼節日？",
        )

        self.assertEqual(plan.queries[1].source, "temporal_followup")
        self.assertNotRegex(plan.queries[1].text, r"20\d{2}年")

    def test_explicit_holiday_month_day_uses_the_trusted_current_year(self) -> None:
        policy = settings()
        decision = SearchPolicyEngine(policy).decide(
            SearchPolicyInput("8月23日是什麼節日？")
        )

        plan = SearchPlanBuilder(policy).build(
            decision,
            "8月23日是什麼節日？",
            current_local_date=date(2026, 8, 23),
        )

        self.assertEqual(len(plan.queries), 1)
        self.assertEqual(plan.queries[0].text, "2026年8月23日是什麼節日？")

    def test_explicit_holiday_anchor_is_integrated_before_the_query_bound(self) -> None:
        policy = replace(settings(), max_query_characters=16)
        user_text = "8月23日是什麼節日？" + "x" * 80
        decision = SearchPolicyEngine(policy).decide(SearchPolicyInput(user_text))

        plan = SearchPlanBuilder(policy).build(
            decision,
            user_text,
            current_local_date=date(2026, 8, 23),
        )

        self.assertLessEqual(
            len(plan.queries[0].text), policy.max_query_characters,
        )
        self.assertTrue(plan.queries[0].text.startswith("2026年8月23日"))

    def test_invalid_explicit_holiday_month_day_is_safe_and_unmodified(self) -> None:
        policy = settings()
        user_text = "2月30日是什麼節日？"
        decision = SearchPolicyEngine(policy).decide(SearchPolicyInput(user_text))

        plan = SearchPlanBuilder(policy).build(
            decision,
            user_text,
            current_local_date=date(2026, 8, 23),
        )

        self.assertEqual(plan.queries[0].text, user_text)

    def test_explicit_holiday_year_is_never_overwritten(self) -> None:
        policy = settings()
        decision = SearchPolicyEngine(policy).decide(
            SearchPolicyInput("2025年8月23日是什麼節日？")
        )

        plan = SearchPlanBuilder(policy).build(
            decision,
            "2025年8月23日是什麼節日？",
            current_local_date=date(2026, 8, 23),
        )

        self.assertEqual(plan.queries[0].text, "2025年8月23日是什麼節日？")

    def test_historical_explicit_four_digit_holiday_year_is_never_overwritten(self) -> None:
        policy = settings()
        user_text = "1899年8月23日是什麼節日？"
        decision = SearchPolicyEngine(policy).decide(SearchPolicyInput(user_text))

        plan = SearchPlanBuilder(policy).build(
            decision,
            user_text,
            current_local_date=date(2026, 8, 23),
        )

        self.assertEqual(plan.queries[0].text, user_text)
        self.assertNotIn("2026年", plan.queries[0].text)

    def test_future_explicit_four_digit_holiday_year_is_never_overwritten(self) -> None:
        policy = settings()
        user_text = "2101年8月23日是什麼節日？"
        decision = SearchPolicyEngine(policy).decide(SearchPolicyInput(user_text))

        plan = SearchPlanBuilder(policy).build(
            decision,
            user_text,
            current_local_date=date(2026, 8, 23),
        )

        self.assertEqual(plan.queries[0].text, user_text)
        self.assertNotIn("2026年", plan.queries[0].text)

    def test_unclassified_month_day_release_prose_is_not_rewritten_as_a_holiday(self) -> None:
        policy = settings()
        decision = SearchPolicyEngine(policy).decide(
            SearchPolicyInput("8月23日發布的版本有哪些？")
        )

        plan = SearchPlanBuilder(policy).build(
            decision,
            "8月23日發布的版本有哪些？",
            current_local_date=date(2026, 8, 23),
        )

        self.assertEqual(plan.queries[0].text, "8月23日發布的版本有哪些？")


if __name__ == "__main__":
    unittest.main()
