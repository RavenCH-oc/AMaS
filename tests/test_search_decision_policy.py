"""Deterministic and fail-closed search-decision policy tests."""

from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError
from datetime import date
from pathlib import Path

from services.search_decision.classifier import SearchDecisionClassifierResult
from services.search_decision.errors import (
    RequiredSearchQueryResolutionError,
    SearchDecisionClassifierError,
    SearchDecisionClassifierFailure,
)
from services.search_decision.models import (
    DecisionSource,
    ResearchFreshness,
    SearchDecisionAuthorKind,
    SearchDecisionContextRole,
    SearchDecisionContextTurn,
    SearchDecisionInput,
    SearchDecisionMode,
    SearchDecisionOverride,
    SearchDecisionReason,
    SearchDecisionReplyContext,
    SourcePreference,
)
from services.search_decision.policy import SearchDecisionPolicy


class FakeClassifier:
    def __init__(self, outcome: SearchDecisionClassifierResult | Exception) -> None:
        self.outcome = outcome
        self.calls = []

    async def classify(self, classifier_input):
        self.calls.append(classifier_input)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def no_search_result(confidence: float = 0.9) -> SearchDecisionClassifierResult:
    return SearchDecisionClassifierResult(
        mode=SearchDecisionMode.NO_SEARCH,
        standalone_query=None,
        freshness=ResearchFreshness.NONE,
        source_preference=SourcePreference.GENERAL,
        reason_codes=(SearchDecisionReason.CLASSIFIER_STABLE_OR_NONFACTUAL,),
        confidence=confidence,
    )


def search_result(
    *,
    mode: SearchDecisionMode = SearchDecisionMode.SEARCH_REQUIRED,
    query: str = "台北目前天氣",
    confidence: float = 0.8,
) -> SearchDecisionClassifierResult:
    return SearchDecisionClassifierResult(
        mode=mode,
        standalone_query=query,
        freshness=ResearchFreshness.CURRENT,
        source_preference=SourcePreference.GENERAL,
        reason_codes=(SearchDecisionReason.CLASSIFIER_EXTERNAL_RESEARCH_NEEDED,),
        confidence=confidence,
    )


def decision_input(text: str, **kwargs) -> SearchDecisionInput:
    return SearchDecisionInput(
        current_text=text,
        trusted_date=date(2026, 8, 26),
        timezone_name="Asia/Taipei",
        **kwargs,
    )


class SearchDecisionPolicyTests(unittest.IsolatedAsyncioTestCase):
    async def test_month_day_holiday_forms_use_trusted_year_without_classifier(self) -> None:
        cases = (
            "8/23是什麼節",
            "08/23是什麼節日？",
            "8-23是什麼節日",
            "08-23是什麼節日？",
            "8月23日是什麼節日？",
            "8月23是什麼節",
        )
        for text in cases:
            with self.subTest(text=text):
                classifier = FakeClassifier(
                    SearchDecisionClassifierError(SearchDecisionClassifierFailure.TIMEOUT)
                )
                result = await SearchDecisionPolicy(classifier).decide(
                    decision_input(text)
                )
                self.assertEqual(result.mode, SearchDecisionMode.SEARCH_REQUIRED)
                self.assertEqual(
                    result.reason_codes,
                    (SearchDecisionReason.HOLIDAY_CALENDAR_DATE,),
                )
                self.assertIn("2026-08-23", result.standalone_query)
                self.assertEqual(
                    result.source_preference, SourcePreference.OFFICIAL_PREFERRED
                )
                self.assertEqual(classifier.calls, [])

    async def test_explicit_holiday_year_is_preserved(self) -> None:
        cases = {
            "2025/8/23是什麼節日": "2025-08-23",
            "2025-08-23是什麼節日": "2025-08-23",
            "2025年8月23日是什麼節日？": "2025-08-23",
            "2032年8月23日是什麼節日？": "2032-08-23",
        }
        for text, expected_date in cases.items():
            with self.subTest(text=text):
                classifier = FakeClassifier(no_search_result())
                result = await SearchDecisionPolicy(classifier).decide(
                    decision_input(text)
                )
                self.assertEqual(result.mode, SearchDecisionMode.SEARCH_REQUIRED)
                self.assertEqual(
                    result.reason_codes,
                    (SearchDecisionReason.HOLIDAY_CALENDAR_DATE,),
                )
                self.assertIn(expected_date, result.standalone_query)
                self.assertEqual(classifier.calls, [])

    async def test_invalid_holiday_dates_do_not_enter_deterministic_gate(self) -> None:
        for text in ("2/30是什麼節日", "13/40是什麼節日"):
            with self.subTest(text=text):
                classifier = FakeClassifier(no_search_result())
                result = await SearchDecisionPolicy(classifier).decide(
                    decision_input(text)
                )
                self.assertNotIn(
                    SearchDecisionReason.HOLIDAY_CALENDAR_DATE,
                    result.reason_codes,
                )
                self.assertEqual(len(classifier.calls), 1)

    async def test_non_holiday_date_mentions_do_not_enter_holiday_gate(self) -> None:
        cases = (
            "8/23我要去健身",
            "8月23日幫我寫進這段文字",
            "2025/8/23翻譯成英文",
        )
        for text in cases:
            with self.subTest(text=text):
                classifier = FakeClassifier(no_search_result())
                result = await SearchDecisionPolicy(classifier).decide(
                    decision_input(text)
                )
                self.assertNotIn(
                    SearchDecisionReason.HOLIDAY_CALENDAR_DATE,
                    result.reason_codes,
                )

    async def test_r1_today_social_and_current_weather_regressions(self) -> None:
        cases = (
            ("今天幾號？", SearchDecisionMode.NO_SEARCH),
            ("你今天過得如何？", SearchDecisionMode.NO_SEARCH),
            ("今天台北天氣如何？", SearchDecisionMode.SEARCH_REQUIRED),
        )
        for text, expected_mode in cases:
            with self.subTest(text=text):
                classifier = FakeClassifier(search_result())
                result = await SearchDecisionPolicy(classifier).decide(
                    decision_input(text)
                )
                self.assertEqual(result.mode, expected_mode)
                self.assertEqual(classifier.calls, [])

    async def test_hard_no_search_matrix_bypasses_classifier(self) -> None:
        cases = {
            "今天幾號？": SearchDecisionReason.TRUSTED_DATE_ONLY,
            "今天是幾號？": SearchDecisionReason.TRUSTED_DATE_ONLY,
            "今天是幾月幾日？": SearchDecisionReason.TRUSTED_DATE_ONLY,
            "What date is it today?": SearchDecisionReason.TRUSTED_DATE_ONLY,
            "你今天過得如何？": SearchDecisionReason.SOCIAL_SMALL_TALK,
            "How are you today?": SearchDecisionReason.SOCIAL_SMALL_TALK,
            "把這段話翻成英文": SearchDecisionReason.TRANSFORMATIVE_TASK,
            "重寫這段文字讓它自然一點": SearchDecisionReason.TRANSFORMATIVE_TASK,
            "寫一首關於夏天的詩": SearchDecisionReason.TRANSFORMATIVE_TASK,
        }
        for text, expected_reason in cases.items():
            with self.subTest(text=text):
                classifier = FakeClassifier(search_result())
                result = await SearchDecisionPolicy(classifier).decide(decision_input(text))
                self.assertEqual(result.mode, SearchDecisionMode.NO_SEARCH)
                self.assertEqual(result.reason_codes, (expected_reason,))
                self.assertEqual(result.decision_source, DecisionSource.DETERMINISTIC)
                self.assertEqual(classifier.calls, [])

    async def test_hard_required_matrix_bypasses_classifier(self) -> None:
        cases = {
            "請幫我查 Dan Clark Audio E3 現在價格": SearchDecisionReason.EXPLICIT_SEARCH,
            "請核實《個人資料保護法》目前有效版本與來源": SearchDecisionReason.EXPLICIT_VERIFICATION,
            "今天台北天氣如何": SearchDecisionReason.CURRENT_WEATHER,
            "黃金現在價格多少": SearchDecisionReason.CURRENT_PRICE,
            "Python 目前最新穩定版本": SearchDecisionReason.CURRENT_VERSION_STATUS,
            "台灣勞動基準法目前現行政策": SearchDecisionReason.CURRENT_LAW_POLICY,
            "美國總統目前任職消息": SearchDecisionReason.CURRENT_NEWS_OR_LIVE_EVENT,
            "2027 春節假日是哪一天": SearchDecisionReason.HOLIDAY_CALENDAR_DATE,
        }
        for text, expected_reason in cases.items():
            with self.subTest(text=text):
                classifier = FakeClassifier(no_search_result())
                result = await SearchDecisionPolicy(classifier).decide(decision_input(text))
                self.assertEqual(result.mode, SearchDecisionMode.SEARCH_REQUIRED)
                self.assertEqual(result.reason_codes, (expected_reason,))
                self.assertIsNotNone(result.standalone_query)
                self.assertEqual(classifier.calls, [])

    async def test_explicit_verification_precedes_overlapping_explicit_search(
        self,
    ) -> None:
        classifier = FakeClassifier(no_search_result())
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("請查證 Python 3.14.4 是否已發布，並提供來源。")
        )

        self.assertEqual(result.mode, SearchDecisionMode.SEARCH_REQUIRED)
        self.assertEqual(result.decision_source, DecisionSource.DETERMINISTIC)
        self.assertEqual(
            result.reason_codes,
            (SearchDecisionReason.EXPLICIT_VERIFICATION,),
        )
        self.assertIn("Python 3.14.4", result.standalone_query)
        self.assertEqual(classifier.calls, [])

    async def test_explicit_search_removes_only_the_leading_command(self) -> None:
        classifier = FakeClassifier(no_search_result())
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("請幫我查 Dan Clark Audio E3 現在價格")
        )
        self.assertEqual(result.standalone_query, "Dan Clark Audio E3 現在價格")

    async def test_today_latest_and_now_alone_do_not_force_search(self) -> None:
        for text in ("今天", "最新", "now"):
            with self.subTest(text=text):
                classifier = FakeClassifier(no_search_result())
                result = await SearchDecisionPolicy(classifier).decide(decision_input(text))
                self.assertEqual(result.mode, SearchDecisionMode.NO_SEARCH)
                self.assertEqual(result.decision_source, DecisionSource.CLASSIFIER)
                self.assertEqual(len(classifier.calls), 1)

    async def test_disable_override_is_a_hard_no_search_gate(self) -> None:
        classifier = FakeClassifier(search_result())
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input(
                "請搜尋台北天氣",
                override=SearchDecisionOverride.DISABLE_SEARCH,
            )
        )
        self.assertEqual(result.mode, SearchDecisionMode.NO_SEARCH)
        self.assertEqual(result.reason_codes, (SearchDecisionReason.OVERRIDE_DISABLE_SEARCH,))
        self.assertEqual(classifier.calls, [])

    async def test_force_override_requires_search_for_self_contained_text(self) -> None:
        classifier = FakeClassifier(no_search_result())
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("台北捷運營運時間", override=SearchDecisionOverride.FORCE_SEARCH)
        )
        self.assertEqual(result.mode, SearchDecisionMode.SEARCH_REQUIRED)
        self.assertEqual(result.reason_codes, (SearchDecisionReason.OVERRIDE_FORCE_SEARCH,))
        self.assertEqual(classifier.calls, [])

    async def test_ambiguous_request_uses_classifier_without_confidence_threshold(self) -> None:
        classifier = FakeClassifier(search_result(confidence=0.01))
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("比較這兩種設計的取捨")
        )
        self.assertEqual(result.mode, SearchDecisionMode.SEARCH_REQUIRED)
        self.assertEqual(result.confidence, 0.01)
        self.assertEqual(result.decision_source, DecisionSource.CLASSIFIER)
        self.assertEqual(len(classifier.calls), 1)

    async def test_ambiguous_classifier_modes_are_authoritative(self) -> None:
        cases = (
            ("介紹量子糾纏", no_search_result()),
            (
                "4090 拿來跑 ComfyUI 怎麼樣",
                search_result(
                    mode=SearchDecisionMode.SEARCH_PREFERRED,
                    query="ComfyUI 4090 建議",
                ),
            ),
            (
                "這個最近有更新嗎",
                search_result(
                    mode=SearchDecisionMode.SEARCH_REQUIRED,
                    query="Example 最新狀態",
                ),
            ),
        )
        for text, outcome in cases:
            with self.subTest(mode=outcome.mode, text=text):
                classifier = FakeClassifier(outcome)
                result = await SearchDecisionPolicy(classifier).decide(
                    decision_input(text)
                )
                self.assertEqual(result.mode, outcome.mode)
                self.assertEqual(result.decision_source, DecisionSource.CLASSIFIER)

    async def test_ambiguous_required_referential_query_falls_back_without_context(self) -> None:
        classifier = FakeClassifier(search_result(query="它最近有更新嗎"))
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("它最近有更新嗎？")
        )
        self.assertEqual(result.mode, SearchDecisionMode.NO_SEARCH)
        self.assertIsNone(result.standalone_query)
        self.assertEqual(result.freshness, ResearchFreshness.NONE)
        self.assertEqual(result.source_preference, SourcePreference.GENERAL)
        self.assertEqual(result.decision_source, DecisionSource.FALLBACK)
        self.assertEqual(
            result.reason_codes,
            (SearchDecisionReason.INVALID_CLASSIFIER_OUTPUT_FALLBACK,),
        )

    async def test_ambiguous_preferred_referential_query_falls_back_without_context(self) -> None:
        classifier = FakeClassifier(
            search_result(
                mode=SearchDecisionMode.SEARCH_PREFERRED,
                query="它最近的更新",
            )
        )
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("它最近有更新嗎？")
        )
        self.assertEqual(result.mode, SearchDecisionMode.NO_SEARCH)
        self.assertIsNone(result.standalone_query)
        self.assertEqual(result.decision_source, DecisionSource.FALLBACK)
        self.assertEqual(
            result.reason_codes,
            (SearchDecisionReason.INVALID_CLASSIFIER_OUTPUT_FALLBACK,),
        )

    async def test_ambiguous_referential_query_falls_back_even_with_context(self) -> None:
        reply = SearchDecisionReplyContext(
            author_kind=SearchDecisionAuthorKind.HUMAN,
            text="上一輪談的是 Qwen3.8 27B。",
        )
        classifier = FakeClassifier(search_result(query="它最近有更新嗎"))
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("它最近有更新嗎？", selected_reply=reply)
        )
        self.assertEqual(result.mode, SearchDecisionMode.NO_SEARCH)
        self.assertIsNone(result.standalone_query)
        self.assertEqual(result.decision_source, DecisionSource.FALLBACK)
        self.assertEqual(
            result.reason_codes,
            (SearchDecisionReason.INVALID_CLASSIFIER_OUTPUT_FALLBACK,),
        )

    async def test_ambiguous_resolved_query_with_context_is_accepted(self) -> None:
        reply = SearchDecisionReplyContext(
            author_kind=SearchDecisionAuthorKind.HUMAN,
            text="上一輪談的是 Qwen3.8 27B。",
        )
        classifier = FakeClassifier(search_result(query="Qwen3.8 27B 最新版本"))
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("它最近有更新嗎？", selected_reply=reply)
        )
        self.assertEqual(result.mode, SearchDecisionMode.SEARCH_REQUIRED)
        self.assertEqual(result.standalone_query, "Qwen3.8 27B 最新版本")
        self.assertEqual(result.decision_source, DecisionSource.CLASSIFIER)

    async def test_ambiguous_non_referential_classifier_fields_remain_unchanged(self) -> None:
        classifier_result = search_result(
            mode=SearchDecisionMode.SEARCH_PREFERRED,
            query="ComfyUI 4090 建議",
        )
        classifier = FakeClassifier(classifier_result)
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("4090 拿來跑 ComfyUI 怎麼樣")
        )
        self.assertEqual(result.mode, classifier_result.mode)
        self.assertEqual(result.standalone_query, "4090 拿來跑 ComfyUI 怎麼樣")
        self.assertEqual(result.freshness, classifier_result.freshness)
        self.assertEqual(result.source_preference, classifier_result.source_preference)
        self.assertEqual(result.reason_codes, classifier_result.reason_codes)
        self.assertEqual(result.confidence, classifier_result.confidence)
        self.assertEqual(result.decision_source, DecisionSource.CLASSIFIER)

    async def test_self_contained_qwen_identity_overrides_classifier_query_rewrite(self) -> None:
        classifier_result = search_result(query="Qwen3 27B 最新更新 2026")
        classifier = FakeClassifier(classifier_result)
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("Qwen3.8 27B 最近有哪些值得注意的更新？")
        )
        self.assertEqual(result.mode, SearchDecisionMode.SEARCH_REQUIRED)
        self.assertEqual(
            result.standalone_query,
            "Qwen3.8 27B 最近有哪些值得注意的更新?",
        )
        self.assertEqual(result.freshness, classifier_result.freshness)
        self.assertEqual(result.source_preference, classifier_result.source_preference)
        self.assertEqual(result.reason_codes, classifier_result.reason_codes)
        self.assertEqual(result.confidence, classifier_result.confidence)
        self.assertEqual(result.decision_source, DecisionSource.CLASSIFIER)

    async def test_self_contained_rtx_identity_overrides_classifier_query_rewrite(self) -> None:
        classifier = FakeClassifier(search_result(query="RTX5090 driver issues"))
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("RTX 5090 最近有沒有常見的驅動問題？")
        )
        self.assertEqual(
            result.standalone_query,
            "RTX 5090 最近有沒有常見的驅動問題?",
        )
        self.assertIn("RTX 5090", result.standalone_query)

    async def test_self_contained_preferred_input_is_query_authority(self) -> None:
        classifier = FakeClassifier(
            search_result(
                mode=SearchDecisionMode.SEARCH_PREFERRED,
                query="Expanse sound signature",
            )
        )
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("Dan Clark Audio Expanse 的聲音取向大概是什麼？")
        )
        self.assertEqual(result.mode, SearchDecisionMode.SEARCH_PREFERRED)
        self.assertEqual(
            result.standalone_query,
            "Dan Clark Audio Expanse 的聲音取向大概是什麼?",
        )
        self.assertEqual(result.decision_source, DecisionSource.CLASSIFIER)

    async def test_long_self_contained_input_keeps_bounded_classifier_query(self) -> None:
        classifier = FakeClassifier(
            search_result(
                mode=SearchDecisionMode.SEARCH_PREFERRED,
                query="bounded research summary",
            )
        )
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("x" * 501)
        )
        self.assertEqual(result.mode, SearchDecisionMode.SEARCH_PREFERRED)
        self.assertEqual(result.standalone_query, "bounded research summary")

    async def test_referential_current_price_still_uses_classifier_resolution(self) -> None:
        reply = SearchDecisionReplyContext(
            author_kind=SearchDecisionAuthorKind.BOT_SELF,
            text="Dan Clark Audio Expanse 是一款開放式平板耳機。",
        )
        classifier = FakeClassifier(
            search_result(query="Dan Clark Audio Expanse 目前價格")
        )
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("那它現在多少錢？", selected_reply=reply)
        )
        self.assertEqual(result.mode, SearchDecisionMode.SEARCH_REQUIRED)
        self.assertEqual(result.standalone_query, "Dan Clark Audio Expanse 目前價格")
        self.assertIn(SearchDecisionReason.REFERENTIAL_QUERY_RESOLVED, result.reason_codes)
        self.assertEqual(
            classifier.calls[0].forced_mode,
            SearchDecisionMode.SEARCH_REQUIRED,
        )

    async def test_unknown_antecedent_classifier_no_search_remains_no_search(self) -> None:
        classifier = FakeClassifier(no_search_result())
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("它最近有更新嗎？")
        )
        self.assertEqual(result.mode, SearchDecisionMode.NO_SEARCH)
        self.assertIsNone(result.standalone_query)
        self.assertEqual(result.decision_source, DecisionSource.CLASSIFIER)

    async def test_other_chinese_forms_are_not_referential(self) -> None:
        cases = (
            "其他本地生圖前端",
            "其它方案",
            "ComfyUI 跟其他前端相比",
            "還有其他方法嗎？",
        )
        for text in cases:
            with self.subTest(text=text):
                self.assertFalse(SearchDecisionPolicy._is_referential(text))

    async def test_genuine_chinese_pronouns_remain_referential(self) -> None:
        cases = (
            "它最近有更新嗎？",
            "他現在是誰？",
            "她最近有消息嗎？",
            "那個現在多少錢？",
            "上述版本最近有更新嗎？",
        )
        for text in cases:
            with self.subTest(text=text):
                self.assertTrue(SearchDecisionPolicy._is_referential(text))

    async def test_s2_6_other_query_remains_search_preferred(self) -> None:
        classifier = FakeClassifier(
            search_result(
                mode=SearchDecisionMode.SEARCH_PREFERRED,
                query="ComfyUI 2026 優勢 比較 其他本地生圖前端",
            )
        )
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("ComfyUI 跟其他本地生圖前端比，現在主要優勢在哪？")
        )
        self.assertEqual(result.mode, SearchDecisionMode.SEARCH_PREFERRED)
        self.assertEqual(
            result.standalone_query,
            "ComfyUI 跟其他本地生圖前端比,現在主要優勢在哪?",
        )
        self.assertEqual(result.decision_source, DecisionSource.CLASSIFIER)
        self.assertNotIn(
            SearchDecisionReason.INVALID_CLASSIFIER_OUTPUT_FALLBACK,
            result.reason_codes,
        )

    async def test_ambiguous_classifier_failure_fails_closed_to_no_search(self) -> None:
        cases = {
            SearchDecisionClassifierFailure.TIMEOUT: SearchDecisionReason.CLASSIFIER_FAILURE_FALLBACK,
            SearchDecisionClassifierFailure.AUTHENTICATION: SearchDecisionReason.CLASSIFIER_FAILURE_FALLBACK,
            SearchDecisionClassifierFailure.INVALID_OUTPUT: SearchDecisionReason.INVALID_CLASSIFIER_OUTPUT_FALLBACK,
            SearchDecisionClassifierFailure.EMPTY_RESPONSE: SearchDecisionReason.INVALID_CLASSIFIER_OUTPUT_FALLBACK,
        }
        for failure, reason in cases.items():
            with self.subTest(failure=failure):
                classifier = FakeClassifier(SearchDecisionClassifierError(failure))
                result = await SearchDecisionPolicy(classifier).decide(
                    decision_input("這件事需要外部資料嗎")
                )
                self.assertEqual(result.mode, SearchDecisionMode.NO_SEARCH)
                self.assertEqual(result.decision_source, DecisionSource.FALLBACK)
                self.assertEqual(result.reason_codes, (reason,))

    async def test_referential_required_query_uses_bounded_context_and_forced_mode(self) -> None:
        classifier = FakeClassifier(search_result(query="Dan Clark Audio E3 目前價格"))
        reply = SearchDecisionReplyContext(
            author_kind=SearchDecisionAuthorKind.HUMAN,
            text="我在考慮 Dan Clark Audio E3。",
        )
        result = await SearchDecisionPolicy(classifier).decide(
            decision_input("請幫我查它現在多少錢", selected_reply=reply)
        )
        self.assertEqual(result.mode, SearchDecisionMode.SEARCH_REQUIRED)
        self.assertEqual(result.standalone_query, "Dan Clark Audio E3 目前價格")
        self.assertIn(SearchDecisionReason.REFERENTIAL_QUERY_RESOLVED, result.reason_codes)
        self.assertEqual(classifier.calls[0].forced_mode, SearchDecisionMode.SEARCH_REQUIRED)

    async def test_referential_required_query_without_context_fails_closed(self) -> None:
        classifier = FakeClassifier(search_result())
        with self.assertRaises(RequiredSearchQueryResolutionError) as context:
            await SearchDecisionPolicy(classifier).decide(
                decision_input("請幫我查它現在多少錢")
            )
        self.assertEqual(context.exception.reason, "missing_context")
        self.assertEqual(classifier.calls, [])

    async def test_required_classifier_failure_or_downgrade_never_fabricates_query(self) -> None:
        reply = SearchDecisionReplyContext(
            author_kind=SearchDecisionAuthorKind.BOT_OTHER,
            text="這台裝置是 Example X。",
        )
        cases = (
            (FakeClassifier(no_search_result()), "classifier_downgrade"),
            (
                FakeClassifier(search_result(query="它現在價格")),
                "classifier_unresolved",
            ),
            (
                FakeClassifier(
                    SearchDecisionClassifierError(SearchDecisionClassifierFailure.TIMEOUT)
                ),
                "classifier_failure",
            ),
        )
        for classifier, expected_reason in cases:
            with self.subTest(expected_reason=expected_reason):
                with self.assertRaises(RequiredSearchQueryResolutionError) as context:
                    await SearchDecisionPolicy(classifier).decide(
                        decision_input("請查它的最新版本", selected_reply=reply)
                    )
                self.assertEqual(context.exception.reason, expected_reason)

    async def test_recent_context_is_forwarded_without_identity_fields(self) -> None:
        turn = SearchDecisionContextTurn(
            role=SearchDecisionContextRole.USER,
            author_kind=SearchDecisionAuthorKind.HUMAN,
            text="上一輪提到 Example Y。",
        )
        classifier = FakeClassifier(no_search_result())
        await SearchDecisionPolicy(classifier).decide(
            decision_input("你覺得需要查資料嗎", recent_context=(turn,))
        )
        forwarded = classifier.calls[0]
        self.assertEqual(forwarded.recent_context, (turn,))
        self.assertFalse(hasattr(forwarded, "user_id"))
        self.assertFalse(hasattr(forwarded, "display_name"))


class SearchDecisionContractTests(unittest.TestCase):
    def test_contracts_are_frozen_and_bounded(self) -> None:
        value = decision_input("有效文字")
        with self.assertRaises(FrozenInstanceError):
            value.current_text = "mutated"
        with self.assertRaises(ValueError):
            decision_input("x" * 3001)
        with self.assertRaises(ValueError):
            decision_input("x", has_images=True, image_count=0)
        with self.assertRaises(ValueError):
            decision_input("bad\x00text")
        turns = tuple(
            SearchDecisionContextTurn(
                role=SearchDecisionContextRole.USER,
                author_kind=SearchDecisionAuthorKind.HUMAN,
                text=f"turn {index}",
            )
            for index in range(5)
        )
        with self.assertRaises(ValueError):
            decision_input("x", recent_context=turns)

    def test_query_contract_nfkc_whitespace_blank_and_bound(self) -> None:
        result = search_result(query="  Ｐｙｔｈｏｎ   latest   version  ")
        self.assertEqual(result.standalone_query, "Python latest version")
        with self.assertRaises(ValueError):
            search_result(query="   ")
        with self.assertRaises(ValueError):
            search_result(query="x" * 501)

    def test_search_decision_module_is_isolated_from_legacy_policy(self) -> None:
        module_root = Path(__file__).parents[1] / "services" / "search_decision"
        source = "\n".join(path.read_text(encoding="utf-8") for path in module_root.glob("*.py"))
        self.assertNotIn("services.search.", source)
        self.assertNotIn("services.research.", source)
        self.assertNotIn("SearchPolicy", source)
        self.assertNotIn("SearchOrchestrator", source)


if __name__ == "__main__":
    unittest.main()
