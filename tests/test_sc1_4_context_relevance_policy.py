"""Executable SC1-4B contract for the isolated context-relevance selector."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
import unittest

from services.context_relevance import (
    BUDGET_PROTECTED_PRIORITIES,
    BUDGET_REMOVAL_ORDER,
    P0_MANDATORY_SOURCES,
    AmbientContextCandidate,
    ContextBudgetFailureCode,
    ContextConfidence,
    ContextDependencyMode,
    HistoricalReferenceIntent,
    ContextPriority,
    ContextReasonCode,
    ContextRelevanceInput,
    ContextRelevanceSelector,
    ContextSelectionSource,
    DirectReplyCandidate,
    FormalExchange,
    FormalExchangeIntegrityError,
)


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_CHARACTERIZATION_SHA256 = (
    "5771D8F5C6BF49A274DAC62354E8AEB071803507D6250CFEA11B661E47171062"
)
HISTORICAL_CHARACTERIZATION_FIXTURE_PATH = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "sc1_4a"
    / "SC1_4A_CONTEXT_RELEVANCE_CHARACTERIZATION_TEST_FROZEN.txt"
)


def _ambient(
    candidate_id: str,
    text: str,
    *,
    author_id: int = 100,
    position: int,
) -> AmbientContextCandidate:
    return AmbientContextCandidate(
        candidate_id=candidate_id,
        text=text,
        author_id=author_id,
        position=position,
    )


def _exchange(
    exchange_id: str,
    user_text: str,
    assistant_text: str = "完整回答",
    *,
    author_id: int = 100,
    position: int,
    user_candidate_id: str | None = None,
    assistant_candidate_id: str | None = None,
) -> FormalExchange:
    return FormalExchange(
        exchange_id=exchange_id,
        user_candidate_id=user_candidate_id or f"{exchange_id}-user",
        assistant_candidate_id=assistant_candidate_id or f"{exchange_id}-assistant",
        user_text=user_text,
        assistant_text=assistant_text,
        user_author_id=author_id,
        position=position,
    )


def _reply(
    candidate_id: str,
    text: str,
    *,
    author_id: int = 100,
) -> DirectReplyCandidate:
    return DirectReplyCandidate(
        candidate_id=candidate_id,
        text=text,
        author_id=author_id,
    )


def _select(
    current_text: str,
    *,
    current_author_id: int = 100,
    formal: tuple[FormalExchange, ...] = (),
    ambient: tuple[AmbientContextCandidate, ...] = (),
    reply: DirectReplyCandidate | None = None,
    summary_available: bool = False,
    creator_return_self_reference_allowed: bool = False,
):
    return ContextRelevanceSelector().select(
        ContextRelevanceInput(
            current_text=current_text,
            current_author_id=current_author_id,
            formal_exchanges=formal,
            ambient_candidates=ambient,
            direct_reply=reply,
            summary_available=summary_available,
            creator_return_self_reference_allowed=(
                creator_return_self_reference_allowed
            ),
        )
    )


def _selected_priorities(plan) -> dict[tuple[ContextSelectionSource, str | None], ContextPriority]:
    return {
        (item.source, item.candidate_id): item.priority
        for item in plan.priority_assignments
    }


class Sc14PromotedCaseContractTests(unittest.TestCase):
    def test_cr01_fresh_topic_suppresses_unrelated_conversation(self) -> None:
        plan = _select(
            "黑洞是怎麼形成的？",
            formal=(_exchange("keyboard", "我的鍵盤最近有點問題", position=1),),
            ambient=(_ambient("keyboard-live", "是哪個按鍵？", position=2),),
            summary_available=True,
        )

        self.assertEqual(plan.dependency_mode, ContextDependencyMode.FRESH_SELF_CONTAINED)
        self.assertEqual(plan.selected_formal_exchange_ids, ())
        self.assertEqual(plan.selected_ambient_candidate_ids, ())
        self.assertFalse(plan.include_summary)
        self.assertIn(ContextReasonCode.FRESH_CONTEXT_SUPPRESSED, plan.reason_codes)

    def test_cr02_short_follow_up_keeps_one_complete_formal_exchange(self) -> None:
        exchange = _exchange(
            "power",
            "RTX 4090 功耗大概多少？",
            "額定與峰值功耗不同。",
            position=10,
            user_candidate_id="power-user",
        )
        plan = _select(
            "那 5090 呢？",
            formal=(exchange,),
            ambient=(
                _ambient("power-user", "RTX 4090 功耗大概多少？", position=9),
            ),
        )

        self.assertEqual(plan.dependency_mode, ContextDependencyMode.LOCAL_FOLLOW_UP)
        self.assertEqual(plan.selected_formal_exchange_ids, ("power",))
        self.assertEqual(plan.selected_ambient_candidate_ids, ())
        self.assertIn(ContextReasonCode.COMPLETE_FORMAL_EXCHANGE, plan.reason_codes)
        self.assertIn(ContextReasonCode.DUPLICATE_SOURCE_SUPPRESSED, plan.reason_codes)

    def test_cr03_pronoun_follow_up_keeps_minimal_raw_antecedent(self) -> None:
        plan = _select(
            "它能跑這個模型嗎？",
            ambient=(
                _ambient("older", "今天的天氣不錯。", position=1),
                _ambient("machine", "我昨天買了一台 Mac mini。", position=2),
            ),
        )

        self.assertEqual(plan.dependency_mode, ContextDependencyMode.LOCAL_FOLLOW_UP)
        self.assertEqual(plan.selected_ambient_candidate_ids, ("machine",))
        self.assertEqual(plan.selected_formal_exchange_ids, ())
        self.assertFalse(plan.include_summary)

    def test_cr04_explicit_reply_is_mandatory_and_excludes_unrelated_ambient(self) -> None:
        plan = _select(
            "這個如果跑 Q6 夠嗎？",
            reply=_reply("older-card", "我考慮買 32GB 顯存卡。"),
            ambient=tuple(
                _ambient(f"noise-{index}", f"無關話題 {index}", position=index)
                for index in range(1, 4)
            ),
            summary_available=True,
        )

        self.assertEqual(plan.dependency_mode, ContextDependencyMode.EXPLICIT_REPLY)
        self.assertTrue(plan.include_reply)
        self.assertTrue(plan.reply_required)
        self.assertEqual(plan.reply_candidate_id, "older-card")
        self.assertEqual(plan.selected_ambient_candidate_ids, ())
        self.assertEqual(plan.selected_formal_exchange_ids, ())
        self.assertFalse(plan.include_summary)

    def test_cr05_reply_wins_over_conflicting_ambient_entity(self) -> None:
        plan = _select(
            "那功耗呢？",
            reply=_reply("reply-model", "我說的是 RTX 5090。"),
            ambient=(
                _ambient("conflict", "另一位使用者正在講 RX 9070。", author_id=200, position=1),
            ),
        )

        self.assertEqual(plan.dependency_mode, ContextDependencyMode.EXPLICIT_REPLY)
        self.assertEqual(plan.reply_candidate_id, "reply-model")
        self.assertEqual(plan.selected_ambient_candidate_ids, ())

    def test_cr06_cross_author_reference_admits_bounded_attributed_support(self) -> None:
        ambient = (
            _ambient("a", "我下週要去大阪。", author_id=101, position=1),
            _ambient("b", "大阪現在很熱。", author_id=102, position=2),
        )
        plan = _select("他剛剛說要去哪？", current_author_id=103, ambient=ambient)

        self.assertEqual(plan.dependency_mode, ContextDependencyMode.LOCAL_FOLLOW_UP)
        self.assertEqual(plan.selected_ambient_candidate_ids, ("a", "b"))
        self.assertLessEqual(len(plan.selected_ambient_candidate_ids), 2)
        self.assertIn(ContextReasonCode.CROSS_AUTHOR_RECENT_SUPPORT, plan.reason_codes)
        priorities = _selected_priorities(plan)
        self.assertEqual(
            priorities[(ContextSelectionSource.AMBIENT, "a")],
            ContextPriority.P2_DEPENDENCY,
        )
        self.assertEqual(
            priorities[(ContextSelectionSource.AMBIENT, "b")],
            ContextPriority.P3_SUPPORTING,
        )

    def test_cr07_topic_switch_fails_conservative_with_one_newest_item(self) -> None:
        plan = _select(
            "你覺得湯底選哪個？",
            ambient=(
                _ambient("hardware", "我的主機是 13700K。", position=1),
                _ambient("meal", "晚餐想吃拉麵。", position=2),
            ),
        )

        self.assertEqual(plan.dependency_mode, ContextDependencyMode.AMBIGUOUS_SHORT)
        self.assertEqual(plan.selected_ambient_candidate_ids, ("meal",))
        self.assertNotIn("hardware", plan.selected_ambient_candidate_ids)
        self.assertTrue(plan.fallback_used)

    def test_cr08_stable_topic_overlap_excludes_old_topic(self) -> None:
        ambient = (
            _ambient("a1", "TOPIC-A first", position=1),
            _ambient("a2", "TOPIC-A second", position=2),
            _ambient("a3", "TOPIC-A third", position=3),
            _ambient("b1", "TOPIC-B first", position=4),
            _ambient("b2", "TOPIC-B second", position=5),
        )
        plan = _select("TOPIC-B 接下來呢？", ambient=ambient)

        self.assertEqual(plan.dependency_mode, ContextDependencyMode.LOCAL_FOLLOW_UP)
        self.assertEqual(plan.selected_ambient_candidate_ids, ("b1", "b2"))
        self.assertTrue(
            {"a1", "a2", "a3"}.isdisjoint(plan.selected_ambient_candidate_ids)
        )

    def test_cr09_local_raw_antecedent_suppresses_summary(self) -> None:
        plan = _select(
            "它顯存多少？",
            ambient=(_ambient("raw-gpu", "我的 GPU 是 RTX 4090。", position=1),),
            summary_available=True,
        )

        self.assertEqual(plan.dependency_mode, ContextDependencyMode.LOCAL_FOLLOW_UP)
        self.assertEqual(plan.selected_ambient_candidate_ids, ("raw-gpu",))
        self.assertFalse(plan.include_summary)

    def test_cr10_direct_reply_occurs_once_and_distinct_ambient_is_not_admitted(self) -> None:
        plan = _select(
            "這個呢？",
            reply=_reply("target", "被回覆的訊息"),
            ambient=(
                _ambient("target", "被回覆的訊息", position=1),
                _ambient("distinct", "另一個訊息", position=2),
            ),
        )

        self.assertTrue(plan.include_reply)
        self.assertEqual(plan.reply_candidate_id, "target")
        self.assertEqual(plan.selected_ambient_candidate_ids, ())
        self.assertIn(ContextReasonCode.DUPLICATE_SOURCE_SUPPRESSED, plan.reason_codes)

    def test_cr11a_observable_identifier_survives_selection_before_budget(self) -> None:
        ambient = (
            _ambient("relevant", "推理服務的 context_limit 設成 32768。", position=1),
            *tuple(
                _ambient(f"noise-{index}", f"無關訊息 {index}", position=index)
                for index in range(2, 7)
            ),
        )
        plan = _select("剛剛那個 context_limit 設定是多少？", ambient=ambient)

        self.assertEqual(plan.selected_ambient_candidate_ids, ("relevant",))
        self.assertIn(ContextReasonCode.LOCAL_IDENTIFIER_OVERLAP, plan.reason_codes)
        self.assertNotIn("noise-6", plan.selected_ambient_candidate_ids)

    def test_cr11b_explicit_reply_has_executable_budget_failure_contract(self) -> None:
        plan = _select("還能再縮短嗎？", reply=_reply("mandatory", "必要的回覆內容"))
        priorities = _selected_priorities(plan)

        self.assertEqual(
            priorities[(ContextSelectionSource.DIRECT_REPLY, "mandatory")],
            ContextPriority.P1_DIRECT_REPLY,
        )
        self.assertEqual(
            plan.required_context_failure_code,
            ContextBudgetFailureCode.DIRECT_REPLY_BUDGET_UNSATISFIABLE,
        )
        self.assertNotIn(ContextPriority.P1_DIRECT_REPLY, BUDGET_REMOVAL_ORDER)

    def test_cr12_self_contained_question_suppresses_long_conversation(self) -> None:
        formal = tuple(
            _exchange(f"formal-{index}", f"舊對話 {index}", position=index)
            for index in range(1, 11)
        )
        ambient = tuple(
            _ambient(f"ambient-{index}", f"多人舊訊息 {index}", position=index)
            for index in range(11, 16)
        )
        plan = _select(
            "請獨立解釋光合作用的基本機制。",
            formal=formal,
            ambient=ambient,
            summary_available=True,
        )

        self.assertEqual(plan.dependency_mode, ContextDependencyMode.FRESH_SELF_CONTAINED)
        self.assertEqual(plan.selected_formal_exchange_ids, ())
        self.assertEqual(plan.selected_ambient_candidate_ids, ())
        self.assertFalse(plan.include_summary)

    def test_fresh_self_contained_precedes_incidental_stale_overlap(self) -> None:
        plan = _select(
            "請獨立解釋光合作用的基本機制。",
            ambient=(
                _ambient("stale-overlap", "先前提過光合作用的基本機制。", position=1),
            ),
            summary_available=True,
        )
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.FRESH_SELF_CONTAINED)
        self.assertEqual(plan.selected_ambient_candidate_ids, ())
        self.assertFalse(plan.include_summary)

    def test_generic_question_grammar_overlap_is_not_relevance_evidence(self) -> None:
        fixtures = (
            ("黑洞是怎麼形成的？", "白洞是怎麼形成的？"),
            ("黑洞是怎麼形成的？", "公司文化是如何形成的？"),
            ("哪個國家人口最多？", "哪個城市人口最多？"),
        )
        for current, stale_text in fixtures:
            with self.subTest(current=current, stale=stale_text):
                plan = _select(
                    current,
                    ambient=(_ambient("stale", stale_text, position=1),),
                    summary_available=True,
                )
                self.assertEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.FRESH_SELF_CONTAINED,
                )
                self.assertEqual(plan.selected_ambient_candidate_ids, ())
                self.assertFalse(plan.include_summary)

    def test_complete_imperative_is_fresh_without_a_question_mark(self) -> None:
        plan = _select(
            "列出三個改善睡眠的方法。",
            ambient=(_ambient("stale", "昨天討論另一個方法。", position=1),),
            summary_available=True,
        )
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.FRESH_SELF_CONTAINED)
        self.assertEqual(plan.selected_ambient_candidate_ids, ())
        self.assertFalse(plan.include_summary)

    def test_fully_scoped_opinion_question_is_fresh(self) -> None:
        plan = _select(
            "你覺得量子計算的主要風險是什麼？",
            ambient=(_ambient("stale", "先前的晚餐選項。", position=1),),
        )
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.FRESH_SELF_CONTAINED)
        self.assertEqual(plan.selected_ambient_candidate_ids, ())

    def test_generic_fully_scoped_questions_are_fresh(self) -> None:
        stale = (_ambient("stale", "unrelated prior context", position=1),)
        for current in ("Is Earth round?", "地球是圓的嗎？"):
            with self.subTest(current=current):
                plan = _select(current, ambient=stale, summary_available=True)
                self.assertEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.FRESH_SELF_CONTAINED,
                )
                self.assertEqual(plan.selected_ambient_candidate_ids, ())
                self.assertFalse(plan.include_summary)

    def test_generic_scoped_imperatives_are_fresh(self) -> None:
        stale = (_ambient("stale", "unrelated prior context", position=1),)
        for current in ("幫我規劃三天台北行程。", "寫一首關於春天的短詩。"):
            with self.subTest(current=current):
                plan = _select(current, ambient=stale, summary_available=True)
                self.assertEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.FRESH_SELF_CONTAINED,
                )
                self.assertEqual(plan.selected_ambient_candidate_ids, ())
                self.assertFalse(plan.include_summary)


class HardNegativeDependencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stale_formal = (_exchange("stale", "server rack maintenance", position=1),)
        self.stale_ambient = (
            _ambient("stale-live", "weather station telemetry", position=2),
        )

    def _assert_fresh(self, text: str) -> None:
        plan = _select(
            text,
            formal=self.stale_formal,
            ambient=self.stale_ambient,
            summary_available=True,
        )
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.FRESH_SELF_CONTAINED)
        self.assertEqual(plan.selected_formal_exchange_ids, ())
        self.assertEqual(plan.selected_ambient_candidate_ids, ())
        self.assertFalse(plan.include_summary)

    def test_hn01_naples_is_not_a_standalone_demonstrative(self) -> None:
        self._assert_fresh("那不勒斯在哪個國家？")

    def test_hn02_this_month_is_not_an_anaphoric_this(self) -> None:
        self._assert_fresh("這個月有幾天？")

    def test_hn03_idiom_is_not_a_cross_author_reference(self) -> None:
        self._assert_fresh("他山之石是什麼意思？")

    def test_hn04_which_country_is_not_automatically_dependent(self) -> None:
        self._assert_fresh("哪個國家人口最多？")

    def test_hn05_standalone_demonstrative_ellipsis_is_a_follow_up(self) -> None:
        plan = _select(
            "那 5090 呢？",
            formal=(_exchange("model", "RTX 4090 功耗大概多少？", position=1),),
        )
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.LOCAL_FOLLOW_UP)
        self.assertEqual(plan.selected_formal_exchange_ids, ("model",))

    def test_hn06_object_pronoun_is_a_local_follow_up(self) -> None:
        plan = _select(
            "它能跑這個模型嗎？",
            ambient=(_ambient("antecedent", "我買了一台 Mac mini。", position=1),),
        )
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.LOCAL_FOLLOW_UP)
        self.assertEqual(plan.selected_ambient_candidate_ids, ("antecedent",))

    def test_hn07_temporal_speech_reference_is_bounded_cross_author(self) -> None:
        ambient = tuple(
            _ambient(f"speaker-{index}", f"訊息 {index}", author_id=200 + index, position=index)
            for index in range(1, 5)
        )
        plan = _select("他剛剛說要去哪？", current_author_id=100, ambient=ambient)
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.LOCAL_FOLLOW_UP)
        self.assertEqual(plan.selected_ambient_candidate_ids, ("speaker-3", "speaker-4"))

    def test_cross_author_reference_excludes_current_requester_noise(self) -> None:
        plan = _select(
            "他剛剛說要去哪？",
            current_author_id=100,
            ambient=(
                _ambient("speaker", "我剛剛說要去旅行。", author_id=200, position=1),
                _ambient("self", "我自己的更新。", author_id=100, position=99),
            ),
        )
        self.assertEqual(plan.selected_ambient_candidate_ids, ("speaker",))

    def test_cross_author_reference_keeps_evidence_chain_over_newer_noise(self) -> None:
        plan = _select(
            "他剛剛說要去哪？",
            current_author_id=100,
            ambient=(
                _ambient("a", "我下週要去大阪。", author_id=201, position=1),
                _ambient("b", "大阪現在很熱。", author_id=202, position=2),
                _ambient("self", "我今天喝咖啡。", author_id=100, position=3),
                _ambient("noise", "伺服器部署完成。", author_id=203, position=4),
            ),
        )
        self.assertEqual(plan.selected_ambient_candidate_ids, ("a", "b"))
        priorities = _selected_priorities(plan)
        self.assertEqual(
            priorities[(ContextSelectionSource.AMBIENT, "a")],
            ContextPriority.P2_DEPENDENCY,
        )
        self.assertEqual(
            priorities[(ContextSelectionSource.AMBIENT, "b")],
            ContextPriority.P3_SUPPORTING,
        )

    def test_polite_and_embedded_cross_author_constructions_keep_speaker_evidence(self) -> None:
        chinese = _select(
            "請問他剛剛說要去哪？",
            current_author_id=100,
            ambient=(
                _ambient("a", "我下週要去大阪。", author_id=201, position=1),
                _ambient("b", "大阪現在很熱。", author_id=202, position=2),
            ),
        )
        english = _select(
            "Do you know where he just said he was going?",
            current_author_id=100,
            ambient=(
                _ambient("a", "I am going to Kyoto.", author_id=201, position=1),
                _ambient("b", "Kyoto is warm.", author_id=202, position=2),
            ),
        )
        self.assertEqual(chinese.dependency_mode, ContextDependencyMode.LOCAL_FOLLOW_UP)
        self.assertEqual(chinese.selected_ambient_candidate_ids, ("a", "b"))
        self.assertEqual(english.dependency_mode, ContextDependencyMode.LOCAL_FOLLOW_UP)
        self.assertEqual(english.selected_ambient_candidate_ids, ("a", "b"))

    def test_cross_author_temporal_speech_is_detected_in_natural_word_orders(self) -> None:
        ambient = (
            _ambient(
                "a",
                "他剛剛說要去京都。她剛才說了京都，也提到京都。 "
                "He just said he was going to Kyoto.",
                author_id=201,
                position=1,
            ),
            _ambient("b", "京都很暖和。 Kyoto is warm.", author_id=202, position=2),
            _ambient("noise", "The server restarted.", author_id=203, position=3),
        )
        for current in (
            "你知道他剛剛說要去哪嗎？",
            "我想知道她剛才說了什麼？",
            "請問剛剛他說要去哪？",
            "你知道剛才她提到什麼嗎？",
            "Do you know if he just said where he was going?",
            "Where did he just say he was going?",
        ):
            with self.subTest(current=current):
                plan = _select(current, current_author_id=100, ambient=ambient)
                self.assertEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.LOCAL_FOLLOW_UP,
                )
                self.assertEqual(plan.selected_ambient_candidate_ids, ("a", "b"))

    def test_hn08_explicit_long_range_construction_admits_summary(self) -> None:
        plan = _select("之前我們講的那張卡呢？", summary_available=True)
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.LONG_RANGE_REFERENCE)
        self.assertTrue(plan.include_summary)
        self.assertIn(ContextReasonCode.LONG_RANGE_SUMMARY, plan.reason_codes)

    def test_hn09_independent_explanation_is_fresh(self) -> None:
        self._assert_fresh("請獨立解釋光合作用的基本機制。")

    def test_hn10_complete_black_hole_question_is_fresh(self) -> None:
        self._assert_fresh("黑洞是怎麼形成的？")

    def test_lexicalized_past_tense_is_not_a_long_range_reference(self) -> None:
        plan = _select("過去式是什麼意思？", summary_available=True)
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.FRESH_SELF_CONTAINED)
        self.assertFalse(plan.include_summary)

    def test_metalinguistic_long_range_words_do_not_admit_summary(self) -> None:
        for current in (
            "What is the difference between earlier and later?",
            "What does previously mean?",
            "What does the phrase last time mean?",
            'What does the phrase "remember when" mean?',
            "What is the meaning of last time?",
            "「之前」是什麼意思？",
            "「你還記得」這句話是什麼意思？",
        ):
            with self.subTest(current=current):
                plan = _select(current, summary_available=True)
                self.assertEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.FRESH_SELF_CONTAINED,
                )
                self.assertFalse(plan.include_summary)

    def test_standalone_demonstrative_dependency_is_not_suppressed_as_fresh(self) -> None:
        plan = _select(
            "這要怎麼設定？",
            ambient=(_ambient("antecedent", "前一個設定項目。", position=1),),
        )
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.LOCAL_FOLLOW_UP)
        self.assertEqual(plan.selected_ambient_candidate_ids, ("antecedent",))

    def test_uncertain_english_auxiliary_pronoun_is_ambiguous(self) -> None:
        plan = _select(
            "Can it run?",
            ambient=(_ambient("antecedent", "A recently mentioned machine.", position=1),),
        )
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.AMBIGUOUS_SHORT)
        self.assertEqual(plan.selected_ambient_candidate_ids, ("antecedent",))

    def test_embedded_anaphora_after_request_prefix_remains_local(self) -> None:
        antecedent = (_ambient("antecedent", "先前的失敗與設定。", position=1),)
        for current in ("請說明它為什麼失敗。", "請解釋這個設定。"):
            with self.subTest(current=current):
                plan = _select(current, ambient=antecedent)
                self.assertEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.LOCAL_FOLLOW_UP,
                )
                self.assertEqual(plan.selected_ambient_candidate_ids, ("antecedent",))

    def test_uncertain_english_pronoun_fails_conservative_not_high_local(self) -> None:
        antecedent = (_ambient("antecedent", "unrelated stale context", position=1),)
        for current in (
            "Please explain why it failed.",
            "Explain why it rains.",
            "Is it raining?",
        ):
            with self.subTest(current=current):
                plan = _select(current, ambient=antecedent)
                self.assertEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.AMBIGUOUS_SHORT,
                )
                self.assertEqual(plan.confidence, ContextConfidence.LOW)
                self.assertLessEqual(len(plan.selected_ambient_candidate_ids), 1)

    def test_intra_request_antecedent_does_not_pull_external_context(self) -> None:
        stale = (_ambient("stale", "unrelated stale context", position=1),)
        for current in (
            "I bought a laptop. Can it run games?",
            "The server uses model-x. Is that compatible with Python?",
        ):
            with self.subTest(current=current):
                plan = _select(current, ambient=stale)
                self.assertEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.FRESH_SELF_CONTAINED,
                )
                self.assertEqual(plan.selected_ambient_candidate_ids, ())

    def test_acknowledgement_clause_is_not_an_intra_request_antecedent(self) -> None:
        antecedent = (_ambient("antecedent", "A machine was discussed.", position=1),)
        for current in (
            "Okay. Can it run?",
            "Thanks. Can it run?",
            "Wait! Can it run?",
            "Sounds good. Can it run?",
            "No problem. Can it run?",
            "All right. Can it run?",
            "Makes sense. Can it run?",
            "Fair enough. Can it run?",
            "Good point. Can it run?",
        ):
            with self.subTest(current=current):
                plan = _select(current, ambient=antecedent)
                self.assertEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.AMBIGUOUS_SHORT,
                )
                self.assertEqual(plan.selected_ambient_candidate_ids, ("antecedent",))

    def test_relative_and_fixed_pronoun_constructions_are_self_contained(self) -> None:
        stale = (_ambient("stale", "unrelated stale context", position=1),)
        for current in (
            "What is a protocol that prevents routing loops?",
            "Explain the fact that water freezes at zero degrees.",
            "What does it mean to be human?",
        ):
            with self.subTest(current=current):
                plan = _select(current, ambient=stale)
                self.assertEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.FRESH_SELF_CONTAINED,
                )
                self.assertEqual(plan.selected_ambient_candidate_ids, ())


class ChineseIntraRequestAntecedentHardeningTests(unittest.TestCase):
    def test_acknowledgement_clause_keeps_external_reference_eligible(self) -> None:
        antecedent = (
            _ambient("antecedent", "我剛買了一台 Mac mini。", position=1),
        )
        for current in (
            "好的沒問題。它能跑嗎？",
            "我知道了。它能跑嗎？",
            "聽起來不錯。這個能跑嗎？",
            "謝謝你的說明。它能跑嗎？",
            "了解你的意思了。它適合嗎？",
            "收到，謝謝說明。這個可以嗎？",
        ):
            with self.subTest(current=current):
                plan = _select(current, ambient=antecedent)
                self.assertNotEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.FRESH_SELF_CONTAINED,
                )
                self.assertEqual(
                    plan.selected_ambient_candidate_ids,
                    ("antecedent",),
                )

    def test_predicative_demonstrative_clause_keeps_external_reference_eligible(
        self,
    ) -> None:
        antecedent = (
            _ambient("antecedent", "我剛買了一台 Mac mini。", position=1),
        )
        for current in (
            "這樣很好。它能跑嗎？",
            "這真的很好。它能跑嗎？",
            "那就好。它能跑嗎？",
            "這很合理。這個能跑嗎？",
            "這樣可以。它支援嗎？",
            "那很好。這個能用嗎？",
            "這確實不錯。它適合嗎？",
        ):
            with self.subTest(current=current):
                plan = _select(current, ambient=antecedent)
                self.assertNotEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.FRESH_SELF_CONTAINED,
                )
                self.assertEqual(
                    plan.selected_ambient_candidate_ids,
                    ("antecedent",),
                )

    def test_referential_noun_phrase_keeps_true_intra_request_reference(self) -> None:
        stale = (_ambient("stale", "完全無關的舊訊息。", position=1),)
        for current in (
            "我買了一台筆電。它能跑遊戲嗎？",
            "這台伺服器使用 model-x。這個設定相容嗎？",
            "我建立了一個新專案。它需要資料庫嗎？",
            "這個服務使用 worker-17。這個識別碼有效嗎？",
            "我買了一台新電腦。這台設備需要升級嗎？",
            "我建立了一個新服務。這個服務需要快取嗎？",
        ):
            with self.subTest(current=current):
                plan = _select(current, ambient=stale)
                self.assertEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.FRESH_SELF_CONTAINED,
                )
                self.assertEqual(plan.selected_ambient_candidate_ids, ())


class ChineseDiscourseNaHardeningTests(unittest.TestCase):
    def test_discourse_na_before_complete_clause_does_not_admit_stale_context(
        self,
    ) -> None:
        stale = (
            _ambient("stale", "昨天在討論伺服器機櫃。", position=1),
        )
        for current in (
            "那，黑洞是怎麼形成的？",
            "那，請解釋光合作用。",
            "那，量子計算是什麼？",
            "那, 地球為什麼會有四季？",
            "那：請介紹量子糾纏。",
            "那，請列出三個可行選項。",
            "那：請說明這項原則。",
        ):
            with self.subTest(current=current):
                plan = _select(current, ambient=stale)
                self.assertEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.FRESH_SELF_CONTAINED,
                )
                self.assertEqual(plan.selected_formal_exchange_ids, ())
                self.assertEqual(plan.selected_ambient_candidate_ids, ())
                self.assertFalse(plan.include_summary)

    def test_elliptical_na_keeps_prior_context_eligible(self) -> None:
        antecedent = (
            _ambient("antecedent", "先前提供的選項與設定。", position=1),
        )
        for current in (
            "那 5090 呢？",
            "那，5090呢？",
            "那這個呢？",
            "那，這個呢？",
            "那下一步呢？",
            "那，下一步呢？",
            "那，這個如何？",
        ):
            with self.subTest(current=current):
                plan = _select(current, ambient=antecedent)
                self.assertEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.LOCAL_FOLLOW_UP,
                )
                self.assertEqual(
                    plan.selected_ambient_candidate_ids,
                    ("antecedent",),
                )


class LongRangeExternalTemporalHardeningTests(unittest.TestCase):
    def test_external_temporal_wording_does_not_admit_conversation_summary(self) -> None:
        for current in (
            "Earlier this year, what happened to Nvidia?",
            "Earlier versions of Python used what syntax?",
            "What happened previously in World War II?",
            "上次颱風是哪一天？",
            "之前的 Windows 版本有哪些差異？",
            "上次月經是什麼時候？",
            "之前的演講是什麼時候？",
        ):
            with self.subTest(current=current):
                plan = _select(current, summary_available=True)
                self.assertNotEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.LONG_RANGE_REFERENCE,
                )
                self.assertFalse(plan.include_summary)
                self.assertNotIn(
                    ContextReasonCode.LONG_RANGE_SUMMARY,
                    plan.reason_codes,
                )

    def test_explicit_discourse_long_range_controls_still_admit_summary(self) -> None:
        for current in (
            "之前我們聊的方案呢？",
            "上次你提到的設定是多少？",
            "你還記得我們之前說的那張卡嗎？",
            "What did we discuss earlier?",
            "Continue the plan we discussed previously.",
        ):
            with self.subTest(current=current):
                plan = _select(current, summary_available=True)
                self.assertEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.LONG_RANGE_REFERENCE,
                )
                self.assertTrue(plan.include_summary)
                self.assertIn(
                    ContextReasonCode.LONG_RANGE_SUMMARY,
                    plan.reason_codes,
                )


class HistoricalReferenceIntentAuthorityTests(unittest.TestCase):
    """D4A1's additive authority for specific shared-history retrieval."""

    def test_high_precision_public_intent_table(self) -> None:
        cases = {
            HistoricalReferenceIntent.SPECIFIC_PRIOR_EVENT: (
                "你之前問我什麼？",
                "你剛剛問了我什麼？",
                "你之前說了什麼？",
                "可以再複述一次你之前的問題嗎？",
                "我們上次聊了什麼？",
                "你還記得之前我們談過什麼嗎？",
                "你之前有沒有跟我說過這件事？",
                '你之前說過 "500 Internal Server Error" 嗎？',
                "What did you ask me earlier?",
                "What did we talk about last time?",
                "What did you say before?",
                "Do you remember what we discussed previously?",
            ),
            HistoricalReferenceIntent.GENERIC_CONTINUITY: (
                "你還記得我嗎？",
                "你還認得我嗎？",
                "Do you remember me?",
            ),
            HistoricalReferenceIntent.RETURN_AFTER_ABSENCE: (
                "好久不見",
                "我很久沒來了",
                "Long time no see.",
                "I haven't been here for a while.",
            ),
            HistoricalReferenceIntent.TIMING_QUERY: (
                "我們多久沒聊天了？",
                "我們上次是什麼時候聊的？",
                "距離我們上次聊天多久了？",
                "When did we last talk?",
                "How long has it been since our last conversation?",
            ),
            HistoricalReferenceIntent.NONE: (
                "之前先做 A 再做 B",
                "上次版本有 bug",
                "以前 NVIDIA 發生過什麼",
                "我之前買過 4090",
                "你覺得以前的遊戲比較好玩嗎",
            ),
        }

        for expected_intent, inputs in cases.items():
            for current_text in inputs:
                with self.subTest(intent=expected_intent, current_text=current_text):
                    plan = _select(current_text, summary_available=True)
                    self.assertEqual(plan.historical_reference_intent, expected_intent)

    def test_intent_is_additive_to_existing_dependency_mode(self) -> None:
        expected_modes = {
            "你之前問我什麼？": ContextDependencyMode.FRESH_SELF_CONTAINED,
            "你還記得我嗎？": ContextDependencyMode.LONG_RANGE_REFERENCE,
            "好久不見。": ContextDependencyMode.AMBIGUOUS_SHORT,
            "你還記得之前我們談過什麼嗎？": (
                ContextDependencyMode.LONG_RANGE_REFERENCE
            ),
            "你之前說過這個。": ContextDependencyMode.LONG_RANGE_REFERENCE,
        }

        for current_text, expected_mode in expected_modes.items():
            with self.subTest(current_text=current_text):
                self.assertEqual(
                    _select(
                        current_text,
                        summary_available=True,
                    ).dependency_mode,
                    expected_mode,
                )

    def test_return_standalone_qualifier_is_central_and_high_precision(self) -> None:
        standalone_cases = (
            "好久不見。",
            "我很久沒來了。",
            "我消失了一陣子，現在回來了。",
            "隔了好久才又來找你。",
            "父親很久沒來找你了。好久不見。",
            "Long time no see.",
            "I haven't been here for a while.",
            "I'm back after being away for a bit.",
        )
        for current_text in standalone_cases:
            with self.subTest(kind="standalone", current_text=current_text):
                plan = _select(current_text, summary_available=True)
                self.assertEqual(
                    HistoricalReferenceIntent.RETURN_AFTER_ABSENCE,
                    plan.historical_reference_intent,
                )
                self.assertTrue(plan.return_after_absence_present)
                self.assertTrue(plan.return_is_standalone)

        compound_cases = (
            "好久不見，幫我看看這段程式。",
            "我很久沒來了，最近發生了什麼？",
            "好久不見，你覺得這張圖是什麼？",
            "我消失了一陣子，順便幫我比較 4090 和 5090。",
            "Long time no see, can you debug this code?",
        )
        for current_text in compound_cases:
            with self.subTest(kind="compound", current_text=current_text):
                plan = _select(current_text, summary_available=True)
                self.assertTrue(plan.return_after_absence_present)
                self.assertFalse(plan.return_is_standalone)

    def test_return_component_is_orthogonal_and_creator_authorized(self) -> None:
        human_compound = _select("我消失了一陣子，現在回來了。幫我解釋 tuple。")
        self.assertTrue(human_compound.return_after_absence_present)
        self.assertFalse(human_compound.return_is_standalone)

        creator_compound = _select(
            "父親消失了一陣子，現在回來了。順便幫我解釋 tuple。",
            creator_return_self_reference_allowed=True,
        )
        self.assertEqual(
            HistoricalReferenceIntent.NONE,
            creator_compound.historical_reference_intent,
        )
        self.assertTrue(creator_compound.return_after_absence_present)
        self.assertFalse(creator_compound.return_is_standalone)

        creator_standalone = _select(
            "父親消失了一陣子，現在回來了。",
            creator_return_self_reference_allowed=True,
        )
        self.assertTrue(creator_standalone.return_after_absence_present)
        self.assertTrue(creator_standalone.return_is_standalone)

        untrusted_creator_title = _select(
            "父親消失了一陣子，現在回來了。順便幫我解釋 tuple。"
        )
        self.assertFalse(untrusted_creator_title.return_after_absence_present)
        self.assertFalse(untrusted_creator_title.return_is_standalone)

    def test_return_component_rejects_third_party_and_metalinguistic_controls(self) -> None:
        cases = (
            "我父親消失了一陣子，現在回來了，該怎麼辦？",
            "朋友很久沒出現，今天回來了。",
            "那個角色消失了一陣子後又回來了。",
            "伺服器離線一陣子現在回來了。",
            "如果我說「我消失了一陣子，現在回來了」，你會怎麼回答？",
            "「好久不見」這句話英文怎麼說？",
        )
        for current_text in cases:
            with self.subTest(current_text=current_text):
                plan = _select(
                    current_text,
                    creator_return_self_reference_allowed=True,
                )
                self.assertFalse(plan.return_after_absence_present)
                self.assertFalse(plan.return_is_standalone)

    def test_historical_intent_precedence_keeps_questions_above_return(self) -> None:
        cases = (
            (
                "好久不見，我們上次聊了什麼？",
                HistoricalReferenceIntent.SPECIFIC_PRIOR_EVENT,
            ),
            (
                "好久不見，我們多久沒聊天了？",
                HistoricalReferenceIntent.TIMING_QUERY,
            ),
            (
                "好久不見，你還記得我嗎？",
                HistoricalReferenceIntent.GENERIC_CONTINUITY,
            ),
        )
        for current_text, expected_intent in cases:
            with self.subTest(current_text=current_text):
                plan = _select(current_text, summary_available=True)
                self.assertEqual(expected_intent, plan.historical_reference_intent)
                self.assertTrue(plan.return_after_absence_present)
                self.assertFalse(plan.return_is_standalone)

    def test_c4_and_question_assertion_boundary_are_public_and_typed(self) -> None:
        c4 = _select("你之前問我什麼？", summary_available=True)
        bare_assertion = _select("你之前說過這個。", summary_available=True)
        verification = _select("你之前有說過這個嗎？", summary_available=True)

        self.assertEqual(
            c4.historical_reference_intent,
            HistoricalReferenceIntent.SPECIFIC_PRIOR_EVENT,
        )
        self.assertEqual(
            bare_assertion.historical_reference_intent,
            HistoricalReferenceIntent.NONE,
        )
        self.assertEqual(
            verification.historical_reference_intent,
            HistoricalReferenceIntent.SPECIFIC_PRIOR_EVENT,
        )


class CandidateSelectionSemanticsTests(unittest.TestCase):
    def test_identifier_overlap_outranks_newer_unrelated_candidates(self) -> None:
        plan = _select(
            "剛剛那個 trace_id-42 是什麼？",
            ambient=(
                _ambient("match", "trace_id-42 was recorded", position=1),
                _ambient("newer", "unrelated recent material", position=20),
            ),
        )
        self.assertEqual(plan.selected_ambient_candidate_ids, ("match",))

    def test_exact_identifier_question_admits_matching_context_before_broad_freshness(self) -> None:
        plan = _select(
            "trace_id-42 的狀態是什麼？",
            ambient=(
                _ambient("match", "trace_id-42 was recorded", position=1),
            ),
        )
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.LOCAL_FOLLOW_UP)
        self.assertEqual(plan.selected_ambient_candidate_ids, ("match",))

    def test_strong_identifier_primary_cannot_be_displaced_by_two_weak_matches(self) -> None:
        plan = _select(
            "剛剛那個 trace_id-42 build_id-7 設定是多少？",
            ambient=(
                _ambient(
                    "strong",
                    "trace_id-42 build_id-7 were recorded together",
                    position=1,
                ),
                _ambient("weak-1", "trace_id-42 only", position=2),
                _ambient("weak-2", "trace_id-42 newest", position=3),
            ),
        )
        self.assertIn("strong", plan.selected_ambient_candidate_ids)
        self.assertLessEqual(len(plan.selected_ambient_candidate_ids), 2)

    def test_strong_lexical_primary_cannot_be_displaced_by_weak_recency(self) -> None:
        plan = _select(
            "deploy schedule status",
            ambient=(
                _ambient("strong", "deploy schedule status", position=1),
                _ambient("weak", "status", position=9),
            ),
        )
        self.assertEqual(plan.selected_ambient_candidate_ids, ("strong",))

    def test_lexical_overlap_admits_only_the_matching_topic(self) -> None:
        plan = _select(
            "部署排程接下來呢？",
            ambient=(
                _ambient("other", "測試報告已完成", position=2),
                _ambient("match", "部署排程已建立", position=1),
            ),
        )
        self.assertEqual(plan.selected_ambient_candidate_ids, ("match",))
        self.assertIn(ContextReasonCode.LOCAL_LEXICAL_OVERLAP, plan.reason_codes)

    def test_requester_relationship_precedes_recency_on_equal_lexical_evidence(self) -> None:
        plan = _select(
            "deploy schedule",
            current_author_id=100,
            ambient=(
                _ambient("same", "deploy schedule status", author_id=100, position=1),
                _ambient("other", "deploy schedule status", author_id=200, position=2),
            ),
        )
        self.assertEqual(plan.selected_ambient_candidate_ids, ("same",))

    def test_recency_breaks_an_otherwise_equal_relevance_tie(self) -> None:
        plan = _select(
            "deploy schedule",
            ambient=(
                _ambient("older", "deploy schedule status", position=1),
                _ambient("newer", "deploy schedule status", position=2),
            ),
        )
        self.assertEqual(plan.selected_ambient_candidate_ids, ("newer",))

    def test_complete_formal_exchange_beats_its_ambient_duplicate(self) -> None:
        formal = _exchange(
            "complete",
            "deploy schedule status",
            "the schedule is ready",
            position=1,
            user_candidate_id="same-message",
        )
        plan = _select(
            "deploy schedule",
            formal=(formal,),
            ambient=(
                _ambient("same-message", "deploy schedule status", position=50),
            ),
        )
        self.assertEqual(plan.selected_formal_exchange_ids, ("complete",))
        self.assertEqual(plan.selected_ambient_candidate_ids, ())

    def test_selected_support_is_returned_in_chronological_order(self) -> None:
        plan = _select(
            "TOPIC-B 接下來呢？",
            ambient=(
                _ambient("newer", "TOPIC-B second", position=9),
                _ambient("older", "TOPIC-B first", position=3),
            ),
        )
        self.assertEqual(plan.selected_ambient_candidate_ids, ("older", "newer"))
        self.assertEqual(plan.selected_ambient_positions, (3, 9))

    def test_input_tuple_order_does_not_change_a_positioned_plan(self) -> None:
        first = _ambient("first", "TOPIC-B first", position=3)
        second = _ambient("second", "TOPIC-B second", position=9)
        forward = _select("TOPIC-B 接下來呢？", ambient=(first, second))
        reverse = _select("TOPIC-B 接下來呢？", ambient=(second, first))
        self.assertEqual(forward, reverse)


class ContextRankingRecencyHardeningTests(unittest.TestCase):
    def test_no_evidence_anaphora_uses_newer_cross_source_position_first(self) -> None:
        plan = _select(
            "它能跑嗎？",
            current_author_id=100,
            formal=(
                _exchange(
                    "old-formal",
                    "我的主機是 13700K。",
                    "舊回答",
                    author_id=100,
                    position=1,
                ),
            ),
            ambient=(
                _ambient(
                    "new-ambient",
                    "我剛買了一台 Mac mini。",
                    author_id=200,
                    position=100,
                ),
            ),
        )

        self.assertEqual(plan.selected_formal_exchange_ids, ())
        self.assertEqual(plan.selected_ambient_candidate_ids, ("new-ambient",))
        self.assertEqual(plan.selected_ambient_positions, (100,))

    def test_no_evidence_anaphora_reverse_keeps_newer_formal_exchange(self) -> None:
        plan = _select(
            "它能跑嗎？",
            current_author_id=100,
            formal=(
                _exchange(
                    "new-formal",
                    "我的主機是 13700K。",
                    "新回答",
                    author_id=100,
                    position=100,
                ),
            ),
            ambient=(
                _ambient(
                    "old-ambient",
                    "我剛買了一台 Mac mini。",
                    author_id=200,
                    position=1,
                ),
            ),
        )

        self.assertEqual(plan.selected_formal_exchange_ids, ("new-formal",))
        self.assertEqual(plan.selected_formal_exchange_positions, (100,))
        self.assertEqual(plan.selected_ambient_candidate_ids, ())

    def test_equal_evidence_and_requester_use_newer_ambient_over_formal(self) -> None:
        plan = _select(
            "deploy schedule status",
            current_author_id=100,
            formal=(
                _exchange(
                    "old-formal",
                    "deploy schedule status",
                    "old answer: ready",
                    author_id=100,
                    position=1,
                ),
            ),
            ambient=(
                _ambient(
                    "new-ambient",
                    "deploy schedule status changed to cancelled",
                    author_id=100,
                    position=100,
                ),
            ),
        )

        self.assertEqual(plan.selected_formal_exchange_ids, ())
        self.assertEqual(plan.selected_ambient_candidate_ids, ("new-ambient",))

    def test_equal_evidence_and_requester_use_newer_formal_over_ambient(self) -> None:
        plan = _select(
            "deploy schedule status",
            current_author_id=100,
            formal=(
                _exchange(
                    "new-formal",
                    "deploy schedule status",
                    "new answer: cancelled",
                    author_id=100,
                    position=100,
                ),
            ),
            ambient=(
                _ambient(
                    "old-ambient",
                    "deploy schedule status changed to ready",
                    author_id=100,
                    position=1,
                ),
            ),
        )

        self.assertEqual(plan.selected_formal_exchange_ids, ("new-formal",))
        self.assertEqual(plan.selected_ambient_candidate_ids, ())

    def test_equal_evidence_preserves_requester_before_recency(self) -> None:
        plan = _select(
            "deploy schedule status",
            current_author_id=100,
            ambient=(
                _ambient(
                    "same-requester",
                    "deploy schedule status",
                    author_id=100,
                    position=1,
                ),
                _ambient(
                    "other-requester",
                    "deploy schedule status",
                    author_id=200,
                    position=100,
                ),
            ),
        )

        self.assertEqual(
            plan.selected_ambient_candidate_ids,
            ("same-requester",),
        )

    def test_exact_formal_member_duplicate_is_suppressed_before_ranking(self) -> None:
        formal = _exchange(
            "complete",
            "deploy schedule status",
            "the schedule is ready",
            author_id=100,
            position=1,
            user_candidate_id="same-message",
        )
        plan = _select(
            "deploy schedule status",
            current_author_id=100,
            formal=(formal,),
            ambient=(
                _ambient(
                    "same-message",
                    "deploy schedule status",
                    author_id=100,
                    position=100,
                ),
            ),
        )

        self.assertEqual(plan.selected_formal_exchange_ids, ("complete",))
        self.assertEqual(plan.selected_ambient_candidate_ids, ())
        self.assertIn(
            ContextReasonCode.DUPLICATE_SOURCE_SUPPRESSED,
            plan.reason_codes,
        )

    def test_stronger_identifier_evidence_beats_newer_weaker_evidence(self) -> None:
        plan = _select(
            "trace_id-42 build_id-7 status",
            ambient=(
                _ambient(
                    "strong-old",
                    "trace_id-42 build_id-7 status",
                    position=1,
                ),
                _ambient(
                    "weak-new",
                    "trace_id-42 status",
                    position=100,
                ),
            ),
        )

        self.assertIn("strong-old", plan.selected_ambient_candidate_ids)
        self.assertEqual(
            _selected_priorities(plan)[
                (ContextSelectionSource.AMBIENT, "strong-old")
            ],
            ContextPriority.P2_DEPENDENCY,
        )

    def test_stronger_lexical_evidence_beats_newer_weaker_evidence(self) -> None:
        plan = _select(
            "deploy schedule status",
            ambient=(
                _ambient(
                    "strong-old",
                    "deploy schedule status",
                    position=1,
                ),
                _ambient(
                    "weak-new",
                    "deploy status",
                    position=100,
                ),
            ),
        )

        self.assertEqual(plan.selected_ambient_candidate_ids, ("strong-old",))


class FormalExchangeContractTests(unittest.TestCase):
    def test_blank_user_or_assistant_member_fails_closed(self) -> None:
        with self.assertRaises(FormalExchangeIntegrityError):
            _exchange("bad-user", " ", position=1)
        with self.assertRaises(FormalExchangeIntegrityError):
            _exchange("bad-assistant", "question", " ", position=1)

    def test_same_member_identity_within_an_exchange_fails_closed(self) -> None:
        with self.assertRaises(FormalExchangeIntegrityError):
            FormalExchange(
                exchange_id="bad",
                user_candidate_id="same",
                assistant_candidate_id="same",
                user_text="question",
                assistant_text="answer",
                user_author_id=100,
                position=1,
            )

    def test_selected_exchange_identity_recovers_both_members(self) -> None:
        exchange = _exchange("pair", "question", "answer", position=1)
        plan = _select("那 下一步呢？", formal=(exchange,))
        selected = {
            item.exchange_id: (item.user_text, item.assistant_text)
            for item in (exchange,)
            if item.exchange_id in plan.selected_formal_exchange_ids
        }
        self.assertEqual(selected, {"pair": ("question", "answer")})

    def test_exchange_and_input_are_frozen_and_slotted(self) -> None:
        exchange = _exchange("pair", "question", "answer", position=1)
        request = ContextRelevanceInput(
            current_text="那 下一步呢？",
            current_author_id=100,
            formal_exchanges=(exchange,),
        )
        self.assertFalse(hasattr(exchange, "__dict__"))
        self.assertFalse(hasattr(request, "__dict__"))
        with self.assertRaises(FrozenInstanceError):
            exchange.position = 2  # type: ignore[misc]

    def test_duplicate_stable_positions_fail_closed(self) -> None:
        with self.assertRaises(ValueError):
            ContextRelevanceInput(
                current_text="question",
                current_author_id=100,
                formal_exchanges=(
                    _exchange("one", "one", position=1),
                    _exchange("two", "two", position=1),
                ),
            )

    def test_reused_formal_member_identity_across_exchanges_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            ContextRelevanceInput(
                current_text="question",
                current_author_id=100,
                formal_exchanges=(
                    _exchange(
                        "one",
                        "one",
                        position=1,
                        user_candidate_id="reused",
                    ),
                    _exchange(
                        "two",
                        "two",
                        position=2,
                        user_candidate_id="reused",
                    ),
                ),
            )


class SummaryAdmissionPolicyTests(unittest.TestCase):
    def test_summary_is_off_for_fresh_reply_and_sufficient_local_context(self) -> None:
        fresh = _select("黑洞是怎麼形成的？", summary_available=True)
        reply = _select(
            "這個呢？",
            reply=_reply("reply", "anchor"),
            summary_available=True,
        )
        local = _select(
            "它能跑嗎？",
            ambient=(_ambient("raw", "local antecedent", position=1),),
            summary_available=True,
        )
        self.assertFalse(fresh.include_summary)
        self.assertFalse(reply.include_summary)
        self.assertFalse(local.include_summary)

    def test_long_range_reference_selects_available_summary(self) -> None:
        plan = _select("上次我們聊過的方案如何？", summary_available=True)
        self.assertTrue(plan.include_summary)
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.LONG_RANGE_REFERENCE)
        summary_priority = _selected_priorities(plan)[
            (ContextSelectionSource.SUMMARY, None)
        ]
        self.assertEqual(summary_priority, ContextPriority.P2_DEPENDENCY)

    def test_embedded_long_range_construction_selects_summary(self) -> None:
        plan = _select("可以接著我們之前聊過的方案嗎？", summary_available=True)
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.LONG_RANGE_REFERENCE)
        self.assertTrue(plan.include_summary)

    def test_english_long_range_construction_selects_summary(self) -> None:
        plan = _select(
            "Previously we discussed the deployment plan.",
            summary_available=True,
        )
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.LONG_RANGE_REFERENCE)
        self.assertTrue(plan.include_summary)

    def test_natural_referential_noun_phrases_select_summary(self) -> None:
        for current in (
            "先前方案有哪些風險？",
            "上次會議結論是什麼？",
            "What risks did the earlier proposal have?",
            "Continue the plan from earlier.",
            "What did we discuss earlier?",
        ):
            with self.subTest(current=current):
                plan = _select(current, summary_available=True)
                self.assertEqual(
                    plan.dependency_mode,
                    ContextDependencyMode.LONG_RANGE_REFERENCE,
                )
                self.assertTrue(plan.include_summary)

    def test_local_dependency_without_raw_context_uses_summary_fallback(self) -> None:
        plan = _select("它能處理嗎？", summary_available=True)
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.LOCAL_FOLLOW_UP)
        self.assertTrue(plan.include_summary)
        self.assertTrue(plan.fallback_used)
        self.assertIn(ContextReasonCode.LOCAL_SUMMARY_FALLBACK, plan.reason_codes)
        summary_priority = _selected_priorities(plan)[
            (ContextSelectionSource.SUMMARY, None)
        ]
        self.assertEqual(summary_priority, ContextPriority.P4_FALLBACK)

    def test_missing_summary_is_explicit_and_does_not_invent_context(self) -> None:
        plan = _select("它能處理嗎？", summary_available=False)
        self.assertFalse(plan.include_summary)
        self.assertTrue(plan.fallback_used)
        self.assertIn(ContextReasonCode.LOCAL_CONTEXT_UNAVAILABLE, plan.reason_codes)

    def test_long_range_without_summary_uses_bounded_local_fallback(self) -> None:
        plan = _select(
            "之前我們談過的 alpha-2 呢？",
            formal=(_exchange("alpha", "alpha-2 plan", position=1),),
        )
        self.assertFalse(plan.include_summary)
        self.assertEqual(plan.selected_formal_exchange_ids, ("alpha",))
        self.assertTrue(plan.fallback_used)
        self.assertIn(ContextReasonCode.LONG_RANGE_LOCAL_FALLBACK, plan.reason_codes)

    def test_ambiguous_short_does_not_use_available_summary(self) -> None:
        plan = _select("你覺得呢？", summary_available=True)
        self.assertEqual(plan.dependency_mode, ContextDependencyMode.AMBIGUOUS_SHORT)
        self.assertFalse(plan.include_summary)


class BudgetAndObservabilityContractTests(unittest.TestCase):
    def test_priority_contract_has_complete_protected_and_removal_order(self) -> None:
        self.assertEqual(
            BUDGET_REMOVAL_ORDER,
            (
                ContextPriority.P4_FALLBACK,
                ContextPriority.P3_SUPPORTING,
                ContextPriority.P2_DEPENDENCY,
            ),
        )
        self.assertEqual(
            BUDGET_PROTECTED_PRIORITIES,
            (ContextPriority.P0_MANDATORY, ContextPriority.P1_DIRECT_REPLY),
        )
        self.assertTrue(set(BUDGET_REMOVAL_ORDER).isdisjoint(BUDGET_PROTECTED_PRIORITIES))
        self.assertEqual(
            P0_MANDATORY_SOURCES,
            (
                ContextSelectionSource.SYSTEM,
                ContextSelectionSource.SAFETY,
                ContextSelectionSource.PERSONA,
                ContextSelectionSource.CURRENT_REQUEST,
                ContextSelectionSource.SEARCH_EVIDENCE,
                ContextSelectionSource.IMAGE_EVIDENCE,
            ),
        )

    def test_current_is_always_p0_and_required(self) -> None:
        plan = _select("黑洞是怎麼形成的？")
        current = plan.priority_assignments[0]
        self.assertEqual(current.source, ContextSelectionSource.CURRENT_REQUEST)
        self.assertEqual(current.priority, ContextPriority.P0_MANDATORY)
        self.assertTrue(current.required)
        self.assertTrue(plan.current_required)

    def test_non_reply_plan_has_no_reply_budget_failure_code(self) -> None:
        plan = _select("黑洞是怎麼形成的？")
        self.assertIsNone(plan.required_context_failure_code)

    def test_diagnostics_are_exact_content_free_and_json_serializable(self) -> None:
        secret_current = "SECRET_CURRENT_4B"
        secret_reply = "SECRET_REPLY_4B"
        secret_id = "SECRET_ID_4B"
        plan = _select(
            secret_current,
            reply=_reply(secret_id, secret_reply),
            formal=(_exchange("SECRET_FORMAL_ID", "SECRET_FORMAL_TEXT", position=1),),
            ambient=(_ambient("SECRET_AMBIENT_ID", "SECRET_AMBIENT_TEXT", position=2),),
            summary_available=True,
        )
        telemetry = plan.diagnostics.as_telemetry()
        self.assertEqual(
            set(telemetry),
            {
                "context_relevance_mode",
                "reply_required",
                "summary_selected",
                "formal_candidate_count",
                "formal_exchange_selected_count",
                "ambient_candidate_count",
                "ambient_selected_count",
                "reason_codes",
                "fallback_used",
            },
        )
        encoded = json.dumps(telemetry, ensure_ascii=False, sort_keys=True)
        for secret in (
            secret_current,
            secret_reply,
            secret_id,
            "SECRET_FORMAL_ID",
            "SECRET_FORMAL_TEXT",
            "SECRET_AMBIENT_ID",
            "SECRET_AMBIENT_TEXT",
        ):
            self.assertNotIn(secret, encoded)

    def test_diagnostic_counts_use_formal_exchanges_not_messages(self) -> None:
        plan = _select(
            "黑洞是怎麼形成的？",
            formal=(
                _exchange("one", "q1", "a1", position=1),
                _exchange("two", "q2", "a2", position=2),
            ),
            ambient=(_ambient("ambient", "text", position=3),),
        )
        self.assertEqual(plan.diagnostics.formal_candidate_count, 2)
        self.assertEqual(plan.diagnostics.formal_exchange_selected_count, 0)
        self.assertEqual(plan.diagnostics.ambient_candidate_count, 1)


class PurityAndIsolationTests(unittest.TestCase):
    def test_selector_is_deterministic_and_does_not_mutate_inputs(self) -> None:
        request_a = ContextRelevanceInput(
            current_text="它能處理嗎？",
            current_author_id=100,
            ambient_candidates=(_ambient("a", "antecedent", position=1),),
        )
        request_b = ContextRelevanceInput(
            current_text="黑洞是怎麼形成的？",
            current_author_id=200,
        )
        original_ambient = request_a.ambient_candidates
        selector = ContextRelevanceSelector()
        first = selector.select(request_a)
        selector.select(request_b)
        second = selector.select(request_a)
        self.assertEqual(first, second)
        self.assertIs(request_a.ambient_candidates, original_ambient)

    def test_selector_is_synchronous_and_module_has_no_impure_syntax(self) -> None:
        self.assertFalse(inspect.iscoroutinefunction(ContextRelevanceSelector.select))
        path = ROOT / "services" / "context_relevance.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        self.assertFalse(any(isinstance(node, ast.AsyncFunctionDef) for node in ast.walk(tree)))
        self.assertFalse(any(isinstance(node, ast.Await) for node in ast.walk(tree)))
        self.assertFalse(any(isinstance(node, (ast.Global, ast.Nonlocal)) for node in ast.walk(tree)))
        forbidden_calls = {
            "open",
            "print",
            "input",
            "getenv",
            "time",
            "sleep",
            "random",
            "uuid4",
        }
        called_names = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertTrue(forbidden_calls.isdisjoint(called_names))

    def test_module_imports_only_standard_library_contract_dependencies(self) -> None:
        path = ROOT / "services" / "context_relevance.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported_roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".")[0])
        self.assertEqual(
            imported_roots,
            {"__future__", "re", "unicodedata", "dataclasses", "enum", "typing"},
        )

    def test_policy_source_contains_no_fixture_domain_keyword_rules(self) -> None:
        source = (ROOT / "services" / "context_relevance.py").read_text(
            encoding="utf-8"
        ).casefold()
        for forbidden in (
            "rtx",
            "gpu",
            "5090",
            "4090",
            "mac",
            "大阪",
            "拉麵",
            "context_limit",
        ):
            self.assertNotIn(forbidden.casefold(), source)

    def test_selector_runtime_wiring_is_confined_to_authorized_chat_service_seam(
        self,
    ) -> None:
        authorized_source = (ROOT / "services/chat_service.py").read_text(
            encoding="utf-8"
        )
        for dynamic_import_escape in ("importlib.import_module", "__import__("):
            self.assertNotIn(dynamic_import_escape, authorized_source)

        for relative_path in (
            "services/prompt_budget.py",
            "services/prompt_builder.py",
            "services/context_manager.py",
            "services/context_provenance.py",
            "services/conversation_formatter.py",
            "handlers/ambient_context_loader.py",
            "handlers/message_chat.py",
            "main.py",
        ):
            with self.subTest(path=relative_path):
                source = (ROOT / relative_path).read_text(encoding="utf-8")
                self.assertNotIn("context_relevance", source)
                self.assertNotIn("ContextRelevanceSelector", source)

    def test_sc1_4a_historical_characterization_snapshot_is_unchanged(self) -> None:
        actual = hashlib.sha256(
            HISTORICAL_CHARACTERIZATION_FIXTURE_PATH.read_bytes()
        ).hexdigest().upper()
        self.assertEqual(actual, HISTORICAL_CHARACTERIZATION_SHA256)


if __name__ == "__main__":
    unittest.main()
