"""Tests for deterministic configured bot-name matching and cleanup."""

import importlib.util
import unittest
from pathlib import Path

from handlers.message_chat import MessageChatHandler
from services.config_loader import load_bot_settings
from services.message_trigger import ContextTriggerMode, MessageTrigger, TriggerMatch
from services.transient_context import ReplyResolutionStatus


def _classify_sc1_runtime(capabilities: tuple[bool, ...]) -> str:
    if not any(capabilities):
        return "PRE"
    if all(capabilities):
        return "POST"
    raise RuntimeError("SC1_RUNTIME_GENERATION_MIXED")


SC1_RUNTIME_CAPABILITIES = (
    importlib.util.find_spec("services.addressing") is not None,
    {
        "is_direct_address",
        "matched_spans",
        "direct_address_span",
    }.issubset(getattr(TriggerMatch, "__dataclass_fields__", {})),
    hasattr(ReplyResolutionStatus, "RESOLVED_FROM_CACHE"),
    hasattr(MessageChatHandler, "_cached_reply_message"),
)
SC1_RUNTIME_GENERATION = _classify_sc1_runtime(SC1_RUNTIME_CAPABILITIES)


def trigger(
    mode: ContextTriggerMode = ContextTriggerMode.CONTAINS,
    *,
    case_sensitive: bool = False,
    names: tuple[str, ...] = ("AMI",),
) -> MessageTrigger:
    return MessageTrigger(names, mode, case_sensitive=case_sensitive)


class MessageTriggerTests(unittest.TestCase):
    def test_contains_wakes_at_start_middle_and_end_but_cleans_only_start(self) -> None:
        matcher = trigger()

        self.assertEqual(
            matcher.match("請問台灣是怎樣的地方 AMI").cleaned_message,
            "請問台灣是怎樣的地方 AMI"
            if SC1_RUNTIME_GENERATION == "POST"
            else "請問台灣是怎樣的地方",
        )
        self.assertEqual(
            matcher.match("AMI，請介紹台灣").cleaned_message,
            "請介紹台灣",
        )
        self.assertEqual(
            matcher.match("你覺得 AMI 可以回答嗎？").cleaned_message,
            "你覺得 AMI 可以回答嗎？"
            if SC1_RUNTIME_GENERATION == "POST"
            else "你覺得 可以回答嗎？",
        )

    def test_sc1_runtime_generation_is_structurally_complete(self) -> None:
        self.assertEqual(
            SC1_RUNTIME_CAPABILITIES,
            (True, True, True, True)
            if SC1_RUNTIME_GENERATION == "POST"
            else (False, False, False, False),
        )

    def test_sc1_runtime_generation_classifier_rejects_mixed_state(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "SC1_RUNTIME_GENERATION_MIXED"):
            _classify_sc1_runtime((True, False, True, False))

    def test_case_insensitive_matching(self) -> None:
        matcher = trigger()
        for content in ("ami hello", "Ami hello", "AMI hello"):
            with self.subTest(content=content):
                self.assertIsNotNone(matcher.match(content))

    def test_casefolded_persona_aliases_return_configured_spelling(self) -> None:
        matcher = trigger(names=("AMaS", "AMI", "AMa", "米米"))
        expected_matches = {
            "AMaS hello": "AMaS",
            "amas hello": "AMaS",
            "AMAS hello": "AMaS",
            "AmAs hello": "AMaS",
            "AMI hello": "AMI",
            "ami hello": "AMI",
            "AMa hello": "AMa",
            "ama hello": "AMa",
            "米米你好": "米米",
        }

        for content, expected_name in expected_matches.items():
            with self.subTest(content=content):
                match = matcher.match(content)
                assert match is not None
                self.assertEqual(match.matched_name, expected_name)

    def test_production_runtime_trigger_authority_recognizes_ami_chinese_alias(self) -> None:
        root = Path(__file__).resolve().parents[1]
        settings = load_bot_settings(root / "config" / "bot_config.json")
        matcher = MessageTrigger(
            settings.trigger.names,
            settings.trigger.mode,
            case_sensitive=settings.trigger.case_sensitive,
        )

        self.assertEqual(
            settings.trigger.names,
            ("AMaS", "AMI", "AMa", "米米", "阿米"),
        )
        for configured_alias in ("AMaS", "AMI", "AMa", "米米"):
            with self.subTest(configured_alias=configured_alias):
                match = matcher.match(f"{configured_alias} 測試")
                assert match is not None
                self.assertEqual(match.matched_name, configured_alias)

        tired_match = matcher.match("阿米我今天好累")
        assert tired_match is not None
        self.assertEqual(tired_match.matched_name, "阿米")
        self.assertTrue(tired_match.is_direct_address)
        self.assertEqual(tired_match.cleaned_message, "我今天好累")

        insult_match = matcher.match("阿米你是不是智障")
        assert insult_match is not None
        self.assertEqual(insult_match.matched_name, "阿米")
        self.assertTrue(insult_match.is_direct_address)
        self.assertEqual(insult_match.cleaned_message, "你是不是智障")

        thanks_match = matcher.match("謝謝阿米")
        assert thanks_match is not None
        self.assertEqual(thanks_match.matched_name, "阿米")
        self.assertFalse(thanks_match.is_direct_address)
        self.assertEqual(thanks_match.cleaned_message, "謝謝阿米")
        self.assertIsNone(matcher.match("普通訊息"))

    def test_longest_matching_name_wins_when_configured_aliases_overlap(self) -> None:
        matcher = trigger(names=("AMa", "AMaS"))

        match = matcher.match("AMaS hello")

        assert match is not None
        self.assertEqual(match.matched_name, "AMaS")

    def test_case_sensitive_mode_does_not_casefold_aliases(self) -> None:
        matcher = trigger(
            names=("AMaS", "AMI", "AMa", "米米"), case_sensitive=True
        )

        self.assertIsNotNone(matcher.match("AMaS hello"))
        self.assertIsNone(matcher.match("amas hello"))
        self.assertIsNone(matcher.match("ami hello"))

    def test_case_sensitive_matching(self) -> None:
        matcher = trigger(case_sensitive=True)
        self.assertIsNone(matcher.match("ami hello"))
        self.assertIsNotNone(matcher.match("AMI hello"))

    def test_prefix_only_matches_at_start_after_leading_whitespace(self) -> None:
        matcher = trigger(ContextTriggerMode.PREFIX)
        self.assertEqual(matcher.match(" AMI 請介紹台灣").cleaned_message, "請介紹台灣")
        self.assertIsNone(matcher.match("請介紹台灣 AMI"))

    def test_match_distinguishes_direct_leading_alias_from_legacy_contains(self) -> None:
        matcher = trigger()

        direct = matcher.match("  AMI hello")
        incidental = matcher.match("Someone said AMI is part of that discussion")

        assert direct is not None
        assert incidental is not None
        self.assertTrue(direct.is_direct_address)
        self.assertFalse(incidental.is_direct_address)
        self.assertEqual(direct.direct_address_span, (2, 5))
        self.assertIsNone(incidental.direct_address_span)
        self.assertEqual(direct.matched_spans, ((2, 5),))
        self.assertEqual(incidental.matched_spans, ((13, 16),))
        self.assertEqual(direct.cleaned_message, "hello")
        self.assertEqual(
            incidental.cleaned_message,
            "Someone said AMI is part of that discussion",
        )

    def test_ascii_substrings_inside_larger_words_do_not_trigger(self) -> None:
        matcher = trigger()
        self.assertIsNone(matcher.match("dynamic"))
        self.assertIsNone(matcher.match("examination"))

    def test_chinese_can_touch_the_ascii_name_without_spaces(self) -> None:
        matcher = trigger()
        self.assertEqual(matcher.match("AMI請問台灣如何").cleaned_message, "請問台灣如何")
        self.assertEqual(
            matcher.match("請問台灣如何AMI").cleaned_message,
            "請問台灣如何AMI"
            if SC1_RUNTIME_GENERATION == "POST"
            else "請問台灣如何",
        )

    def test_only_one_leading_direct_occurrence_is_removed_deterministically(self) -> None:
        matcher = trigger()
        match = matcher.match("AMI，AMI，請介紹台灣 AMI")
        assert match is not None
        self.assertEqual(match.matched_name, "AMI")
        if SC1_RUNTIME_GENERATION == "POST":
            self.assertEqual(match.direct_address_span, (0, 3))
            self.assertEqual(match.cleaned_message, "AMI，請介紹台灣 AMI")
        else:
            self.assertEqual(match.cleaned_message, "請介紹台灣")

    def test_multiple_configured_names_clean_only_the_direct_alias(self) -> None:
        matcher = trigger(names=("AMI", "阿米"))

        english_match = matcher.match("請問台灣是怎樣的地方 AMI")
        chinese_match = matcher.match("阿米，幫我整理剛剛的內容")
        combined_match = matcher.match("AMI，阿米，請介紹台灣")

        assert english_match is not None
        assert chinese_match is not None
        assert combined_match is not None
        self.assertEqual(english_match.matched_name, "AMI")
        self.assertEqual(
            english_match.cleaned_message,
            "請問台灣是怎樣的地方 AMI"
            if SC1_RUNTIME_GENERATION == "POST"
            else "請問台灣是怎樣的地方",
        )
        self.assertEqual(chinese_match.matched_name, "阿米")
        self.assertEqual(chinese_match.cleaned_message, "幫我整理剛剛的內容")
        self.assertEqual(combined_match.matched_name, "AMI")
        self.assertEqual(
            combined_match.cleaned_message,
            "阿米，請介紹台灣"
            if SC1_RUNTIME_GENERATION == "POST"
            else "請介紹台灣",
        )
        self.assertEqual(combined_match.trigger_type, "name")

    def test_chinese_alias_can_touch_text_without_spaces(self) -> None:
        matcher = trigger(names=("AMI", "阿米"))

        self.assertEqual(matcher.match("阿米請問台灣如何").cleaned_message, "請問台灣如何")
        self.assertEqual(
            matcher.match("請問台灣如何阿米").cleaned_message,
            "請問台灣如何阿米"
            if SC1_RUNTIME_GENERATION == "POST"
            else "請問台灣如何",
        )

    def test_direct_alias_cleanup_retains_later_semantic_same_alias(self) -> None:
        match = trigger().match("AMI 你覺得 AMI 這個名字怎麼樣？")

        assert match is not None
        self.assertTrue(match.is_direct_address)
        self.assertEqual(match.cleaned_message, "你覺得 AMI 這個名字怎麼樣？")

    def test_direct_alias_cleanup_retains_later_configured_alias(self) -> None:
        match = trigger(names=("AMI", "AMaS")).match(
            "AMI said AMaS is the formal name"
        )

        assert match is not None
        self.assertTrue(match.is_direct_address)
        self.assertEqual(match.cleaned_message, "said AMaS is the formal name")

    def test_multiple_incidental_aliases_remain_semantic_content(self) -> None:
        content = "This mentions AMI and 阿米 in ordinary prose"
        match = trigger(names=("AMI", "阿米")).match(content)

        assert match is not None
        self.assertFalse(match.is_direct_address)
        self.assertEqual(match.cleaned_message, content)

    def test_overlapping_leading_alias_cleanup_uses_longest_span(self) -> None:
        match = trigger(names=("AMa", "AMaS")).match("AMaS hello")

        assert match is not None
        self.assertEqual(match.matched_name, "AMaS")
        self.assertEqual(match.direct_address_span, (0, 4))
        self.assertEqual(match.matched_spans, ((0, 4),))
        self.assertEqual(match.cleaned_message, "hello")

    def test_trusted_adapter_offset_classifies_and_cleans_one_direct_alias(self) -> None:
        match = trigger().match(
            "<@999> AMI AMI hello",
            direct_address_start=len("<@999> "),
        )

        assert match is not None
        self.assertTrue(match.is_direct_address)
        self.assertEqual(match.direct_address_span, (7, 10))
        self.assertEqual(match.cleaned_message, "<@999> AMI hello")

    def test_non_matching_and_blank_content_do_not_trigger(self) -> None:
        matcher = trigger()
        self.assertIsNone(matcher.match("一般訊息"))
        self.assertIsNone(matcher.match(" \t\n"))

    def test_trigger_only_message_has_empty_cleaned_content(self) -> None:
        match = trigger().match("AMI：")
        assert match is not None
        self.assertEqual(match.cleaned_message, "")


for _post_only_test in (
    "test_match_distinguishes_direct_leading_alias_from_legacy_contains",
    "test_direct_alias_cleanup_retains_later_semantic_same_alias",
    "test_direct_alias_cleanup_retains_later_configured_alias",
    "test_multiple_incidental_aliases_remain_semantic_content",
    "test_overlapping_leading_alias_cleanup_uses_longest_span",
    "test_trusted_adapter_offset_classifies_and_cleans_one_direct_alias",
):
    setattr(
        MessageTriggerTests,
        _post_only_test,
        unittest.skipUnless(
            SC1_RUNTIME_GENERATION == "POST",
            "SC1-3B POST-runtime assertion",
        )(getattr(MessageTriggerTests, _post_only_test)),
    )


if __name__ == "__main__":
    unittest.main()
