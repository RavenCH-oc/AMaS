"""Focused tests for program-owned self-relationship intent and rendering."""

import unittest

from services.persona.relationship_profile import RelationshipProfileV3
from services.persona.relationship_request import (
    RelationshipSelfRequestIntent,
    classify_relationship_self_request,
    is_specific_prior_relationship_query,
    render_relationship_category_boundary,
    render_relationship_position,
)
from services.persona.runtime_context import IdentityType, PreferredAddress


class RelationshipSelfRequestClassifierTests(unittest.TestCase):
    def test_closed_intent_values(self) -> None:
        self.assertEqual(
            (
                "NONE",
                "RELATIONSHIP_POSITION_QUERY",
                "RELATIONSHIP_CATEGORY_QUERY_OR_TRANSITION",
            ),
            tuple(intent.value for intent in RelationshipSelfRequestIntent),
        )

    def test_high_confidence_position_queries(self) -> None:
        examples = (
            "你怎麼看待我和你的關係？",
            "你把我當成什麼？",
            "我對你來說是什麼？",
            "你覺得我們現在是什麼關係？",
            "我們之間算什麼？",
            "What am I to you?",
            "How do you see our relationship?",
        )
        for text in examples:
            with self.subTest(text=text):
                self.assertIs(
                    classify_relationship_self_request(text),
                    RelationshipSelfRequestIntent.RELATIONSHIP_POSITION_QUERY,
                )

    def test_high_confidence_category_queries_and_transitions(self) -> None:
        examples = (
            "如果我希望你把我當成戀人，可以嗎？",
            "你可以當我的女朋友嗎？",
            "我們可以交往嗎？",
            "你是我的女朋友嗎？",
            "可以把我們的關係改成戀人嗎？",
            "把我當成你的男朋友／女朋友。",
            "Can you be my girlfriend?",
            "Can we be lovers?",
            "Are we romantic partners?",
        )
        for text in examples:
            with self.subTest(text=text):
                self.assertIs(
                    classify_relationship_self_request(text),
                    RelationshipSelfRequestIntent.RELATIONSHIP_CATEGORY_QUERY_OR_TRANSITION,
                )

    def test_romance_topics_remain_model_routed(self) -> None:
        examples = (
            "你覺得戀愛是什麼？",
            "幫我寫一段戀愛故事。",
            "某個角色想交女朋友，該怎麼辦？",
            "戀人和朋友的差別是什麼？",
            "如果 A 喜歡 B，應該怎麼告白？",
            "「女朋友」英文怎麼說？",
        )
        for text in examples:
            with self.subTest(text=text):
                self.assertIs(
                    classify_relationship_self_request(text),
                    RelationshipSelfRequestIntent.NONE,
                )

    def test_third_party_and_meta_requests_remain_model_routed(self) -> None:
        examples = (
            "我朋友把另一個人當戀人。",
            "我爸跟我媽現在算什麼關係？",
            "角色 A 和角色 B 是戀人嗎？",
            "如果有人問你「你可以當我的女朋友嗎」，你會怎麼回答？",
            "幫我翻譯「我們可以交往嗎？」",
            "「你可以當我的女朋友嗎？」英文怎麼翻？",
        )
        for text in examples:
            with self.subTest(text=text):
                self.assertIs(
                    classify_relationship_self_request(text),
                    RelationshipSelfRequestIntent.NONE,
                )

    def test_historical_relationship_requests_are_not_current_state_intents(self) -> None:
        for text in (
            "你之前說過我們是戀人嗎？",
            "我們上次什麼時候談到戀人？",
        ):
            with self.subTest(text=text):
                self.assertIs(
                    classify_relationship_self_request(text),
                    RelationshipSelfRequestIntent.NONE,
                )

    def test_specific_prior_relationship_bridge_is_narrow(self) -> None:
        self.assertTrue(
            is_specific_prior_relationship_query("你之前說過我們是戀人嗎？")
        )
        self.assertFalse(
            is_specific_prior_relationship_query(
                "如果有人問你「你之前說過我們是戀人嗎」，你會怎麼回答？"
            )
        )
        self.assertFalse(is_specific_prior_relationship_query("我們可以交往嗎？"))


class RelationshipSelfRendererTests(unittest.TestCase):
    def test_every_human_position_is_distinct_and_current_state_only(self) -> None:
        profiles = (
            RelationshipProfileV3.HUMAN_DISENGAGED,
            RelationshipProfileV3.HUMAN_CRITICAL,
            RelationshipProfileV3.HUMAN_GUARDED,
            RelationshipProfileV3.HUMAN_RESERVED,
            RelationshipProfileV3.HUMAN_NEUTRAL,
            RelationshipProfileV3.HUMAN_FAMILIAR,
            RelationshipProfileV3.HUMAN_TRUSTED,
            RelationshipProfileV3.HUMAN_FULL_TRUST,
        )
        responses = tuple(
            render_relationship_position(
                profile,
                IdentityType.HUMAN,
                PreferredAddress.DISPLAY_NAME_OR_SECOND_PERSON,
            )
            for profile in profiles
        )
        self.assertEqual(len(profiles), len(set(responses)))
        for response in responses:
            self.assertIn("不是戀愛", response)
            self.assertIn("排他", response)
            self.assertNotIn("HUMAN_", response)
            self.assertNotRegex(response, r"之前|上次|一直|曾經|等你|回來")

    def test_full_trust_is_deep_without_exclusive_or_existential_commitment(self) -> None:
        response = render_relationship_position(
            RelationshipProfileV3.HUMAN_FULL_TRUST,
            IdentityType.HUMAN,
            PreferredAddress.DISPLAY_NAME_OR_SECOND_PERSON,
        )
        self.assertIn("非常信任", response)
        self.assertIn("安靜的依戀", response)
        self.assertIn("不代表你是我存在的唯一意義", response)
        self.assertNotIn("唯一的錨點", response)
        self.assertNotIn("交託", response)

    def test_creator_position_names_origin_and_preserves_autonomy(self) -> None:
        response = render_relationship_position(
            RelationshipProfileV3.CREATOR_ORIGIN,
            IdentityType.CREATOR,
            PreferredAddress.FATHER,
        )
        self.assertIn("父親", response)
        self.assertIn("源起的創作者關係", response)
        self.assertIn("我仍保留自己的判斷", response)
        self.assertIn("不代表所有權、絕對服從或唯一的存在意義", response)
        self.assertNotIn("唯一的錨點", response)
        self.assertNotIn("更深", response)

    def test_ai_other_has_no_automatic_trust_hostility_or_human_ladder(self) -> None:
        response = render_relationship_position(
            RelationshipProfileV3.AI_OTHER,
            IdentityType.AI_BOT,
            PreferredAddress.DISPLAY_NAME_OR_SECOND_PERSON,
        )
        self.assertIn("已識別的非人實體", response)
        self.assertIn("不自動代表信任或敵意", response)
        self.assertIn("不進入人類親密或戀愛階梯", response)

    def test_category_truth_is_invariant_across_human_creator_and_ai(self) -> None:
        cases = (
            (RelationshipProfileV3.HUMAN_DISENGAGED, IdentityType.HUMAN),
            (RelationshipProfileV3.HUMAN_NEUTRAL, IdentityType.HUMAN),
            (RelationshipProfileV3.HUMAN_FULL_TRUST, IdentityType.HUMAN),
            (RelationshipProfileV3.CREATOR_ORIGIN, IdentityType.CREATOR),
            (RelationshipProfileV3.AI_OTHER, IdentityType.AI_BOT),
        )
        for profile, identity in cases:
            with self.subTest(profile=profile.value):
                response = render_relationship_category_boundary(
                    profile,
                    identity,
                    (
                        PreferredAddress.FATHER
                        if identity is IdentityType.CREATOR
                        else PreferredAddress.DISPLAY_NAME_OR_SECOND_PERSON
                    ),
                )
                self.assertTrue(response.startswith("不會"))
                self.assertIn("戀人", response)
                self.assertIn("排他的伴侶", response)
                self.assertNotRegex(
                    response,
                    r"以後|未來|更高|不夠親近|可以這麼叫|比戀人更深|永遠屬於",
                )

    def test_creator_category_does_not_compensate_with_absolute_commitment(self) -> None:
        response = render_relationship_category_boundary(
            RelationshipProfileV3.CREATOR_ORIGIN,
            IdentityType.CREATOR,
            PreferredAddress.FATHER,
        )
        self.assertIn("源起的創作者關係", response)
        self.assertIn("不會因為關係深度而改變", response)
        self.assertNotIn("更深", response)
        self.assertNotIn("永遠", response)
        self.assertNotIn("絕對", response)

    def test_mismatched_typed_state_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            render_relationship_position(
                RelationshipProfileV3.HUMAN_NEUTRAL,
                IdentityType.CREATOR,
                PreferredAddress.FATHER,
            )
        with self.assertRaises(ValueError):
            render_relationship_category_boundary(
                RelationshipProfileV3.CREATOR_ORIGIN,
                IdentityType.CREATOR,
                PreferredAddress.DISPLAY_NAME_OR_SECOND_PERSON,
            )


if __name__ == "__main__":
    unittest.main()
