"""Tests for cached personality loading and system-prompt construction."""

import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from services.config_loader import load_bot_settings
from services.prompt_builder import (
    PersonalityFileEmptyError,
    PersonalityFileNotFoundError,
    PromptBuilder,
    TRUSTED_REQUESTER_IDENTITY_AUTHORITY_RULES,
)
from services.conversation_summary import ConversationSummary
from services.persona.prompt_profile import PromptProfile
from services.persona.relationship_profile import (
    RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MARKER,
    RelationshipProfileV3,
)
from services.persona.relationship_continuity import (
    RETURN_AFTER_ABSENCE_BOUNDARY_HEADING,
    serialize_return_after_absence_boundary,
)
from services.persona.resonance_behavior_descriptor import (
    derive_relationship_behavior,
    serialize_relationship_behavior_descriptor,
)
from services.persona.runtime_context import (
    IdentityType,
    MemoryVisibility,
    PreferredAddress,
    RitualIntensity,
    SafetyState,
    TemporaryEmotion,
    TrustedRuntimeContext,
    resonance_tier_for,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _character_context() -> TrustedRuntimeContext:
    return TrustedRuntimeContext(
        identity=IdentityType.HUMAN,
        resonance=50,
        resonance_tier=resonance_tier_for(IdentityType.HUMAN, 50),
        preferred_address=PreferredAddress.DISPLAY_NAME_OR_SECOND_PERSON,
        temporary_emotion=TemporaryEmotion.CALM,
        safety_state=SafetyState.CLEAR,
        peer_ai_whitelisted=False,
        peer_ai_dialogue_enabled=False,
        peer_ai_session_id=None,
        ritual_verified=False,
        ritual_type=None,
        ritual_intensity=RitualIntensity.R0,
        memory_visibility=MemoryVisibility.PUBLIC_CHANNEL,
        current_local_date=date(2026, 8, 29),
        current_timezone=ZoneInfo("Asia/Taipei"),
    )


class PromptBuilderTests(unittest.TestCase):
    def test_loads_default_utf8_personality_file(self) -> None:
        prompt_builder = PromptBuilder()

        system_prompt = prompt_builder.build_system_prompt()

        self.assertIn("繁體中文", system_prompt)
        self.assertIn("固定系統規則", system_prompt)

    def test_fixed_rules_describe_available_non_permanent_context(self) -> None:
        system_prompt = PromptBuilder().build_system_prompt()

        self.assertIn("recent conversation messages", system_prompt)
        self.assertIn("對話摘要", system_prompt)
        self.assertIn("Ambient Context", system_prompt)
        self.assertIn("Discord Reply", system_prompt)
        self.assertIn("不是永久保存", system_prompt)
        self.assertIn("呼叫前的近期頻道對話", system_prompt)
        self.assertIn("即使那些訊息並非直接對你說出", system_prompt)
        self.assertIn("搜尋、來源與網頁段落的狀態只能由本次請求", system_prompt)
        self.assertNotIn("完全沒有記憶", system_prompt)

    def test_image_request_adds_the_fixed_multimodal_safety_rules(self) -> None:
        system_prompt = PromptBuilder().build_system_prompt(includes_images=True)

        self.assertIn("包含圖片的 Discord 對話", system_prompt)
        self.assertIn("不得聲稱沒有收到圖片", system_prompt)
        self.assertIn("不得提及底層模型切換", system_prompt)
        self.assertIn("圖片回答規則", system_prompt)
        self.assertIn("先說結論", system_prompt)
        self.assertIn("直接可見的內容", system_prompt)
        self.assertIn("先前純文字模型的推測", system_prompt)
        self.assertIn("本次實際收到的圖片優先", system_prompt)
        self.assertIn("不輸出或要求隱藏推理", system_prompt)

    def test_text_prompt_has_new_evidence_rules_without_full_image_answer_rules(self) -> None:
        system_prompt = PromptBuilder().build_system_prompt()

        self.assertIn("新證據與修正規則", system_prompt)
        self.assertIn("先前 assistant 回答不是不可推翻的事實來源", system_prompt)
        self.assertNotIn("圖片回答規則", system_prompt)

    def test_missing_personality_file_raises_custom_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_path = Path(temporary_directory) / "missing-personality.md"

            with self.assertRaises(PersonalityFileNotFoundError):
                PromptBuilder(missing_path)

    def test_blank_personality_file_raises_custom_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            personality_path = Path(temporary_directory) / "personality.md"
            personality_path.write_text(" \n\t ", encoding="utf-8")

            with self.assertRaises(PersonalityFileEmptyError):
                PromptBuilder(personality_path)

    def test_build_system_prompt_uses_cached_file_content(self) -> None:
        personality_path = Path("cached-personality.md")

        with patch(
            "services.prompt_builder.Path.read_text", return_value="快取人格"
        ) as read_text:
            prompt_builder = PromptBuilder(personality_path)
            first_prompt = prompt_builder.build_system_prompt()
            second_prompt = prompt_builder.build_system_prompt()

        self.assertEqual(read_text.call_count, 1)
        self.assertEqual(first_prompt, second_prompt)
        self.assertIn("快取人格", first_prompt)


class PromptBuilderSummaryTests(unittest.TestCase):
    def test_summary_is_added_in_a_distinct_delimited_section(self) -> None:
        prompt_builder = PromptBuilder()
        summary = ConversationSummary(
            text="使用者偏好繁體中文。",
            source_message_count=2,
            revision=1,
        )

        system_prompt = prompt_builder.build_system_prompt(summary=summary)

        self.assertIn("# 先前對話摘要", system_prompt)
        self.assertIn("<summary>", system_prompt)
        self.assertIn(summary.text, system_prompt)
        self.assertIn("</summary>", system_prompt)
        self.assertEqual(
            prompt_builder.build_system_prompt(),
            prompt_builder._system_prompt,
        )


class PromptBuilderContinuityCompositionTests(unittest.TestCase):
    def setUp(self) -> None:
        settings = load_bot_settings(PROJECT_ROOT / "config" / "bot_config.json")
        self.builder = PromptBuilder(persona_settings=settings.persona)
        self.context = _character_context()

    def test_normal_character_prompt_has_no_generic_continuity_metadata(self) -> None:
        summary = ConversationSummary("untrusted summary claims a prior event", 1, 1)

        rendered = self.builder.build_system_prompt(
            summary=summary,
            trusted_runtime_context=self.context,
            profile=PromptProfile.CHARACTER,
        )
        descriptor = serialize_relationship_behavior_descriptor(
            derive_relationship_behavior(self.context)
        )

        self.assertIn(descriptor, rendered)
        self.assertIn(TRUSTED_REQUESTER_IDENTITY_AUTHORITY_RULES, rendered)
        self.assertNotIn("[RELATIONSHIP CONTINUITY", rendered)
        self.assertNotIn("Prior_event=", rendered)
        self.assertNotIn("LAST RECORDED COMPLETED DIRECT EXCHANGE", rendered)
        self.assertNotIn("使用者提供的錯誤碼、例外、服務狀態", rendered)

    def test_creator_normal_prompt_keeps_trusted_creator_authority(self) -> None:
        creator_context = TrustedRuntimeContext(
            identity=IdentityType.CREATOR,
            resonance=100,
            resonance_tier=resonance_tier_for(IdentityType.CREATOR, 100),
            preferred_address=PreferredAddress.FATHER,
            temporary_emotion=TemporaryEmotion.CALM,
            safety_state=SafetyState.CLEAR,
            peer_ai_whitelisted=False,
            peer_ai_dialogue_enabled=False,
            peer_ai_session_id=None,
            ritual_verified=False,
            ritual_type=None,
            ritual_intensity=RitualIntensity.R0,
            memory_visibility=MemoryVisibility.PUBLIC_CHANNEL,
            current_local_date=date(2026, 8, 29),
            current_timezone=ZoneInfo("Asia/Taipei"),
        )

        rendered = self.builder.build_system_prompt(
            trusted_runtime_context=creator_context,
            profile=PromptProfile.CHARACTER,
        )

        self.assertIn("identity: CREATOR", rendered)
        self.assertIn("resonance: 100", rendered)
        self.assertNotIn("[RELATIONSHIP CONTINUITY", rendered)

    def test_assistant_prompt_remains_byte_identical_when_boundary_is_supplied(self) -> None:
        without_boundary = self.builder.build_system_prompt(
            trusted_runtime_context=self.context,
            profile=PromptProfile.ASSISTANT,
        )
        with_boundary = self.builder.build_system_prompt(
            trusted_runtime_context=self.context,
            profile=PromptProfile.ASSISTANT,
            continuity_boundary=serialize_return_after_absence_boundary(),
        )

        self.assertEqual(with_boundary, without_boundary)
        self.assertNotIn("[RELATIONSHIP CONTINUITY", with_boundary)

    def test_generic_continuity_facts_are_not_a_prompt_builder_api(self) -> None:
        with self.assertRaises(TypeError):
            self.builder.build_system_prompt(
                trusted_runtime_context=self.context,
                profile=PromptProfile.CHARACTER,
                continuity_facts="untyped history",  # type: ignore[call-arg]
            )

    def test_character_return_boundary_is_typed_and_exclusive(self) -> None:
        boundary = serialize_return_after_absence_boundary()
        rendered = self.builder.build_system_prompt(
            trusted_runtime_context=self.context,
            profile=PromptProfile.CHARACTER,
            continuity_boundary=boundary,
        )

        self.assertIn(RETURN_AFTER_ABSENCE_BOUNDARY_HEADING, rendered)
        self.assertNotIn("[RELATIONSHIP CONTINUITY — VERIFIED", rendered)
        self.assertNotIn("使用者提供的錯誤碼、例外、服務狀態", rendered)
        with self.assertRaises(TypeError):
            self.builder.build_system_prompt(
                trusted_runtime_context=self.context,
                profile=PromptProfile.CHARACTER,
                continuity_boundary=boundary,
                continuity_facts="removed",  # type: ignore[call-arg]
            )


class PromptBuilderRelationshipProfileV3CompositionTests(unittest.TestCase):
    def setUp(self) -> None:
        settings = load_bot_settings(PROJECT_ROOT / "config" / "bot_config.json")
        self.builder = PromptBuilder(persona_settings=settings.persona)
        self.context = _character_context()

    def test_cached_v3_asset_replaces_v2_and_preserves_authority_order(self) -> None:
        contract = self.builder.relationship_profile_v3_shared_contract()
        asset = self.builder.relationship_profile_v3_asset_for(
            RelationshipProfileV3.HUMAN_NEUTRAL
        )
        boundary = serialize_return_after_absence_boundary()

        rendered = self.builder.build_system_prompt(
            trusted_runtime_context=self.context,
            profile=PromptProfile.CHARACTER,
            continuity_boundary=boundary,
            relationship_profile_v3_shared_contract=contract,
            relationship_profile_v3_asset=asset,
        )

        self.assertEqual(1, rendered.count(RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MARKER))
        self.assertEqual(1, rendered.count("RELATIONSHIP_PROFILE_V3: HUMAN_NEUTRAL"))
        self.assertEqual(1, rendered.count("RETURN / ABSENCE BOUNDARY"))
        self.assertNotIn("[RELATIONSHIP_BEHAVIOR]", rendered)
        self.assertLess(
            rendered.index("[TRUSTED_RUNTIME_CONTEXT]"),
            rendered.index(TRUSTED_REQUESTER_IDENTITY_AUTHORITY_RULES),
        )
        self.assertLess(
            rendered.index(TRUSTED_REQUESTER_IDENTITY_AUTHORITY_RULES),
            rendered.index(RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MARKER),
        )
        self.assertLess(
            rendered.index(RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MARKER),
            rendered.index("RELATIONSHIP_PROFILE_V3: HUMAN_NEUTRAL"),
        )
        self.assertLess(
            rendered.index("RELATIONSHIP_PROFILE_V3: HUMAN_NEUTRAL"),
            rendered.index("RETURN / ABSENCE BOUNDARY"),
        )

    def test_v3_asset_resolution_is_memory_only_after_builder_startup(self) -> None:
        contract = self.builder.relationship_profile_v3_shared_contract()
        asset = self.builder.relationship_profile_v3_asset_for(
            RelationshipProfileV3.HUMAN_NEUTRAL
        )
        with patch(
            "services.persona.relationship_profile.RelationshipProfileAssetLoader.load_all",
            side_effect=AssertionError("V3 assets must not load per request."),
        ), patch(
            "services.persona.relationship_profile.RelationshipProfileAssetLoader.load_shared_contract",
            side_effect=AssertionError("V3 contract must not load per request."),
        ):
            first = self.builder.build_system_prompt(
                trusted_runtime_context=self.context,
                profile=PromptProfile.CHARACTER,
                relationship_profile_v3_shared_contract=contract,
                relationship_profile_v3_asset=asset,
            )
            second = self.builder.build_system_prompt(
                trusted_runtime_context=self.context,
                profile=PromptProfile.CHARACTER,
                relationship_profile_v3_shared_contract=contract,
                relationship_profile_v3_asset=asset,
            )

        self.assertEqual(first, second)

    def test_v3_asset_is_rejected_for_assistant_prompt_profile(self) -> None:
        contract = self.builder.relationship_profile_v3_shared_contract()
        asset = self.builder.relationship_profile_v3_asset_for(
            RelationshipProfileV3.HUMAN_NEUTRAL
        )

        with self.assertRaises(ValueError):
            self.builder.build_system_prompt(
                trusted_runtime_context=self.context,
                profile=PromptProfile.ASSISTANT,
                relationship_profile_v3_shared_contract=contract,
                relationship_profile_v3_asset=asset,
            )

    def test_v3_contract_and_profile_are_one_atomic_relationship_layer(self) -> None:
        contract = self.builder.relationship_profile_v3_shared_contract()
        asset = self.builder.relationship_profile_v3_asset_for(
            RelationshipProfileV3.HUMAN_NEUTRAL
        )

        with self.assertRaises(ValueError):
            self.builder.build_system_prompt(
                trusted_runtime_context=self.context,
                profile=PromptProfile.CHARACTER,
                relationship_profile_v3_shared_contract=contract,
            )
        with self.assertRaises(ValueError):
            self.builder.build_system_prompt(
                trusted_runtime_context=self.context,
                profile=PromptProfile.CHARACTER,
                relationship_profile_v3_asset=asset,
            )


if __name__ == "__main__":
    unittest.main()
