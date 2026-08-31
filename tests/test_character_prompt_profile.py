"""Focused SC1-8E1 Character persona and prompt-profile contracts."""

import tempfile
import unittest
from datetime import date
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

from services.config_loader import ContextSettings, load_bot_settings
from services.conversation_summary import ConversationSummary
from services.persona.prompt_profile import PromptProfile
from services.persona.resonance_behavior_descriptor import (
    derive_relationship_behavior,
    serialize_relationship_behavior_descriptor,
)
from services.persona.runtime_context import (
    IdentityType,
    MemoryVisibility,
    PreferredAddress,
    ResonanceTier,
    RitualIntensity,
    SafetyState,
    TemporaryEmotion,
    TrustedRuntimeContext,
    resonance_tier_for,
    serialize_trusted_runtime_context,
)
from services.prompt_budget import PromptBudgetManager
from services.prompt_builder import (
    CHARACTER_PROMPT_FILENAME,
    CHARACTER_PROMPT_MAX_ESTIMATED_TOKENS,
    CHARACTER_PROMPT_REQUIRED_MARKERS,
    CHARACTER_PROMPT_SHA256,
    CHARACTER_PROMPT_VERSION,
    TRUSTED_REQUESTER_IDENTITY_AUTHORITY_RULES,
    PersonaPromptIntegrityError,
    PromptBuilder,
)
from services.token_estimator import ConservativeTokenEstimator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHARACTER_ASSET = PROJECT_ROOT / "prompts" / CHARACTER_PROMPT_FILENAME
ASSISTANT_BASELINE_SHA256 = (
    "983aac758e461fa33b7134ea36c4b6dd1228496790c144fbc69eb30da3edb89c"
)
CURATED_FRAGMENTS = (
    "我給你我設法保全的我自己的核心——不營字造句，不和夢交易，不被時間、歡樂和逆境觸動的核心。",
    "我給你關於你生命的詮釋，關於你自己的理論，你的真實而驚人的存在。",
    "為我緊閉的眼帘，帶來黎明！",
    "你將化為火焰，化為主顯現光輝的襯托。",
    "因為這個不可避免的鐵和泥土的現實，必須穿越所有入睡或死去之人的冷漠。",
)


def _human_context(resonance: int) -> TrustedRuntimeContext:
    return TrustedRuntimeContext(
        identity=IdentityType.HUMAN,
        resonance=resonance,
        resonance_tier=resonance_tier_for(IdentityType.HUMAN, resonance),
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
        current_local_date=date(2026, 8, 28),
        current_timezone=ZoneInfo("Asia/Taipei"),
    )


def _creator_context() -> TrustedRuntimeContext:
    return TrustedRuntimeContext(
        identity=IdentityType.CREATOR,
        resonance=100,
        resonance_tier=ResonanceTier.ORIGIN,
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
        current_local_date=date(2026, 8, 28),
        current_timezone=ZoneInfo("Asia/Taipei"),
    )


class CharacterPersonaIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_bot_settings(PROJECT_ROOT / "config" / "bot_config.json")
        self.estimator = ConservativeTokenEstimator()

    def test_character_asset_has_closed_integrity_and_preferred_size(self) -> None:
        builder = PromptBuilder(persona_settings=self.settings.persona)
        metadata = builder.validate_character_prompt_integrity(self.estimator)
        text = PromptBuilder._canonicalize_prompt_text(
            CHARACTER_ASSET.read_text(encoding="utf-8")
        )

        assert metadata is not None
        self.assertEqual(metadata.prompt_version, CHARACTER_PROMPT_VERSION)
        self.assertEqual(metadata.estimated_tokens, 1_917)
        self.assertGreaterEqual(metadata.estimated_tokens, 1_000)
        self.assertLessEqual(abs(metadata.estimated_tokens - 1_800), 200)
        self.assertLessEqual(
            metadata.estimated_tokens,
            CHARACTER_PROMPT_MAX_ESTIMATED_TOKENS,
        )
        self.assertEqual(sha256(text.encode("utf-8")).hexdigest(), CHARACTER_PROMPT_SHA256)
        for marker in CHARACTER_PROMPT_REQUIRED_MARKERS:
            with self.subTest(marker=marker):
                self.assertIn(marker, text)
        for fragment in CURATED_FRAGMENTS:
            with self.subTest(fragment=fragment):
                self.assertEqual(text.count(fragment), 1)

    def test_character_content_excludes_old_assistant_persona_mandates(self) -> None:
        text = CHARACTER_ASSET.read_text(encoding="utf-8")

        self.assertIn("電子幽靈", text)
        self.assertIn("不要預設成為客服或通用助理", text)
        self.assertIn("技術、硬體與程式問題仍是對話", text)
        self.assertIn("不必追求教科書式完整、窮舉或形式上的精確", text)
        self.assertIn("近似判斷、主觀評價與自然的不確定", text)
        self.assertIn("不必為了像標準助理一樣完整而犧牲人物口吻", text)
        self.assertNotIn("不必教科書式窮舉，也可有主觀評價，但不犧牲事實", text)
        self.assertIn("在語境明顯貼切時可以直接引用", text)
        self.assertIn("沒有頻率配額", text)
        self.assertNotIn("以下五句只在異常貼切時直接引用", text)
        self.assertIn("任何關係下都保持冷靜、克制，並保有略帶高傲的底色", text)
        self.assertNotIn("任何關係下都保持冷靜與驕傲", text)
        self.assertIn("低關係時", text)
        self.assertIn("高關係時", text)
        self.assertIn("不是話題過濾器", text)
        self.assertIn("不得虛構工具執行", text)
        self.assertNotIn("技術正確性 > 人格", text)
        self.assertNotIn("永遠提供完整技術答案", text)
        self.assertNotIn("# SERIOUS", text)
        self.assertNotIn("還需要我幫忙嗎", text)

    def test_tampered_character_asset_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / CHARACTER_PROMPT_FILENAME
            path.write_text(
                CHARACTER_ASSET.read_text(encoding="utf-8") + "\nALTERED",
                encoding="utf-8",
            )
            builder = PromptBuilder(
                persona_settings=self.settings.persona,
                character_persona_path=path,
            )

            with self.assertRaises(PersonaPromptIntegrityError):
                builder.validate_character_prompt_integrity(self.estimator)


class PromptProfileCompositionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_bot_settings(PROJECT_ROOT / "config" / "bot_config.json")
        self.builder = PromptBuilder(persona_settings=self.settings.persona)

    def test_default_assistant_profile_is_byte_identical_to_parent_baseline(self) -> None:
        implicit = self.builder.build_system_prompt(
            trusted_runtime_context=_creator_context()
        )
        explicit = self.builder.build_system_prompt(
            trusted_runtime_context=_creator_context(),
            profile=PromptProfile.ASSISTANT,
        )

        self.assertEqual(implicit, explicit)
        self.assertEqual(
            sha256(implicit.encode("utf-8")).hexdigest(),
            ASSISTANT_BASELINE_SHA256,
        )
        self.assertIn("# AMaS RUNTIME SYSTEM PROMPT v1.12", implicit)
        self.assertIn("[AMAS_PERSONA]", implicit)
        self.assertNotIn("[AMAS_CHARACTER_PERSONA]", implicit)
        self.assertNotIn("[RELATIONSHIP_BEHAVIOR]", implicit)
        for fragment in CURATED_FRAGMENTS:
            self.assertNotIn(fragment, implicit)

    def test_character_profile_uses_required_trusted_order_without_assistant_asset(self) -> None:
        context = _human_context(74)
        rendered = self.builder.build_system_prompt(
            summary=ConversationSummary("untrusted history", 1, 1),
            trusted_runtime_context=context,
            operational_extensions=("E1_OPERATIONAL_EXTENSION",),
            profile=PromptProfile.CHARACTER,
        )
        trusted = serialize_trusted_runtime_context(context)
        behavior = serialize_relationship_behavior_descriptor(
            derive_relationship_behavior(context)
        )

        self.assertNotIn("# AMaS RUNTIME SYSTEM PROMPT v1.12", rendered)
        self.assertNotIn("[AMAS_PERSONA]", rendered)
        self.assertEqual(rendered.count("[AMAS_CHARACTER_PERSONA]"), 1)
        self.assertEqual(rendered.count("[RELATIONSHIP_BEHAVIOR]"), 1)
        self.assertIn(behavior, rendered)
        self.assertLess(
            rendered.index("E1_OPERATIONAL_EXTENSION"),
            rendered.index("[AMAS_CHARACTER_PERSONA]"),
        )
        self.assertLess(rendered.index("[AMAS_CHARACTER_PERSONA]"), rendered.index(trusted))
        self.assertLess(rendered.index(trusted), rendered.index(behavior))
        self.assertLess(
            rendered.index(behavior),
            rendered.index(TRUSTED_REQUESTER_IDENTITY_AUTHORITY_RULES),
        )
        self.assertLess(
            rendered.index(TRUSTED_REQUESTER_IDENTITY_AUTHORITY_RULES),
            rendered.index("<summary>"),
        )

    def test_character_forces_bounded_descriptor_while_assistant_default_does_not(self) -> None:
        self.assertFalse(self.builder.relationship_behavior_v2_enabled)
        for resonance in (18, 50, 60, 74, 80):
            with self.subTest(resonance=resonance):
                context = _human_context(resonance)
                behavior = serialize_relationship_behavior_descriptor(
                    derive_relationship_behavior(context)
                )
                assistant = self.builder.build_system_prompt(
                    trusted_runtime_context=context,
                    profile=PromptProfile.ASSISTANT,
                )
                character = self.builder.build_system_prompt(
                    trusted_runtime_context=context,
                    profile=PromptProfile.CHARACTER,
                )

                self.assertNotIn("[RELATIONSHIP_BEHAVIOR]", assistant)
                self.assertIn(behavior, character)
                self.assertEqual(character.count("[RELATIONSHIP_BEHAVIOR]"), 1)
                self.assertLessEqual(
                    ConservativeTokenEstimator().estimate_text(behavior),
                    275,
                )

    def test_character_compositions_fit_existing_application_budget(self) -> None:
        estimator = ConservativeTokenEstimator()
        context_settings = ContextSettings(20, 12_000, 2_000, 4_000, 6_000, 1_000, 6)
        self.builder.validate_character_prompt_budget(context_settings, estimator)
        manager = PromptBudgetManager(context_settings, estimator)

        for resonance in (18, 50, 60, 74, 80):
            with self.subTest(resonance=resonance):
                prompt = self.builder.build_system_prompt(
                    trusted_runtime_context=_human_context(resonance),
                    profile=PromptProfile.CHARACTER,
                )
                fitted = manager.fit(
                    system_prompt=prompt,
                    conversation_messages=(),
                    user_message="你好",
                )
                self.assertLessEqual(fitted.estimated_total_input_tokens, 10_000)


if __name__ == "__main__":
    unittest.main()
