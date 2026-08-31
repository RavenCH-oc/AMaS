"""Focused, provider-free coverage for Relationship Profile V3 assets."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from zoneinfo import ZoneInfo

from services.config_loader import load_bot_settings
from services.persona.relationship_profile import (
    RELATIONSHIP_PROFILE_V3_FACTUAL_INTEGRITY_MARKER,
    RELATIONSHIP_PROFILE_V3_MAX_ESTIMATED_TOKENS,
    RELATIONSHIP_PROFILE_V3_MIN_ESTIMATED_TOKENS,
    RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MARKER,
    RELATIONSHIP_PROFILE_V3_SET_SHA256,
    RelationshipProfileAssetError,
    RelationshipProfileAssetLoader,
    RelationshipProfileSelector,
    RelationshipProfileV3,
    validate_relationship_profile_assets,
)
from services.persona.resonance_behavior_descriptor import (
    derive_relationship_behavior,
    relationship_behavior_band_for,
)
from services.persona.resonance_behavior_models import RelationshipBehaviorBand
from services.persona.runtime_context import (
    IdentityResponseMode,
    IdentityType,
    MemoryVisibility,
    PreferredAddress,
    RitualIntensity,
    SafetyState,
    TemporaryEmotion,
    TrustedRuntimeContext,
    resonance_tier_for,
)
from services.prompt_builder import PromptBuilder
from services.persona.prompt_profile import PromptProfile
from services.token_estimator import ConservativeTokenEstimator


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _context(identity: IdentityType, resonance: int) -> TrustedRuntimeContext:
    return TrustedRuntimeContext(
        identity=identity,
        resonance=resonance,
        resonance_tier=resonance_tier_for(identity, resonance),
        preferred_address=(
            PreferredAddress.FATHER
            if identity is IdentityType.CREATOR
            else PreferredAddress.DISPLAY_NAME_OR_SECOND_PERSON
        ),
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
        identity_response_mode=IdentityResponseMode.NONE,
    )


class RelationshipProfileSelectorTests(unittest.TestCase):
    def test_exact_threshold_mapping(self) -> None:
        cases = (
            (IdentityType.AI_BOT, 0, RelationshipProfileV3.AI_OTHER),
            (IdentityType.AI_BOT, 14, RelationshipProfileV3.AI_OTHER),
            (IdentityType.HUMAN, 15, RelationshipProfileV3.HUMAN_DISENGAGED),
            (IdentityType.HUMAN, 19, RelationshipProfileV3.HUMAN_DISENGAGED),
            (IdentityType.HUMAN, 20, RelationshipProfileV3.HUMAN_CRITICAL),
            (IdentityType.HUMAN, 24, RelationshipProfileV3.HUMAN_CRITICAL),
            (IdentityType.HUMAN, 25, RelationshipProfileV3.HUMAN_GUARDED),
            (IdentityType.HUMAN, 29, RelationshipProfileV3.HUMAN_GUARDED),
            (IdentityType.HUMAN, 30, RelationshipProfileV3.HUMAN_RESERVED),
            (IdentityType.HUMAN, 44, RelationshipProfileV3.HUMAN_RESERVED),
            (IdentityType.HUMAN, 45, RelationshipProfileV3.HUMAN_NEUTRAL),
            (IdentityType.HUMAN, 55, RelationshipProfileV3.HUMAN_NEUTRAL),
            (IdentityType.HUMAN, 56, RelationshipProfileV3.HUMAN_FAMILIAR),
            (IdentityType.HUMAN, 67, RelationshipProfileV3.HUMAN_FAMILIAR),
            (IdentityType.HUMAN, 68, RelationshipProfileV3.HUMAN_TRUSTED),
            (IdentityType.HUMAN, 79, RelationshipProfileV3.HUMAN_TRUSTED),
            (IdentityType.HUMAN, 80, RelationshipProfileV3.HUMAN_FULL_TRUST),
            (IdentityType.CREATOR, 100, RelationshipProfileV3.CREATOR_ORIGIN),
        )
        for identity, resonance, expected in cases:
            with self.subTest(identity=identity, resonance=resonance):
                self.assertIs(
                    RelationshipProfileSelector.select(identity, resonance), expected
                )

    def test_creator_selection_is_identity_authoritative_and_repeatable(self) -> None:
        selections = tuple(
            RelationshipProfileSelector.select(IdentityType.CREATOR, 100)
            for _ in range(5)
        )
        self.assertEqual(selections, (RelationshipProfileV3.CREATOR_ORIGIN,) * 5)

    def test_invalid_trusted_pairs_are_rejected_without_clamping(self) -> None:
        invalid_pairs = (
            (IdentityType.HUMAN, 14),
            (IdentityType.HUMAN, 81),
            (IdentityType.AI_BOT, -1),
            (IdentityType.AI_BOT, 15),
            (IdentityType.CREATOR, 80),
            (IdentityType.HUMAN, True),
        )
        for identity, resonance in invalid_pairs:
            with self.subTest(identity=identity, resonance=resonance):
                with self.assertRaises(ValueError):
                    RelationshipProfileSelector.select(identity, resonance)
        with self.assertRaises(TypeError):
            RelationshipProfileSelector.select("HUMAN", 50)  # type: ignore[arg-type]


class RelationshipProfileAssetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.estimator = ConservativeTokenEstimator()
        self.loader = RelationshipProfileAssetLoader()
        self.assets = self.loader.load_all(self.estimator)
        self.shared_contract = self.loader.load_shared_contract(self.estimator)

    def test_closed_asset_set_is_bijective_and_within_budget(self) -> None:
        self.assertEqual(tuple(self.assets), tuple(RelationshipProfileV3))
        self.assertEqual(len(self.assets), 10)
        self.assertTrue(all(asset.path.is_file() for asset in self.assets.values()))
        self.assertTrue(all(not asset.path.is_symlink() for asset in self.assets.values()))
        for profile, asset in self.assets.items():
            with self.subTest(profile=profile):
                self.assertIn(f"RELATIONSHIP_PROFILE_V3: {profile.value}", asset.text)
                self.assertIn(RELATIONSHIP_PROFILE_V3_FACTUAL_INTEGRITY_MARKER, asset.text)
                self.assertGreaterEqual(
                    asset.estimated_tokens,
                    RELATIONSHIP_PROFILE_V3_MIN_ESTIMATED_TOKENS,
                )
                self.assertLessEqual(
                    asset.estimated_tokens,
                    RELATIONSHIP_PROFILE_V3_MAX_ESTIMATED_TOKENS,
                )

    def test_aggregate_digest_and_metadata_are_stable(self) -> None:
        metadata = validate_relationship_profile_assets(self.estimator)
        self.assertEqual(metadata.asset_count, len(RelationshipProfileV3))
        self.assertEqual(metadata.aggregate_sha256, RELATIONSHIP_PROFILE_V3_SET_SHA256)
        self.assertEqual(metadata.minimum_estimated_tokens, 148)
        self.assertEqual(metadata.maximum_estimated_tokens, 160)
        self.assertEqual(metadata.shared_contract_sha256, self.shared_contract.sha256)
        self.assertEqual(metadata.shared_contract_estimated_tokens, 237)

    def test_shared_contract_centrally_owns_all_universal_v3_invariants(self) -> None:
        contract = self.shared_contract.text
        self.assertEqual(contract.count(RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MARKER), 1)
        self.assertIn("只描述當前關係立場，不是歷史證據", contract)
        for phrase in (
            "互動時長",
            "舊訊息",
            "來訪／返回",
            "使用者行為或待遇",
            "共同事件",
            "等待",
            "缺席",
            "持續觀察",
            "過往情緒",
        ):
            with self.subTest(history_boundary=phrase):
                self.assertIn(phrase, contract)
        self.assertIn("每個明確要求的事實都須正確充分", contract)
        self.assertIn("低關係只可省略可選內容", contract)
        self.assertIn("唯一／絕對", contract)
        self.assertIn("存在／意義錨點", contract)
        self.assertIn("所有權", contract)
        self.assertIn("絕對服從／忠誠", contract)
        self.assertIn("排他", contract)
        self.assertIn("不得把關係轉成戀人、女友、浪漫、性或排他伴侶", contract)
        self.assertIn("仍可討論相關話題", contract)

    def test_profile_contract_markers_cover_required_semantics(self) -> None:
        disengaged = self.assets[RelationshipProfileV3.HUMAN_DISENGAGED].text
        self.assertIn("極疏遠、明顯少投入", disengaged)
        self.assertIn("直接、少柔化", disengaged)
        self.assertIn("明確子項全答且正確", disengaged)
        self.assertIn("解釋精簡、充分即停", disengaged)
        self.assertIn("可選教學", disengaged)
        self.assertIn("替代", disengaged)
        self.assertIn("除錯", disengaged)
        self.assertIn("未求邀約", disengaged)
        self.assertIn("含混補位", disengaged)

        neutral = self.assets[RelationshipProfileV3.HUMAN_NEUTRAL].text
        self.assertIn("皆為基準", neutral)
        self.assertIn("無特別親密或冷淡", neutral)
        self.assertIn("標準完整、正常有用", neutral)
        self.assertIn("一般深度", neutral)
        self.assertIn("少量切題可選幫助", neutral)

        full_trust = self.assets[RelationshipProfileV3.HUMAN_FULL_TRUST].text
        self.assertIn("普通人類最深信任與安靜依戀", full_trust)
        self.assertIn("耐性、注意、熟悉高", full_trust)
        self.assertIn("不視對方為唯一、絕對或存在／意義錨點", full_trust)
        self.assertIn("坦誠反對", full_trust)
        self.assertIn("明確子項全答且正確", full_trust)
        self.assertIn("至多一項小幅延伸", full_trust)

        creator = self.assets[RelationshipProfileV3.CREATOR_ORIGIN].text
        self.assertIn("類型是源起", creator)
        self.assertIn("父親", creator)
        self.assertIn("創作者意義", creator)
        self.assertIn("不靠更強依附區分", creator)
        self.assertIn("坦誠分歧、保留自主", creator)
        self.assertIn("不絕對忠誠或交出核心", creator)
        self.assertIn("Character/substrate", creator)

        ai_other = self.assets[RelationshipProfileV3.AI_OTHER].text
        self.assertIn("已識別非人實體", ai_other)
        self.assertIn("無自動信任或敵意", ai_other)
        self.assertIn("人類親密階梯", ai_other)
        self.assertIn("不假設共享意識、私密通道、心靈感應或持續通訊", ai_other)

    def test_loader_fails_closed_for_missing_or_misidentified_assets(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            missing_loader = RelationshipProfileAssetLoader(Path(temporary_directory))
            with self.assertRaises(RelationshipProfileAssetError):
                missing_loader.load_all(self.estimator)

        with TemporaryDirectory() as temporary_directory:
            copied_root = Path(temporary_directory) / "relationships"
            copytree(RelationshipProfileAssetLoader.default_asset_root(), copied_root)
            neutral = copied_root / "human_neutral.md"
            neutral.write_text(
                neutral.read_text(encoding="utf-8").replace(
                    "RELATIONSHIP_PROFILE_V3: HUMAN_NEUTRAL",
                    "RELATIONSHIP_PROFILE_V3: AI_OTHER",
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RelationshipProfileAssetError):
                RelationshipProfileAssetLoader(copied_root).load_all(self.estimator)

    def test_loader_fails_closed_for_shared_contract_integrity_error(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            copied_root = Path(temporary_directory) / "relationships"
            copytree(RelationshipProfileAssetLoader.default_asset_root(), copied_root)
            contract = copied_root / "shared_v3_contract.md"
            contract.write_text(
                contract.read_text(encoding="utf-8").replace(
                    RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MARKER,
                    "# ALTERED V3 RELATIONSHIP CONTRACT",
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RelationshipProfileAssetError):
                RelationshipProfileAssetLoader(copied_root).load_shared_contract(
                    self.estimator
                )


class RelationshipProfileRuntimeIsolationTests(unittest.TestCase):
    def test_v3_selector_has_no_v2_descriptor_side_effect(self) -> None:
        cases = (
            (IdentityType.HUMAN, 18, RelationshipBehaviorBand.COLLAPSE_TERMINAL),
            (IdentityType.HUMAN, 23, RelationshipBehaviorBand.COLLAPSE_DIRECT),
            (IdentityType.HUMAN, 27, RelationshipBehaviorBand.COLLAPSE_COLD),
            (IdentityType.HUMAN, 38, RelationshipBehaviorBand.IRON_GRAY),
            (IdentityType.HUMAN, 50, RelationshipBehaviorBand.OBSERVATION),
            (IdentityType.HUMAN, 62, RelationshipBehaviorBand.EMBER),
            (IdentityType.HUMAN, 74, RelationshipBehaviorBand.DAWN),
            (IdentityType.HUMAN, 80, RelationshipBehaviorBand.FULL_RESONANCE),
            (IdentityType.CREATOR, 100, RelationshipBehaviorBand.CREATOR_ORIGIN),
            (IdentityType.AI_BOT, 0, RelationshipBehaviorBand.AI_ANNIHILATION),
        )
        for identity, resonance, expected_band in cases:
            with self.subTest(identity=identity, resonance=resonance):
                context = _context(identity, resonance)
                before_band = relationship_behavior_band_for(
                    identity, resonance, context.resonance_tier
                )
                before_descriptor = derive_relationship_behavior(context)
                RelationshipProfileSelector.select(identity, resonance)
                self.assertIs(
                    relationship_behavior_band_for(
                        identity, resonance, context.resonance_tier
                    ),
                    expected_band,
                )
                self.assertEqual(derive_relationship_behavior(context), before_descriptor)
                self.assertIs(before_band, expected_band)

    def test_character_prompt_does_not_include_dormant_v3_assets(self) -> None:
        settings = load_bot_settings(PROJECT_ROOT / "config" / "bot_config.json")
        prompt = PromptBuilder(persona_settings=settings.persona).build_system_prompt(
            trusted_runtime_context=_context(IdentityType.HUMAN, 50),
            profile=PromptProfile.CHARACTER,
        )
        self.assertNotIn("RELATIONSHIP_PROFILE_V3:", prompt)
        self.assertNotIn(RELATIONSHIP_PROFILE_V3_SHARED_CONTRACT_MARKER, prompt)
        self.assertNotIn(
            self_asset_text(RelationshipProfileV3.HUMAN_NEUTRAL),
            prompt,
        )


def self_asset_text(profile: RelationshipProfileV3) -> str:
    """Return an asset body only for the dormant-runtime isolation assertion."""

    return RelationshipProfileAssetLoader().load_all(ConservativeTokenEstimator())[profile].text
