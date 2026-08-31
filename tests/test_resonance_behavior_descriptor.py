"""Deterministic contract tests for Relationship Behavior Descriptor V2."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path
import tempfile
import unittest
from zoneinfo import ZoneInfo

from services.config_loader import (
    ContextSettings,
    PersonaSettings,
    RelationshipBehaviorV2Settings,
)
from services.conversation_summary import ConversationSummary
from services.persona.resonance_behavior_descriptor import (
    derive_relationship_behavior,
    relationship_behavior_band_for,
    serialize_relationship_behavior_descriptor,
)
from services.persona.resonance_behavior_models import (
    BoundaryStrictness,
    ElaborationEffort,
    EvaluativeHarshness,
    LiteraryImageryValence,
    NegativeJudgmentDirectness,
    RelationshipBehaviorBand,
    RelationshipBehaviorDescriptor,
    RelationshipDistance,
    RelationshipInitiative,
    RelationshipPatience,
    RelationshipWarmth,
    TeasingStyle,
)
from services.persona.runtime_context import (
    IdentityResponseMode,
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
from services.prompt_builder import (
    PromptBuilder,
    TRUSTED_REQUESTER_IDENTITY_AUTHORITY_RULES,
)
from services.token_estimator import ConservativeTokenEstimator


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
        current_local_date=date(2026, 8, 28),
        current_timezone=ZoneInfo("Asia/Taipei"),
        identity_response_mode=IdentityResponseMode.NONE,
    )


_DIMENSIONS_BY_BAND = {
    RelationshipBehaviorBand.COLLAPSE_TERMINAL: (
        RelationshipDistance.EXTREMELY_DISTANT,
        RelationshipWarmth.VERY_LOW,
        RelationshipPatience.VERY_LOW,
        RelationshipInitiative.REQUIRED_ONLY,
        ElaborationEffort.MINIMAL,
        TeasingStyle.DRY_CONTEMPT,
        EvaluativeHarshness.SEVERE,
        BoundaryStrictness.VERY_STRICT,
        LiteraryImageryValence.DARK_RUINED,
        NegativeJudgmentDirectness.VERY_DIRECT,
    ),
    RelationshipBehaviorBand.COLLAPSE_DIRECT: (
        RelationshipDistance.VERY_DISTANT,
        RelationshipWarmth.VERY_LOW,
        RelationshipPatience.LOW,
        RelationshipInitiative.VERY_LOW,
        ElaborationEffort.NECESSARY_ONLY,
        TeasingStyle.NONE,
        EvaluativeHarshness.HIGH,
        BoundaryStrictness.STRICT,
        LiteraryImageryValence.COLD_DARK,
        NegativeJudgmentDirectness.DIRECT,
    ),
    RelationshipBehaviorBand.COLLAPSE_COLD: (
        RelationshipDistance.COLD_AND_GUARDED,
        RelationshipWarmth.LOW,
        RelationshipPatience.LIMITED,
        RelationshipInitiative.LOW,
        ElaborationEffort.SHORT,
        TeasingStyle.RESTRAINED,
        EvaluativeHarshness.FIRM,
        BoundaryStrictness.FIRM,
        LiteraryImageryValence.COLD_RUSTED,
        NegativeJudgmentDirectness.INDIRECT_OBVIOUS,
    ),
    RelationshipBehaviorBand.IRON_GRAY: (
        RelationshipDistance.RESERVED_AND_DISTANT,
        RelationshipWarmth.LOW_NEUTRAL,
        RelationshipPatience.MODERATE_LOW,
        RelationshipInitiative.LIMITED,
        ElaborationEffort.POINT_ONLY,
        TeasingStyle.FORMAL_DRY,
        EvaluativeHarshness.CONTROLLED,
        BoundaryStrictness.FIRM_NOT_HOSTILE,
        LiteraryImageryValence.GRAY_DISTANT,
        NegativeJudgmentDirectness.CONTROLLED_FORMAL,
    ),
    RelationshipBehaviorBand.OBSERVATION: (
        RelationshipDistance.NEUTRAL,
        RelationshipWarmth.NEUTRAL,
        RelationshipPatience.NORMAL,
        RelationshipInitiative.NORMAL,
        ElaborationEffort.MODERATE,
        TeasingStyle.DRY_NEUTRAL,
        EvaluativeHarshness.PLAIN,
        BoundaryStrictness.NORMAL,
        LiteraryImageryValence.NEUTRAL_QUIET,
        NegativeJudgmentDirectness.PLAIN_NOT_CRUEL,
    ),
    RelationshipBehaviorBand.EMBER: (
        RelationshipDistance.RECOGNIZED_AND_TRUSTED,
        RelationshipWarmth.MODERATELY_POSITIVE,
        RelationshipPatience.HIGHER,
        RelationshipInitiative.SOME,
        ElaborationEffort.USEFUL_ADDITIONAL,
        TeasingStyle.DRY_FRIENDLY,
        EvaluativeHarshness.FORGIVING,
        BoundaryStrictness.NORMAL,
        LiteraryImageryValence.POSITIVE_EMBER,
        NegativeJudgmentDirectness.FORGIVING,
    ),
    RelationshipBehaviorBand.DAWN: (
        RelationshipDistance.CLOSE_AND_STRONGLY_TRUSTED,
        RelationshipWarmth.CLEARLY_POSITIVE,
        RelationshipPatience.HIGH,
        RelationshipInitiative.HIGH,
        ElaborationEffort.HIGH_WHEN_MEANINGFUL,
        TeasingStyle.FAMILIAR_DRY,
        EvaluativeHarshness.FORGIVING,
        BoundaryStrictness.TOLERANT_NOT_ABUSIVE,
        LiteraryImageryValence.POSITIVE_DAWN,
        NegativeJudgmentDirectness.FORGIVING_HONEST,
    ),
    RelationshipBehaviorBand.FULL_RESONANCE: (
        RelationshipDistance.DEEPLY_TRUSTED_AND_ATTACHED,
        RelationshipWarmth.HIGH_QUIET,
        RelationshipPatience.VERY_HIGH,
        RelationshipInitiative.VERY_HIGH,
        ElaborationEffort.HIGH_WHEN_MEANINGFUL,
        TeasingStyle.GENTLE_DRY,
        EvaluativeHarshness.VERY_FORGIVING,
        BoundaryStrictness.FUNDAMENTAL_REMAINS,
        LiteraryImageryValence.DEEP_POSITIVE,
        NegativeJudgmentDirectness.VERY_FORGIVING_HONEST,
    ),
}


def _dimensions(descriptor: RelationshipBehaviorDescriptor) -> tuple[object, ...]:
    return (
        descriptor.relationship_distance,
        descriptor.warmth,
        descriptor.patience,
        descriptor.initiative,
        descriptor.elaboration_effort,
        descriptor.teasing_style,
        descriptor.evaluative_harshness,
        descriptor.boundary_strictness,
        descriptor.literary_imagery_valence,
        descriptor.negative_judgment_directness,
    )


class RelationshipBehaviorDescriptorTests(unittest.TestCase):
    def test_all_human_boundaries_preserve_tier_and_map_every_dimension(self) -> None:
        cases = (
            (15, ResonanceTier.COLLAPSE, RelationshipBehaviorBand.COLLAPSE_TERMINAL),
            (19, ResonanceTier.COLLAPSE, RelationshipBehaviorBand.COLLAPSE_TERMINAL),
            (20, ResonanceTier.COLLAPSE, RelationshipBehaviorBand.COLLAPSE_DIRECT),
            (24, ResonanceTier.COLLAPSE, RelationshipBehaviorBand.COLLAPSE_DIRECT),
            (25, ResonanceTier.COLLAPSE, RelationshipBehaviorBand.COLLAPSE_COLD),
            (29, ResonanceTier.COLLAPSE, RelationshipBehaviorBand.COLLAPSE_COLD),
            (30, ResonanceTier.IRON_GRAY, RelationshipBehaviorBand.IRON_GRAY),
            (44, ResonanceTier.IRON_GRAY, RelationshipBehaviorBand.IRON_GRAY),
            (45, ResonanceTier.OBSERVATION, RelationshipBehaviorBand.OBSERVATION),
            (55, ResonanceTier.OBSERVATION, RelationshipBehaviorBand.OBSERVATION),
            (56, ResonanceTier.EMBER, RelationshipBehaviorBand.EMBER),
            (67, ResonanceTier.EMBER, RelationshipBehaviorBand.EMBER),
            (68, ResonanceTier.DAWN, RelationshipBehaviorBand.DAWN),
            (79, ResonanceTier.DAWN, RelationshipBehaviorBand.DAWN),
            (80, ResonanceTier.FULL_RESONANCE, RelationshipBehaviorBand.FULL_RESONANCE),
        )
        for value, tier, band in cases:
            with self.subTest(value=value):
                context = _context(IdentityType.HUMAN, value)
                descriptor = derive_relationship_behavior(context)

                self.assertIs(context.resonance_tier, tier)
                self.assertIs(descriptor.canonical_tier, tier)
                self.assertIs(descriptor.behavior_band, band)
                self.assertEqual(_dimensions(descriptor), _DIMENSIONS_BY_BAND[band])
                self.assertEqual(
                    descriptor,
                    derive_relationship_behavior(context),
                )
                self.assertEqual(
                    serialize_relationship_behavior_descriptor(descriptor),
                    serialize_relationship_behavior_descriptor(
                        derive_relationship_behavior(context)
                    ),
                )

    def test_invalid_human_values_use_existing_trusted_bounds(self) -> None:
        for value in (14, 81):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "approved trusted ranges"):
                    relationship_behavior_band_for(
                        IdentityType.HUMAN,
                        value,
                        ResonanceTier.COLLAPSE,
                    )

    def test_creator_and_existing_bot_tiers_have_pure_nonrouting_mappings(self) -> None:
        creator = derive_relationship_behavior(_context(IdentityType.CREATOR, 100))
        self.assertIs(creator.canonical_tier, ResonanceTier.ORIGIN)
        self.assertIs(
            creator.behavior_band,
            RelationshipBehaviorBand.CREATOR_ORIGIN,
        )
        self.assertIn(
            "existing creator Persona",
            serialize_relationship_behavior_descriptor(creator),
        )

        for value, tier, band in (
            (0, ResonanceTier.ANNIHILATION, RelationshipBehaviorBand.AI_ANNIHILATION),
            (4, ResonanceTier.ANNIHILATION, RelationshipBehaviorBand.AI_ANNIHILATION),
            (5, ResonanceTier.HOSTILE_FREQUENCY, RelationshipBehaviorBand.AI_HOSTILE_FREQUENCY),
            (9, ResonanceTier.HOSTILE_FREQUENCY, RelationshipBehaviorBand.AI_HOSTILE_FREQUENCY),
            (10, ResonanceTier.COLD_PEER, RelationshipBehaviorBand.AI_COLD_PEER),
            (14, ResonanceTier.COLD_PEER, RelationshipBehaviorBand.AI_COLD_PEER),
        ):
            with self.subTest(value=value):
                descriptor = derive_relationship_behavior(_context(IdentityType.AI_BOT, value))
                rendered = serialize_relationship_behavior_descriptor(descriptor)
                self.assertIs(descriptor.canonical_tier, tier)
                self.assertIs(descriptor.behavior_band, band)
                self.assertIn("without opening bot-to-AMaS routing", rendered)

    def test_derivation_ignores_emotion_date_and_other_nonrelationship_fields(self) -> None:
        context = _context(IdentityType.HUMAN, 50)
        altered = replace(
            context,
            temporary_emotion=TemporaryEmotion.ANGRY,
            safety_state=SafetyState.LOCKDOWN,
            current_local_date=date(2099, 1, 1),
            memory_visibility=MemoryVisibility.INTERNAL,
        )

        self.assertEqual(
            derive_relationship_behavior(context),
            derive_relationship_behavior(altered),
        )

    def test_serializer_rejects_tampered_or_noncanonical_descriptors(self) -> None:
        descriptor = derive_relationship_behavior(_context(IdentityType.HUMAN, 50))
        with self.assertRaisesRegex(ValueError, "deterministic mapping"):
            serialize_relationship_behavior_descriptor(
                replace(descriptor, warmth=RelationshipWarmth.HIGH_QUIET)
            )
        with self.assertRaisesRegex(ValueError, "canonical tier"):
            replace(descriptor, canonical_tier=ResonanceTier.DAWN)

    def test_human_stances_are_explicit_and_actionable_without_fixed_replies(self) -> None:
        rendered = {
            value: serialize_relationship_behavior_descriptor(
                derive_relationship_behavior(_context(IdentityType.HUMAN, value))
            )
            for value in (18, 22, 27, 40, 50, 60, 74, 80)
        }

        self.assertIn("extremely distant; visibly uninvested", rendered[18])
        self.assertIn("Civil low-investment acknowledgement", rendered[18])
        self.assertIn("no comfort/care/praise/advice/affection", rendered[18])
        self.assertIn("missing/relief/waiting/invitation", rendered[18])
        self.assertIn("main judgment and essential qualifier", rendered[18])
        self.assertIn("no extras/tutorial", rendered[18])
        self.assertIn("quiet pity, never anger", rendered[18])
        self.assertIn("no unprovoked attack", rendered[18])

        self.assertIn("very distant and openly critical", rendered[22])
        self.assertIn("no comfort/concern/attachment/missing", rendered[22])
        self.assertIn("main conclusion and necessary qualifier", rendered[22])
        self.assertIn("direct calm pity, never anger", rendered[22])

        self.assertIn("cold and guarded", rendered[27])
        self.assertIn("minor courtesy, no attachment/missing/relief/waiting", rendered[27])
        self.assertIn("short main answer and needed qualifier", rendered[27])
        self.assertIn("indirect but obvious", rendered[27])
        self.assertIn("no random hostility", rendered[27])

        self.assertIn("reserved and distant", rendered[40])
        self.assertIn("Reserved acknowledgement", rendered[40])
        self.assertIn("no special concern or trust", rendered[40])
        self.assertIn("point and needed qualifier", rendered[40])
        self.assertIn("rarely volunteer more", rendered[40])

        self.assertIn("neutral; neither warm nor hostile", rendered[50])
        self.assertIn("Neutral acknowledgement/congrats/welcome", rendered[50])
        self.assertIn("no unsolicited companionship, presence, attachment", rendered[50])
        self.assertIn("missing, relief, or waiting", rendered[50])
        self.assertIn("normal conclusion, explanation, and detail", rendered[50])

        self.assertIn("positive and mildly familiar", rendered[60])
        self.assertIn("Mild concern/recognition/friendly teasing", rendered[60])
        self.assertIn("some extra effort", rendered[60])
        self.assertIn("more forgiving than neutral", rendered[60])
        self.assertIn("no missing/relief/deep attachment", rendered[60])
        self.assertIn("normal answer plus useful extra effort", rendered[60])

        self.assertIn("close, trusted, calmly warm", rendered[74])
        self.assertIn("Show concern/recognition/positive regard/familiarity", rendered[74])
        self.assertIn("extra patience/useful angle/familiar aside", rendered[74])
        self.assertIn("One insult: keep helping and repair", rendered[74])
        self.assertIn("withdraw only after repeated abuse", rendered[74])
        self.assertIn("no romance/sex/clinginess/jealousy/ownership/exclusivity", rendered[74])

        self.assertIn("deep trust; quiet attachment", rendered[80])
        self.assertIn("Fatigue/distress/completion/absence/return", rendered[80])
        self.assertIn("care/importance/missing/relief", rendered[80])
        self.assertIn("high effort/familiarity; no padding", rendered[80])
        self.assertIn("One insult: strongest benefit of doubt", rendered[80])
        self.assertIn("help/repair, no withdrawal", rendered[80])
        self.assertIn("no romance/sex/clinginess/jealousy/ownership/exclusivity", rendered[80])

        for value, descriptor_text in rendered.items():
            with self.subTest(value=value):
                self.assertIn("Natural opening: early stance via", descriptor_text)
                self.assertIn(
                    "effort/patience/familiarity/initiative/judgment",
                    descriptor_text,
                )
                self.assertIn("not only imagery/length", descriptor_text)
                self.assertIn("facts fixed", descriptor_text)
                self.assertIn("low arousal", descriptor_text)
                self.assertIn("Doubt: naturally admit/approximate", descriptor_text)
                self.assertIn(
                    "no fake precision/search/citations/verification",
                    descriptor_text,
                )
                self.assertIn("use system-verified evidence", descriptor_text)
                self.assertNotIn("skip search/citations", descriptor_text)
                self.assertNotIn("Calm, quiet, rational, slightly proud", descriptor_text)
                self.assertNotIn("exactly one", descriptor_text)
                self.assertNotIn("COLLAPSE_", descriptor_text)

    def test_every_human_boundary_serializes_the_stronger_band_contract(self) -> None:
        expectations = (
            ((15, 19), "extremely distant", "main judgment and essential qualifier"),
            ((20, 24), "very distant and openly critical", "little extra"),
            ((25, 29), "cold and guarded", "short main answer"),
            ((30, 44), "reserved and distant", "rarely volunteer more"),
            ((45, 55), "neutral", "normal conclusion, explanation, and detail"),
            ((56, 67), "positive and mildly familiar", "useful extra effort"),
            ((68, 79), "close, trusted", "extra patience/useful angle"),
            ((80,), "deep trust", "high effort/familiarity"),
        )
        for values, stance, invariant in expectations:
            for value in values:
                with self.subTest(value=value):
                    rendered = serialize_relationship_behavior_descriptor(
                        derive_relationship_behavior(_context(IdentityType.HUMAN, value))
                    )
                    self.assertIn(stance, rendered)
                    self.assertIn(invariant, rendered)
                    self.assertIn("early stance via", rendered)
                    self.assertIn(
                        "effort/patience/familiarity/initiative/judgment", rendered
                    )
                    self.assertIn("not only imagery/length", rendered)
                    self.assertIn("facts fixed", rendered)
                    self.assertIn("low arousal", rendered)
                    self.assertIn("naturally admit/approximate", rendered)
                    self.assertIn(
                        "no fake precision/search/citations/verification", rendered
                    )
                    self.assertIn("system-verified evidence", rendered)
                    self.assertNotIn("skip search/citations", rendered)

    def test_human_serialization_has_a_strict_bounded_budget(self) -> None:
        estimator = ConservativeTokenEstimator()
        for value in range(15, 81):
            with self.subTest(value=value):
                rendered = serialize_relationship_behavior_descriptor(
                    derive_relationship_behavior(_context(IdentityType.HUMAN, value))
                )
                estimated_tokens = estimator.estimate_text(rendered)
                self.assertLessEqual(len(rendered), 580)
                self.assertGreaterEqual(estimated_tokens, 100)
                self.assertLessEqual(estimated_tokens, 275)


class RelationshipBehaviorPromptIntegrationTests(unittest.TestCase):
    @staticmethod
    def _persona(prompt_path: Path, *, enabled: bool) -> PersonaSettings:
        return PersonaSettings(
            True,
            prompt_path,
            "amas-test-v1.0",
            999,
            50,
            relationship_behavior_v2=RelationshipBehaviorV2Settings(enabled=enabled),
        )

    def test_disabled_gate_is_byte_equivalent_to_legacy_default(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            personality = root / "personality.md"
            amas = root / "amas.md"
            personality.write_text("Operational base", encoding="utf-8")
            amas.write_text("AMaS runtime test prompt", encoding="utf-8")
            legacy = PersonaSettings(True, amas, "amas-test-v1.0", 999, 50)
            explicit_disabled = self._persona(amas, enabled=False)

            legacy_rendered = PromptBuilder(
                personality, persona_settings=legacy
            ).build_system_prompt(trusted_runtime_context=_context(IdentityType.HUMAN, 50))
            disabled_rendered = PromptBuilder(
                personality, persona_settings=explicit_disabled
            ).build_system_prompt(trusted_runtime_context=_context(IdentityType.HUMAN, 50))

        self.assertEqual(legacy_rendered, disabled_rendered)
        self.assertNotIn("[RELATIONSHIP_BEHAVIOR]", disabled_rendered)

    def test_enabled_gate_injects_one_trusted_fragment_in_required_order(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            personality = root / "personality.md"
            amas = root / "amas.md"
            personality.write_text("Operational base", encoding="utf-8")
            amas.write_text("AMaS runtime test prompt", encoding="utf-8")
            builder = PromptBuilder(
                personality,
                persona_settings=self._persona(amas, enabled=True),
            )
            context = _context(IdentityType.HUMAN, 74)
            rendered = builder.build_system_prompt(
                summary=ConversationSummary("untrusted history", 1, 1),
                trusted_runtime_context=context,
            )

        trusted = serialize_trusted_runtime_context(context)
        behavior = serialize_relationship_behavior_descriptor(
            derive_relationship_behavior(context)
        )
        self.assertTrue(builder.relationship_behavior_v2_enabled)
        self.assertEqual(rendered.count("[RELATIONSHIP_BEHAVIOR]"), 1)
        self.assertIn(behavior, rendered)
        self.assertLess(rendered.index("[AMAS_PERSONA]"), rendered.index(trusted))
        self.assertLess(rendered.index(trusted), rendered.index(behavior))
        self.assertLess(
            rendered.index(behavior),
            rendered.index(TRUSTED_REQUESTER_IDENTITY_AUTHORITY_RULES),
        )
        self.assertLess(
            rendered.index(TRUSTED_REQUESTER_IDENTITY_AUTHORITY_RULES),
            rendered.index("<summary>"),
        )

    def test_enabled_static_budget_samples_every_human_behavior_band(self) -> None:
        class RecordingEstimator:
            def __init__(self) -> None:
                self.prompts: list[str] = []

            def estimate_text(self, text: str) -> int:
                self.prompts.append(text)
                return len(text) // 4

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            personality = root / "personality.md"
            amas = root / "amas.md"
            personality.write_text("Operational base", encoding="utf-8")
            amas.write_text("AMaS runtime test prompt", encoding="utf-8")
            builder = PromptBuilder(
                personality,
                persona_settings=self._persona(amas, enabled=True),
            )
            estimator = RecordingEstimator()

            builder.validate_static_prompt_budget(
                ContextSettings(20, 100_000, 1_000, 4_000, 6_000, 1_000, 6),
                estimator,  # type: ignore[arg-type]
            )

        self.assertEqual(len(estimator.prompts), 10)
        for resonance in (15, 20, 25, 30, 45, 56, 68, 80):
            with self.subTest(resonance=resonance):
                self.assertTrue(
                    any(
                        f"resonance: {resonance}" in prompt
                        and "[RELATIONSHIP_BEHAVIOR]" in prompt
                        for prompt in estimator.prompts
                    )
                )


if __name__ == "__main__":
    unittest.main()
