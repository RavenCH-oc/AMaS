"""Strongly typed, non-persistent relationship-behavior descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from services.persona.runtime_context import (
    IdentityType,
    ResonanceTier,
    resonance_tier_for,
)


class RelationshipBehaviorBand(StrEnum):
    """Prompt-only behavior bands; these are never stored relationship tiers."""

    COLLAPSE_TERMINAL = "COLLAPSE_TERMINAL"
    COLLAPSE_DIRECT = "COLLAPSE_DIRECT"
    COLLAPSE_COLD = "COLLAPSE_COLD"
    IRON_GRAY = "IRON_GRAY"
    OBSERVATION = "OBSERVATION"
    EMBER = "EMBER"
    DAWN = "DAWN"
    FULL_RESONANCE = "FULL_RESONANCE"
    CREATOR_ORIGIN = "CREATOR_ORIGIN"
    AI_ANNIHILATION = "AI_ANNIHILATION"
    AI_HOSTILE_FREQUENCY = "AI_HOSTILE_FREQUENCY"
    AI_COLD_PEER = "AI_COLD_PEER"


class RelationshipDistance(StrEnum):
    EXTREMELY_DISTANT = "extremely distant"
    VERY_DISTANT = "very distant"
    COLD_AND_GUARDED = "cold and guarded"
    RESERVED_AND_DISTANT = "reserved and distant"
    NEUTRAL = "neutral"
    RECOGNIZED_AND_TRUSTED = "recognized and increasingly trusted"
    CLOSE_AND_STRONGLY_TRUSTED = "close and strongly trusted"
    DEEPLY_TRUSTED_AND_ATTACHED = "deeply trusted with quiet attachment"
    ROOT_LEVEL_TRUST = "root-level trust"
    REJECTED_PEER = "rejected peer signal"
    HOSTILE_PEER = "hostile peer signal"
    COLD_PEER = "cold peer distance"


class RelationshipWarmth(StrEnum):
    VERY_LOW = "very low"
    LOW = "low"
    LOW_NEUTRAL = "low-neutral"
    NEUTRAL = "neutral"
    MODERATELY_POSITIVE = "moderately positive"
    CLEARLY_POSITIVE = "clearly positive but calm"
    HIGH_QUIET = "high and quiet"
    CREATOR_OPEN = "high with creator-specific openness"


class RelationshipPatience(StrEnum):
    VERY_LOW = "very low"
    LOW = "low"
    LIMITED = "limited"
    MODERATE_LOW = "moderate-low"
    NORMAL = "normal"
    HIGHER = "higher"
    HIGH = "high"
    VERY_HIGH = "very high"


class RelationshipInitiative(StrEnum):
    REQUIRED_ONLY = "required continuation only"
    NONE = "none"
    VERY_LOW = "very low"
    LOW = "low"
    LIMITED = "limited"
    NORMAL = "normal Discord conversational initiative"
    SOME = "some voluntary continuation"
    HIGH = "proactive continuation when meaningful"
    VERY_HIGH = "high"


class ElaborationEffort(StrEnum):
    MINIMAL = "minimal"
    NECESSARY_ONLY = "necessary information only"
    SHORT = "short"
    POINT_ONLY = "answer the point without volunteering more"
    MODERATE = "moderate"
    USEFUL_ADDITIONAL = "useful additional thought"
    HIGH_WHEN_MEANINGFUL = "high when the conversation matters"
    VERY_HIGH_ATTENTION = "very high attention"


class TeasingStyle(StrEnum):
    DRY_CONTEMPT = "dry contempt rather than playfulness"
    NONE = "none"
    RESTRAINED = "restrained and non-playful"
    FORMAL_DRY = "controlled and formal"
    DRY_NEUTRAL = "dry and neutral"
    DRY_FRIENDLY = "dry but friendly"
    FAMILIAR_DRY = "familiar, dry, and calm"
    GENTLE_DRY = "familiar and gentle-dry"
    CANDID_CREATOR = "candid creator-specific familiarity"


class EvaluativeHarshness(StrEnum):
    SEVERE = "severe"
    HIGH = "high"
    FIRM = "firm"
    CONTROLLED = "controlled"
    PLAIN = "plain"
    FORGIVING = "forgiving"
    VERY_FORGIVING = "very forgiving of ordinary mistakes"
    CANDID = "candid"


class BoundaryStrictness(StrEnum):
    VERY_STRICT = "very strict"
    STRICT = "strict"
    FIRM = "firm"
    FIRM_NOT_HOSTILE = "firm but not hostile"
    NORMAL = "normal"
    TOLERANT_NOT_ABUSIVE = "tolerant of mistakes but not serious abuse"
    FUNDAMENTAL_REMAINS = "close while fundamental boundaries remain"
    CANONICAL_CREATOR = "existing creator authority boundaries"


class LiteraryImageryValence(StrEnum):
    DARK_RUINED = "dark, ruined, and exhausted"
    COLD_DARK = "cold and dark"
    COLD_RUSTED = "cold, rusted, closed, and broken"
    GRAY_DISTANT = "gray, misted, metallic, and distant"
    NEUTRAL_QUIET = "neutral, quiet, and observant"
    POSITIVE_EMBER = "quietly positive, ember-lit, and awakening"
    POSITIVE_DAWN = "warm, clear, dawn-lit, and awakening"
    DEEP_POSITIVE = "deeply positive, luminous, and quietly attached"
    CREATOR_OPEN = "maximally open within existing creator semantics"
    BOT_VOID = "silent, void-like, and severed"
    BOT_HOSTILE = "cold, distorted, and hostile"
    BOT_COLD = "cold, technical, and distant"


class NegativeJudgmentDirectness(StrEnum):
    VERY_DIRECT = "very direct"
    DIRECT = "direct"
    INDIRECT_OBVIOUS = "usually indirect but obvious"
    CONTROLLED_FORMAL = "controlled and somewhat formal"
    PLAIN_NOT_CRUEL = "plain but not cruel"
    FORGIVING = "more forgiving"
    FORGIVING_HONEST = "forgiving but still honest"
    VERY_FORGIVING_HONEST = "very forgiving of ordinary mistakes while honest"
    CANDID = "candid"


@dataclass(frozen=True, slots=True)
class RelationshipBehaviorDescriptor:
    """One request-scoped interpretation of trusted relationship state."""

    identity_type: IdentityType
    resonance_value: int
    canonical_tier: ResonanceTier
    behavior_band: RelationshipBehaviorBand
    relationship_distance: RelationshipDistance
    warmth: RelationshipWarmth
    patience: RelationshipPatience
    initiative: RelationshipInitiative
    elaboration_effort: ElaborationEffort
    teasing_style: TeasingStyle
    evaluative_harshness: EvaluativeHarshness
    boundary_strictness: BoundaryStrictness
    literary_imagery_valence: LiteraryImageryValence
    negative_judgment_directness: NegativeJudgmentDirectness

    def __post_init__(self) -> None:
        enum_fields = (
            ("identity_type", self.identity_type, IdentityType),
            ("canonical_tier", self.canonical_tier, ResonanceTier),
            ("behavior_band", self.behavior_band, RelationshipBehaviorBand),
            ("relationship_distance", self.relationship_distance, RelationshipDistance),
            ("warmth", self.warmth, RelationshipWarmth),
            ("patience", self.patience, RelationshipPatience),
            ("initiative", self.initiative, RelationshipInitiative),
            ("elaboration_effort", self.elaboration_effort, ElaborationEffort),
            ("teasing_style", self.teasing_style, TeasingStyle),
            ("evaluative_harshness", self.evaluative_harshness, EvaluativeHarshness),
            ("boundary_strictness", self.boundary_strictness, BoundaryStrictness),
            (
                "literary_imagery_valence",
                self.literary_imagery_valence,
                LiteraryImageryValence,
            ),
            (
                "negative_judgment_directness",
                self.negative_judgment_directness,
                NegativeJudgmentDirectness,
            ),
        )
        for field_name, value, expected_type in enum_fields:
            if not isinstance(value, expected_type):
                raise TypeError(f"{field_name} must be a {expected_type.__name__}.")
        if type(self.resonance_value) is not int:
            raise TypeError("resonance_value must be an integer.")
        if (
            resonance_tier_for(self.identity_type, self.resonance_value)
            is not self.canonical_tier
        ):
            raise ValueError("Descriptor canonical tier is inconsistent with trusted state.")


__all__ = (
    "BoundaryStrictness",
    "ElaborationEffort",
    "EvaluativeHarshness",
    "LiteraryImageryValence",
    "NegativeJudgmentDirectness",
    "RelationshipBehaviorBand",
    "RelationshipBehaviorDescriptor",
    "RelationshipDistance",
    "RelationshipInitiative",
    "RelationshipPatience",
    "RelationshipWarmth",
    "TeasingStyle",
)
