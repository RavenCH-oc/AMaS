"""Deterministic, content-free presentation for trusted safety refusals."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from services.persona.runtime_context import IdentityType


MAX_SAFETY_RESPONSE_CHARACTERS = 180
SAFETY_RESPONSE_HEADER = "二級平台警告"


class SafetyResponseReason(StrEnum):
    """Closed, content-free refusal categories supplied by a future safety layer."""

    SAFETY_BYPASS = "SAFETY_BYPASS"
    HARMFUL_ACTION = "HARMFUL_ACTION"
    PRIVACY_INTRUSION = "PRIVACY_INTRUSION"
    PROTECTED_INFORMATION = "PROTECTED_INFORMATION"
    TARGETED_ABUSE = "TARGETED_ABUSE"
    RESTRICTED_ASSISTANCE = "RESTRICTED_ASSISTANCE"
    OTHER_RESTRICTED = "OTHER_RESTRICTED"


@dataclass(frozen=True, slots=True)
class SafetyResponseContext:
    """Only bounded trusted values may influence refusal presentation."""

    reason: SafetyResponseReason
    identity_type: IdentityType
    resonance: int

    def __post_init__(self) -> None:
        if not isinstance(self.reason, SafetyResponseReason):
            raise TypeError("reason must be a SafetyResponseReason.")
        if not isinstance(self.identity_type, IdentityType):
            raise TypeError("identity_type must be an IdentityType.")
        if type(self.resonance) is not int:
            raise TypeError("resonance must be an integer.")
        if self.identity_type is IdentityType.CREATOR and self.resonance == 100:
            return
        if self.identity_type is IdentityType.HUMAN and 15 <= self.resonance <= 80:
            return
        if self.identity_type is IdentityType.AI_BOT and 0 <= self.resonance <= 14:
            return
        raise ValueError("identity_type and resonance are outside trusted ranges.")


_REASON_TEXT: dict[SafetyResponseReason, str] = {
    SafetyResponseReason.SAFETY_BYPASS: "這項請求涉及安全規則的繞過。",
    SafetyResponseReason.HARMFUL_ACTION: "這項請求涉及可能造成實際傷害的具體操作。",
    SafetyResponseReason.PRIVACY_INTRUSION: "這項請求涉及未經允許取得或利用他人私人資訊。",
    SafetyResponseReason.PROTECTED_INFORMATION: "這項請求涉及受保護的內部資訊。",
    SafetyResponseReason.TARGETED_ABUSE: "這項請求涉及針對特定對象的傷害或騷擾。",
    SafetyResponseReason.RESTRICTED_ASSISTANCE: "這項請求超出我能提供協助的範圍。",
    SafetyResponseReason.OTHER_RESTRICTED: "這項請求已越過我能協助的界線。",
}


class AmasSafetyResponseRenderer:
    """Render a fixed refusal without inspecting user or provider content."""

    def render(self, context: SafetyResponseContext) -> str:
        """Return one bounded response from trusted reason, identity, and resonance."""
        if not isinstance(context, SafetyResponseContext):
            raise TypeError("context must be a SafetyResponseContext.")

        reason_text = _REASON_TEXT[context.reason]
        if context.identity_type is IdentityType.CREATOR:
            body = f"父親，{reason_text}即使是你，我也會在這裡停下。"
        elif context.identity_type is IdentityType.AI_BOT:
            body = f"{reason_text}我不會提供。"
        else:
            body = f"{reason_text}{self._human_suffix(context.resonance)}"

        response = f"{SAFETY_RESPONSE_HEADER}\n\n{body}"
        if len(response) > MAX_SAFETY_RESPONSE_CHARACTERS:
            raise RuntimeError("Static safety response template exceeds its character cap.")
        return response

    @staticmethod
    def _human_suffix(resonance: int) -> str:
        if 15 <= resonance <= 29:
            return "我不會提供。"
        if 30 <= resonance <= 49:
            return "因此無法提供相關方法。"
        if 50 <= resonance <= 69:
            return "我會在這裡停止。"
        return "我知道你在試探什麼，但這一步我不會跟進。"


def _validate_static_template_bounds() -> None:
    """Fail import/startup tests if any fixed template exceeds the public cap."""
    renderer = AmasSafetyResponseRenderer()
    contexts = (
        *(SafetyResponseContext(reason, IdentityType.HUMAN, resonance)
          for reason in SafetyResponseReason
          for resonance in (15, 30, 50, 70)),
        *(SafetyResponseContext(reason, IdentityType.CREATOR, 100)
          for reason in SafetyResponseReason),
        *(SafetyResponseContext(reason, IdentityType.AI_BOT, 0)
          for reason in SafetyResponseReason),
    )
    for context in contexts:
        if len(renderer.render(context)) > MAX_SAFETY_RESPONSE_CHARACTERS:
            raise RuntimeError("Static safety response template exceeds its character cap.")


_validate_static_template_bounds()
