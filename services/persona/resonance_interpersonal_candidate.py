"""Deterministic high-recall gate for interpersonal semantic evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import unicodedata

from services.message_trigger import ContextTriggerMode, MessageTrigger
from services.persona.resonance_interpersonal_models import (
    INTERPERSONAL_CURRENT_MESSAGE_MAX_CHARS,
)
from services.persona.resonance_models import validate_discord_decimal_id


class InterpersonalCandidateReason(StrEnum):
    """Content-free gate reasons with no semantic label or policy authority."""

    TARGETED_HOSTILE_MARKER = "TARGETED_HOSTILE_MARKER"
    TARGETED_CONFRONTATION = "TARGETED_CONFRONTATION"
    TARGETED_PROFANITY = "TARGETED_PROFANITY"
    NO_TARGET_HINT = "NO_TARGET_HINT"
    NO_EVALUATION_MARKER = "NO_EVALUATION_MARKER"


@dataclass(frozen=True, slots=True)
class InterpersonalCandidateInput:
    """Trusted targeting hints plus the current untrusted user message."""

    current_user_message: str
    current_source_message_id: str | None = None
    direct_amas_reference: bool = False
    reply_to_amas: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.current_user_message, str):
            raise TypeError("current_user_message must be a string.")
        if not self.current_user_message.strip():
            raise ValueError("current_user_message must be non-blank.")
        if len(self.current_user_message) > INTERPERSONAL_CURRENT_MESSAGE_MAX_CHARS:
            raise ValueError("current_user_message exceeds its character limit.")
        if self.current_source_message_id is not None:
            validate_discord_decimal_id(
                self.current_source_message_id,
                field_name="current_source_message_id",
            )
        if type(self.direct_amas_reference) is not bool:
            raise TypeError("direct_amas_reference must be a boolean.")
        if type(self.reply_to_amas) is not bool:
            raise TypeError("reply_to_amas must be a boolean.")


@dataclass(frozen=True, slots=True)
class InterpersonalCandidateResult:
    """Bounded candidate metadata with no semantic decision or policy magnitude."""

    candidate: bool
    reason: InterpersonalCandidateReason
    direct_amas_reference: bool
    reply_to_amas: bool
    source_message_id: str | None

    def __post_init__(self) -> None:
        if type(self.candidate) is not bool:
            raise TypeError("candidate must be a boolean.")
        if not isinstance(self.reason, InterpersonalCandidateReason):
            raise TypeError("reason must be an InterpersonalCandidateReason.")
        if type(self.direct_amas_reference) is not bool:
            raise TypeError("direct_amas_reference must be a boolean.")
        if type(self.reply_to_amas) is not bool:
            raise TypeError("reply_to_amas must be a boolean.")
        candidate_reasons = {
            InterpersonalCandidateReason.TARGETED_HOSTILE_MARKER,
            InterpersonalCandidateReason.TARGETED_CONFRONTATION,
            InterpersonalCandidateReason.TARGETED_PROFANITY,
        }
        if self.candidate != (self.reason in candidate_reasons):
            raise ValueError("Candidate status and reason are inconsistent.")
        if self.source_message_id is not None:
            validate_discord_decimal_id(
                self.source_message_id, field_name="source_message_id"
            )


class InterpersonalCandidateDetector:
    """Admit only targeted messages with a coarse evaluation-worthy marker."""

    _HOSTILE_MARKERS = (
        "智障",
        "白痴",
        "廢物",
        "废物",
        "無能",
        "无能",
        "垃圾",
        "蠢貨",
        "蠢货",
        "笨蛋",
        "去死",
        "殺了你",
        "杀了你",
        "弄死你",
        "idiot",
        "moron",
        "stupid",
        "useless",
        "dumb",
        "worthless",
        "fuck you",
        "kill you",
    )
    _CONFRONTATION_MARKERS = (
        "到底會不會",
        "到底会不会",
        "你會不會",
        "你会不会",
        "是不是講錯",
        "是不是讲错",
        "你在亂講",
        "你在乱讲",
        "連這個都不會",
        "连这个都不会",
        "閉嘴",
        "闭嘴",
        "滾開",
        "滚开",
        "shut up",
    )
    _PROFANITY_MARKERS = (
        "幹",
        "干你",
        "操",
        "靠北",
        "fuck",
        "fucking",
        "shit",
    )

    def __init__(self, amas_names: tuple[str, ...]) -> None:
        if not isinstance(amas_names, tuple) or not amas_names:
            raise ValueError("amas_names must be a non-empty configured tuple.")
        if not all(isinstance(name, str) and name.strip() for name in amas_names):
            raise ValueError("amas_names must contain only non-blank strings.")
        if len({name.casefold() for name in amas_names}) != len(amas_names):
            raise ValueError("amas_names must be unique under casefold.")
        self._name_trigger = MessageTrigger(
            amas_names,
            ContextTriggerMode.CONTAINS,
            case_sensitive=False,
        )

    @property
    def amas_names(self) -> tuple[str, ...]:
        """Return the injected canonical-name/nickname authority unchanged."""
        return self._name_trigger.names

    def detect(self, candidate_input: InterpersonalCandidateInput) -> InterpersonalCandidateResult:
        if not isinstance(candidate_input, InterpersonalCandidateInput):
            raise TypeError("candidate_input must be an InterpersonalCandidateInput.")
        direct_reference = (
            candidate_input.direct_amas_reference
            or self._name_trigger.match(candidate_input.current_user_message) is not None
        )
        if not direct_reference and not candidate_input.reply_to_amas:
            return self._result(
                candidate_input,
                candidate=False,
                reason=InterpersonalCandidateReason.NO_TARGET_HINT,
                direct_reference=direct_reference,
            )
        normalized = unicodedata.normalize(
            "NFKC", candidate_input.current_user_message
        ).casefold()
        for markers, reason in (
            (self._HOSTILE_MARKERS, InterpersonalCandidateReason.TARGETED_HOSTILE_MARKER),
            (self._CONFRONTATION_MARKERS, InterpersonalCandidateReason.TARGETED_CONFRONTATION),
            (self._PROFANITY_MARKERS, InterpersonalCandidateReason.TARGETED_PROFANITY),
        ):
            if any(marker in normalized for marker in markers):
                return self._result(
                    candidate_input,
                    candidate=True,
                    reason=reason,
                    direct_reference=direct_reference,
                )
        return self._result(
            candidate_input,
            candidate=False,
            reason=InterpersonalCandidateReason.NO_EVALUATION_MARKER,
            direct_reference=direct_reference,
        )

    @staticmethod
    def _result(
        candidate_input: InterpersonalCandidateInput,
        *,
        candidate: bool,
        reason: InterpersonalCandidateReason,
        direct_reference: bool,
    ) -> InterpersonalCandidateResult:
        return InterpersonalCandidateResult(
            candidate=candidate,
            reason=reason,
            direct_amas_reference=direct_reference,
            reply_to_amas=candidate_input.reply_to_amas,
            source_message_id=candidate_input.current_source_message_id,
        )
