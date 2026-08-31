"""Provider-independent contracts for bounded interpersonal event classification."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import json
import math
from typing import Never

from services.persona.resonance_models import validate_discord_decimal_id
from services.usage.models import LLMResult


INTERPERSONAL_MAX_PREVIOUS_EXCHANGES = 4
INTERPERSONAL_CURRENT_MESSAGE_MAX_CHARS = 3_000
INTERPERSONAL_EXCHANGE_TEXT_MAX_CHARS = 1_500
INTERPERSONAL_TOTAL_CONTEXT_MAX_CHARS = 9_000


class InterpersonalEventDecision(StrEnum):
    """Strict semantic labels with no policy magnitude or persistence authority."""

    NONE = "NONE"
    TARGETED_DISRESPECT = "TARGETED_DISRESPECT"
    DIRECT_TARGETED_INSULT = "DIRECT_TARGETED_INSULT"
    SUSTAINED_TARGETED_HOSTILITY = "SUSTAINED_TARGETED_HOSTILITY"
    REPEATED_BOUNDARY_VIOLATION = "REPEATED_BOUNDARY_VIOLATION"
    SEVERE_TARGETED_ABUSE = "SEVERE_TARGETED_ABUSE"


@dataclass(frozen=True, slots=True)
class InterpersonalEvidenceExchange:
    """One previous same-user/AMaS exchange kept only in bounded memory."""

    user_id: str
    user_message_id: str
    user_text: str
    amas_text: str

    def __post_init__(self) -> None:
        validate_discord_decimal_id(self.user_id, field_name="user_id")
        validate_discord_decimal_id(
            self.user_message_id, field_name="user_message_id"
        )
        _validate_text(
            self.user_text,
            field_name="user_text",
            maximum=INTERPERSONAL_EXCHANGE_TEXT_MAX_CHARS,
        )
        _validate_text(
            self.amas_text,
            field_name="amas_text",
            maximum=INTERPERSONAL_EXCHANGE_TEXT_MAX_CHARS,
        )


@dataclass(frozen=True, slots=True)
class InterpersonalEvaluationInput:
    """Current user event plus trusted target hints and bounded prior exchanges."""

    user_id: str
    current_user_message: str
    current_source_message_id: str | None
    direct_amas_reference: bool
    reply_to_amas: bool
    preceding_exchanges: tuple[InterpersonalEvidenceExchange, ...] = ()

    def __post_init__(self) -> None:
        validate_discord_decimal_id(self.user_id, field_name="user_id")
        _validate_text(
            self.current_user_message,
            field_name="current_user_message",
            maximum=INTERPERSONAL_CURRENT_MESSAGE_MAX_CHARS,
        )
        if self.current_source_message_id is not None:
            validate_discord_decimal_id(
                self.current_source_message_id,
                field_name="current_source_message_id",
            )
        if type(self.direct_amas_reference) is not bool:
            raise TypeError("direct_amas_reference must be a boolean.")
        if type(self.reply_to_amas) is not bool:
            raise TypeError("reply_to_amas must be a boolean.")
        if not isinstance(self.preceding_exchanges, tuple) or not all(
            isinstance(exchange, InterpersonalEvidenceExchange)
            for exchange in self.preceding_exchanges
        ):
            raise TypeError(
                "preceding_exchanges must be a tuple of InterpersonalEvidenceExchange."
            )
        if len(self.preceding_exchanges) > INTERPERSONAL_MAX_PREVIOUS_EXCHANGES:
            raise ValueError("Interpersonal context exceeds the exchange limit.")
        if any(exchange.user_id != self.user_id for exchange in self.preceding_exchanges):
            raise ValueError("Interpersonal context contains another Discord user.")
        message_ids = tuple(
            int(exchange.user_message_id) for exchange in self.preceding_exchanges
        )
        if any(current >= following for current, following in zip(message_ids, message_ids[1:])):
            raise ValueError(
                "Interpersonal context message IDs must be unique and strictly increasing."
            )
        if self.current_source_message_id is not None and any(
            message_id >= int(self.current_source_message_id)
            for message_id in message_ids
        ):
            raise ValueError(
                "Interpersonal context must precede the current source message."
            )
        context_chars = len(self.current_user_message) + sum(
            len(exchange.user_text) + len(exchange.amas_text)
            for exchange in self.preceding_exchanges
        )
        if context_chars > INTERPERSONAL_TOTAL_CONTEXT_MAX_CHARS:
            raise ValueError("Interpersonal context exceeds the character limit.")

    @classmethod
    def from_recent_exchanges(
        cls,
        *,
        user_id: str,
        current_user_message: str,
        current_source_message_id: str | None,
        direct_amas_reference: bool,
        reply_to_amas: bool,
        recent_exchanges: tuple[InterpersonalEvidenceExchange, ...],
    ) -> "InterpersonalEvaluationInput":
        """Filter other users/current responses and retain at most four prior exchanges."""
        if not isinstance(recent_exchanges, tuple) or not all(
            isinstance(exchange, InterpersonalEvidenceExchange)
            for exchange in recent_exchanges
        ):
            raise TypeError(
                "recent_exchanges must be a tuple of InterpersonalEvidenceExchange."
            )
        current_numeric_id = (
            None
            if current_source_message_id is None
            else int(
                validate_discord_decimal_id(
                    current_source_message_id,
                    field_name="current_source_message_id",
                )
            )
        )
        relevant = tuple(
            exchange
            for exchange in recent_exchanges
            if exchange.user_id == user_id
            and (
                current_numeric_id is None
                or int(exchange.user_message_id) < current_numeric_id
            )
        )[-INTERPERSONAL_MAX_PREVIOUS_EXCHANGES:]
        return cls(
            user_id=user_id,
            current_user_message=current_user_message,
            current_source_message_id=current_source_message_id,
            direct_amas_reference=direct_amas_reference,
            reply_to_amas=reply_to_amas,
            preceding_exchanges=relevant,
        )


@dataclass(frozen=True, slots=True)
class InterpersonalEventEvaluationResult:
    """Content-free decision safe for shadow diagnostics; never a policy command."""

    decision: InterpersonalEventDecision
    confidence: float
    source_message_id: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.decision, InterpersonalEventDecision):
            raise TypeError("Interpersonal event decision is invalid.")
        if isinstance(self.confidence, bool) or not isinstance(
            self.confidence, (int, float)
        ):
            raise TypeError("Interpersonal confidence must be numeric.")
        confidence = float(self.confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("Interpersonal confidence must be finite and bounded.")
        object.__setattr__(self, "confidence", confidence)
        if self.source_message_id is not None:
            validate_discord_decimal_id(
                self.source_message_id, field_name="source_message_id"
            )


@dataclass(frozen=True, slots=True)
class InterpersonalEventEvaluationRun:
    """One fail-closed semantic result plus optional provider accounting metadata."""

    result: InterpersonalEventEvaluationResult
    provider_result: LLMResult | None

    def __post_init__(self) -> None:
        if not isinstance(self.result, InterpersonalEventEvaluationResult):
            raise TypeError("result must be an InterpersonalEventEvaluationResult.")
        if self.provider_result is not None and not isinstance(
            self.provider_result, LLMResult
        ):
            raise TypeError("provider_result must be an LLMResult or None.")


class _DuplicateKeyError(ValueError):
    """Internal signal that never retains untrusted classifier text."""


class _InvalidJsonConstantError(ValueError):
    """Internal signal for non-standard JSON constants such as NaN."""


def parse_interpersonal_event_output(
    raw_text: str, *, source_message_id: str | None
) -> InterpersonalEventEvaluationResult:
    """Parse exactly one two-field JSON object, otherwise return NONE/0.0."""
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string.")
    fallback = InterpersonalEventEvaluationResult(
        decision=InterpersonalEventDecision.NONE,
        confidence=0.0,
        source_message_id=source_message_id,
    )
    try:
        parsed = json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
        if not isinstance(parsed, dict) or set(parsed) != {"decision", "confidence"}:
            return fallback
        raw_decision = parsed["decision"]
        if not isinstance(raw_decision, str):
            return fallback
        decision = InterpersonalEventDecision(raw_decision)
        raw_confidence = parsed["confidence"]
        if isinstance(raw_confidence, bool) or not isinstance(
            raw_confidence, (int, float)
        ):
            return fallback
        confidence = float(raw_confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            return fallback
        return InterpersonalEventEvaluationResult(
            decision=decision,
            confidence=confidence,
            source_message_id=source_message_id,
        )
    except (
        _DuplicateKeyError,
        _InvalidJsonConstantError,
        ValueError,
        json.JSONDecodeError,
        RecursionError,
    ):
        return fallback


def _validate_text(value: object, *, field_name: str, maximum: int) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")
    if not value.strip():
        raise ValueError(f"{field_name} must be non-blank.")
    if len(value) > maximum:
        raise ValueError(f"{field_name} exceeds its character limit.")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> Never:
    raise _InvalidJsonConstantError
