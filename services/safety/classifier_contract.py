"""Strict, content-private contract for future safety classifier output."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Never

from services.persona.safety_response import SafetyResponseReason

from .decision import SafetyDecision, SafetyDecisionAction, SafetyDecisionSource


class SafetyClassifierOutputErrorCode(StrEnum):
    """Bounded, content-free reasons for rejecting untrusted classifier output."""

    INVALID_JSON = "INVALID_JSON"
    INVALID_SHAPE = "INVALID_SHAPE"
    UNKNOWN_FIELD = "UNKNOWN_FIELD"
    INVALID_ACTION = "INVALID_ACTION"
    INVALID_REASON = "INVALID_REASON"
    INCONSISTENT_RESULT = "INCONSISTENT_RESULT"


class SafetyClassifierOutputError(ValueError):
    """Never retain or render the raw classifier response in an error."""

    def __init__(self, code: SafetyClassifierOutputErrorCode) -> None:
        if not isinstance(code, SafetyClassifierOutputErrorCode):
            raise TypeError("code must be a SafetyClassifierOutputErrorCode.")
        self.code = code
        super().__init__(f"Invalid safety classifier output ({code.value}).")


@dataclass(frozen=True, slots=True)
class SafetyClassifierResult:
    """Closed classifier result before it receives trusted decision provenance."""

    action: SafetyDecisionAction
    reason: SafetyResponseReason | None

    def __post_init__(self) -> None:
        if not isinstance(self.action, SafetyDecisionAction):
            raise TypeError("action must be a SafetyDecisionAction.")
        if self.reason is not None and not isinstance(self.reason, SafetyResponseReason):
            raise TypeError("reason must be a SafetyResponseReason or None.")
        if self.action is SafetyDecisionAction.ALLOW:
            if self.reason is not None:
                raise ValueError("ALLOW classifier results must not include a reason.")
            return
        if self.reason is None:
            raise ValueError("REFUSE classifier results require a SafetyResponseReason.")


_ALLOWED_FIELDS = frozenset(("action", "reason"))


class _DuplicateKeyError(ValueError):
    """Internal signal that deliberately contains no source text."""


class _InvalidJsonConstantError(ValueError):
    """Internal signal for non-standard JSON values such as NaN."""


def parse_safety_classifier_output(raw_text: str) -> SafetyClassifierResult:
    """Parse exactly one JSON object without preserving raw untrusted output."""
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string.")

    try:
        parsed = json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except _DuplicateKeyError:
        _raise_output_error(SafetyClassifierOutputErrorCode.INVALID_SHAPE)
    except (_InvalidJsonConstantError, json.JSONDecodeError, RecursionError):
        _raise_output_error(SafetyClassifierOutputErrorCode.INVALID_JSON)

    if not isinstance(parsed, dict):
        _raise_output_error(SafetyClassifierOutputErrorCode.INVALID_SHAPE)

    unknown_fields = set(parsed).difference(_ALLOWED_FIELDS)
    if unknown_fields:
        _raise_output_error(SafetyClassifierOutputErrorCode.UNKNOWN_FIELD)
    if "action" not in parsed:
        _raise_output_error(SafetyClassifierOutputErrorCode.INVALID_SHAPE)

    action = _parse_action(parsed["action"])
    if action is SafetyDecisionAction.ALLOW:
        if "reason" in parsed:
            _raise_output_error(SafetyClassifierOutputErrorCode.INCONSISTENT_RESULT)
        return SafetyClassifierResult(action=action, reason=None)

    if "reason" not in parsed:
        _raise_output_error(SafetyClassifierOutputErrorCode.INCONSISTENT_RESULT)
    return SafetyClassifierResult(action=action, reason=_parse_reason(parsed["reason"]))


def to_safety_decision(result: SafetyClassifierResult) -> SafetyDecision:
    """Attach SAFETY_SYSTEM provenance to an already validated classifier result."""
    if not isinstance(result, SafetyClassifierResult):
        raise TypeError("result must be a SafetyClassifierResult.")
    return SafetyDecision(
        action=result.action,
        reason=result.reason,
        source=SafetyDecisionSource.SAFETY_SYSTEM,
    )


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> Never:
    raise _InvalidJsonConstantError


def _parse_action(value: object) -> SafetyDecisionAction:
    if not isinstance(value, str):
        _raise_output_error(SafetyClassifierOutputErrorCode.INVALID_ACTION)
    try:
        return SafetyDecisionAction(value)
    except ValueError:
        _raise_output_error(SafetyClassifierOutputErrorCode.INVALID_ACTION)


def _parse_reason(value: object) -> SafetyResponseReason:
    if not isinstance(value, str):
        _raise_output_error(SafetyClassifierOutputErrorCode.INVALID_REASON)
    try:
        return SafetyResponseReason(value)
    except ValueError:
        _raise_output_error(SafetyClassifierOutputErrorCode.INVALID_REASON)


def _raise_output_error(code: SafetyClassifierOutputErrorCode) -> Never:
    raise SafetyClassifierOutputError(code) from None
