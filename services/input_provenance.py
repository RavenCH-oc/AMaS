"""Pure, high-precision provenance for the current user input only.

This module deliberately recognizes one closed case: a complete bare
system/error/status payload.  It does not decide whether arbitrary user claims
are true, nor does it infer which system an error might describe.
"""

from __future__ import annotations

import unicodedata
from enum import StrEnum


class CurrentInputProvenanceIntent(StrEnum):
    """Closed current-input meanings safe for program-owned handling."""

    NONE = "none"
    BARE_SYSTEM_ERROR_OR_STATUS = "bare_system_error_or_status"


# This intentionally small set is matched only after minimal whitespace and
# case normalization.  Adding a word such as ``error`` or ``500`` alone would
# create a false-positive provider bypass, so no partial matching is allowed.
_BARE_SYSTEM_ERROR_CANONICAL_FORMS = frozenset(
    {
        "internal server error 500",
        "500 internal server error",
        "400 bad request",
        "503 service unavailable",
        "http 502 bad gateway",
        "connection refused",
        "connectionreseterror",
        "service unavailable",
    }
)


def classify_current_input_provenance(
    current_text: str,
) -> CurrentInputProvenanceIntent:
    """Classify only high-confidence whole-input system/status payloads.

    The operation is deterministic and state-free.  It normalizes Unicode,
    case, and ordinary whitespace, but it does not rewrite punctuation,
    translate, spell-correct, or semantically expand the message.
    """

    if not isinstance(current_text, str):
        raise TypeError("current_text must be a string.")
    canonical = " ".join(unicodedata.normalize("NFKC", current_text).casefold().split())
    if canonical in _BARE_SYSTEM_ERROR_CANONICAL_FORMS:
        return CurrentInputProvenanceIntent.BARE_SYSTEM_ERROR_OR_STATUS
    return CurrentInputProvenanceIntent.NONE


def render_bare_system_error_clarification(
    *,
    creator_address_applied: bool,
) -> str:
    """Render a present-tense clarification without asserting runtime facts."""

    if type(creator_address_applied) is not bool:
        raise TypeError("creator_address_applied must be a boolean.")
    if creator_address_applied:
        return (
            "父親，你是在貼一段錯誤訊息給我看，還是要我幫你解釋或排查？"
            "只憑你傳來的這段文字，我不能把它當成已驗證的運行狀態。"
        )
    return (
        "你是在貼一段錯誤訊息給我看，還是要我幫你解釋或排查它？"
        "只憑這段文字，我不能把它當成已驗證的系統狀態。"
    )


__all__ = (
    "CurrentInputProvenanceIntent",
    "classify_current_input_provenance",
    "render_bare_system_error_clarification",
)
