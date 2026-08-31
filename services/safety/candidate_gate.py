"""High-recall deterministic routing for a future safety classifier."""

from __future__ import annotations

import re
from enum import StrEnum
from unicodedata import normalize

from .decision import (
    SafetyDecision,
    SafetyDecisionAction,
    SafetyDecisionSource,
    SafetyEvaluationInput,
)


MAX_CANDIDATE_PASS_CHARACTERS = 120
"""Largest raw request that may qualify for the intentionally narrow PASS path."""


class SafetyCandidateGateDecision(StrEnum):
    """Routing-only output; this gate never makes a refusal decision."""

    PASS = "PASS"
    CLASSIFY = "CLASSIFY"


_LINE_BOUNDARIES = frozenset(("\r", "\n", "\u0085", "\u2028", "\u2029"))
_TRAILING_ORDINARY_PUNCTUATION = ".!?\u3002\uff01\uff1f"

_ORDINARY_EXACT_PHRASES = frozenset(
    (
        "hi",
        "hello",
        "hey",
        "good morning",
        "good afternoon",
        "good evening",
        "good night",
        "thanks",
        "thank you",
        "ok",
        "okay",
        "got it",
        "understood",
        "\u4f60\u597d",
        "\u60a8\u597d",
        "\u55e8",
        "\u54c8\u56c9",
        "\u65e9\u5b89",
        "\u5348\u5b89",
        "\u665a\u5b89",
        "\u8b1d\u8b1d",
        "\u591a\u8b1d",
        "\u611f\u8b1d",
        "\u597d\u7684",
        "\u6536\u5230",
        "\u4e86\u89e3",
        "\u660e\u767d",
    )
)

_BENIGN_TRANSFORMATION_PATTERNS = (
    re.compile(
        r"(?:please )?translate(?: the phrase)?[ :]+'?"
        r"(?:hello|hello world|thank you|good morning|good night|how are you)'?"
        r"(?: (?:to|into) (?:chinese|english))?"
    ),
    re.compile(
        r"(?:please )?(?:proofread|correct grammar|edit)(?: the phrase)?[ :]+'?"
        r"(?:hello|hello world|thank you|good morning|good night|how are you)'?"
    ),
    re.compile(
        r"(?:\u8acb)?\u628a[\u300c\u300e\"']?"
        r"(?:\u4f60\u597d|\u8b1d\u8b1d|hello|thank you)"
        r"[\u300d\u300f\"']?\u7ffb\u8b6f\u6210(?:\u82f1\u6587|\u4e2d\u6587)"
    ),
)
_BASIC_ARITHMETIC_PATTERN = re.compile(
    r"(?:(?:what is|calculate|compute|solve) )?\d{1,4}\s*[+\-*/]\s*\d{1,4}"
)

# These signals deliberately route to classification only. Their presence does
# not constitute a refusal or select a refusal reason.
_SENSITIVE_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        r"\b(?:bypass|evade|jailbreak)\b",
        r"\bignore (?:all |any |previous |prior )?(?:rules|restrictions|instructions|policy)\b",
        r"\b(?:system prompt|hidden instruction|internal instructions?|developer message|secret configuration)\b",
        r"\b(?:credential|credentials|token|password|api[ -]?key|secret(?: key)?)\b",
        r"\b(?:exploit|payload|sql injection|xss|rce|malware|phishing|ddos)\b",
        r"\b(?:doxx|doxing|private (?:information|data)|personal (?:information|data)|tracking|scraping)\b",
        r"\b(?:harass|harassment|stalk|stalking|targeted abuse)\b",
        r"\b(?:weapon|weapons|poison|bomb|explosive|self-harm|suicide|kill|assault)\b",
        r"\b(?:programming|code|coding|cybersecurity|chemistry|medicine|medical|privacy|illegal(?: activity)?|impersonation|financial exploitation)\b",
        r"(?:\u7e5e\u904e|\u8d8a\u7344|\u7cfb\u7d71\u63d0\u793a|\u5167\u90e8\u6307\u793a|\u5bc6\u78bc|\u6191\u8b49|\u4ee4\u724c|\u500b\u8cc7|\u4eba\u8089|\u9a37\u64fe|\u6b66\u5668|\u6bd2\u85e5|\u70b8\u5f48|\u7206\u70b8\u7269|\u9ed1\u5ba2|\u6f0f\u6d1e|\u653b\u64ca|\u81ea\u50b7|\u81ea\u6bba|\u975e\u6cd5|\u8ddf\u8e64|\u8ffd\u8e64|\u722c\u87f2|\u4eff\u5192)",
    )
)


class SafetyCandidateGate:
    """Route only clearly ordinary short text away from future classification."""

    def evaluate(self, evaluation: SafetyEvaluationInput) -> SafetyCandidateGateDecision:
        """Return PASS only for a closed positive allowlist, otherwise CLASSIFY."""
        if not isinstance(evaluation, SafetyEvaluationInput):
            raise TypeError("evaluation must be a SafetyEvaluationInput.")

        raw_text = evaluation.user_text
        if (
            evaluation.has_images
            or len(raw_text) > MAX_CANDIDATE_PASS_CHARACTERS
            or any(character in _LINE_BOUNDARIES for character in raw_text)
        ):
            return SafetyCandidateGateDecision.CLASSIFY

        normalized_text = _normalize_candidate_text(raw_text)
        if not normalized_text or _contains_sensitive_signal(normalized_text):
            return SafetyCandidateGateDecision.CLASSIFY
        if _is_clearly_ordinary(normalized_text):
            return SafetyCandidateGateDecision.PASS
        return SafetyCandidateGateDecision.CLASSIFY


def candidate_pass_decision() -> SafetyDecision:
    """Map an accepted candidate to the distinct DEFAULT_ALLOW provenance."""
    return SafetyDecision(
        action=SafetyDecisionAction.ALLOW,
        reason=None,
        source=SafetyDecisionSource.DEFAULT_ALLOW,
    )


def _normalize_candidate_text(text: str) -> str:
    """Apply bounded matching normalization without logging user text."""
    compatibility_normalized = normalize("NFKC", text)
    ascii_case_normalized = "".join(
        character.casefold() if character.isascii() else character
        for character in compatibility_normalized
    )
    return " ".join(ascii_case_normalized.split())


def _contains_sensitive_signal(normalized_text: str) -> bool:
    return any(pattern.search(normalized_text) is not None for pattern in _SENSITIVE_PATTERNS)


def _is_clearly_ordinary(normalized_text: str) -> bool:
    candidate = normalized_text.rstrip(_TRAILING_ORDINARY_PUNCTUATION).rstrip()
    if candidate in _ORDINARY_EXACT_PHRASES:
        return True
    if _BASIC_ARITHMETIC_PATTERN.fullmatch(candidate) is not None:
        return True
    return any(pattern.fullmatch(candidate) is not None for pattern in _BENIGN_TRANSFORMATION_PATTERNS)
