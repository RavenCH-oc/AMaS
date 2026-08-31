"""Deterministic lyric-fragment detection and evidence matching.

The helpers deliberately preserve the user's wording.  They never identify a
song from model knowledge or relax a phrase into unrelated keyword search.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


_SOURCE_QUESTIONS = (
    "哪首歌",
    "哪一首歌",
    "什麼歌",
    "出自哪首歌",
    "出自哪一首歌",
    "是哪首歌的歌詞",
    "這句歌詞是哪首歌",
    "歌詞出處",
    "誰唱的",
    "song lyric",
    "what song",
    "lyrics from",
)
_QUOTED = re.compile(r"[\"\u201c\u201d\u300c\u300d](.+?)[\"\u201c\u201d\u300c\u300d]")
_LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z0-9'\u2019-]*")
_LATIN_FRAGMENT = re.compile(
    r"(?:[A-Za-z][A-Za-z0-9'\u2019-]*\s+){3,}[A-Za-z][A-Za-z0-9'\u2019-]*"
)
_CONTRACTIONS = {
    "you'll": ("you", "will"),
    "i'll": ("i", "will"),
    "we'll": ("we", "will"),
    "they'll": ("they", "will"),
    "he'll": ("he", "will"),
    "she'll": ("she", "will"),
    "it's": ("it", "is"),
    "don't": ("do", "not"),
    "can't": ("can", "not"),
    "won't": ("will", "not"),
}


@dataclass(frozen=True, slots=True)
class LyricIdentification:
    """A bounded, original user phrase suitable for exact lookup."""

    original_phrase: str
    normalized_phrase: str
    quoted_phrase_present: bool

    @property
    def token_count(self) -> int:
        return len(_tokens(self.normalized_phrase))


@dataclass(frozen=True, slots=True)
class LyricPhraseMatch:
    """Programmatic proof strength for one returned search result."""

    match_type: str
    matched: bool


@dataclass(frozen=True, slots=True)
class LyricQuerySerializationDiagnostic:
    """Content-free validation of a provider-ready lyric query."""

    character_count: int
    token_count: int
    quote_pair_count: int
    contains_instruction_text: bool
    double_escape_detected: bool
    url_encoded_before_provider: bool
    valid: bool


def diagnose_lyric_query_serialization(query: str) -> LyricQuerySerializationDiagnostic:
    """Validate planner output before it reaches either HTTP provider.

    The query remains an ordinary Unicode string; HTTP clients are responsible
    for the single URL encoding pass when constructing their request.
    """
    quote_pair_count = query.count('"') // 2
    instruction_markers = ("ami", "幫我找", "哪一首歌", "哪首歌", "這個歌詞")
    folded = query.casefold()
    contains_instruction = bool(re.search(r"\bami\b", folded)) or any(
        marker in folded for marker in instruction_markers[1:]
    )
    double_escape = "\\\\\"" in query or "\\u0022" in query.casefold()
    pre_encoded = bool(re.search(r"%(?:22|25|20)", query, re.IGNORECASE))
    tokens = _tokens(query)
    valid = (
        bool(query.strip())
        and quote_pair_count == 1
        and not contains_instruction
        and not double_escape
        and not pre_encoded
        and len(tokens) >= 4
    )
    return LyricQuerySerializationDiagnostic(
        character_count=len(query),
        token_count=len(tokens),
        quote_pair_count=quote_pair_count,
        contains_instruction_text=contains_instruction,
        double_escape_detected=double_escape,
        url_encoded_before_provider=pre_encoded,
        valid=valid,
    )


def detect_lyric_identification(text: str) -> LyricIdentification | None:
    """Detect lyric-source questions without an explicit-search verb.

    This accepts Chinese and English mixed invocations, straight/curly quotes,
    and no-space wording such as ``找\"...\"這個歌詞出自哪一首歌``.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    normalized_input = unicodedata.normalize("NFKC", text)
    folded = normalized_input.casefold()
    source_question_present = any(question in folded for question in _SOURCE_QUESTIONS)

    for match in _QUOTED.finditer(normalized_input):
        candidate = _clean_phrase(match.group(1))
        quote_is_prefixed_by_lyrics = "lyrics" in folded[
            max(0, match.start() - 16):match.start()
        ]
        if _is_lyric_like(candidate) and (
            source_question_present or quote_is_prefixed_by_lyrics
        ):
            surface = normalize_query_phrase(candidate)
            return LyricIdentification(surface, normalize_phrase(surface), True)

    if not source_question_present:
        return None

    # For natural invocations such as ``AMI, you will ... 是哪首歌的歌詞``,
    # retain the literal contiguous Latin phrase before the question.
    question_positions = [folded.find(question) for question in _SOURCE_QUESTIONS]
    question_positions = [position for position in question_positions if position >= 0]
    prefix = normalized_input[: min(question_positions)] if question_positions else normalized_input
    fragments = list(_LATIN_FRAGMENT.finditer(prefix))
    if not fragments:
        return None
    candidate = _clean_phrase(fragments[-1].group(0))
    if not _is_lyric_like(candidate):
        return None
    surface = normalize_query_phrase(candidate)
    return LyricIdentification(surface, normalize_phrase(surface), False)


def normalize_query_phrase(value: str) -> str:
    """Normalize presentation characters only before quoting a phrase."""
    normalized = unicodedata.normalize("NFKC", value).replace("\u2019", "'")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return re.sub(r"([,;:!?])\1+", r"\1", normalized)


def normalize_phrase(value: str) -> str:
    """Normalize formatting only; never rewrite lyric words or order."""
    normalized = unicodedata.normalize("NFKC", value).replace("\u2019", "'")
    normalized = re.sub(r"[\u201c\u201d\u300c\u300d]", "", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip().casefold()
    return re.sub(r"[\t\r\n]+", " ", normalized)


def build_exact_queries(identification: LyricIdentification) -> tuple[str, str]:
    """Return two literal-first queries, preserving the original wording."""
    phrase = identification.original_phrase
    return (f'"{phrase}"', f'"{phrase}" lyrics')


def build_relaxed_query(identification: LyricIdentification) -> str | None:
    """Return one distinctive contiguous fragment after exact evidence fails."""
    words = _tokens(identification.original_phrase)
    if len(words) < 4:
        return None
    # Keep a meaningful continuous span. Six words is still bounded but avoids
    # reducing a distinctive phrase to a generic final four or five words.
    fragment = " ".join(words[-min(6, len(words)):])
    return f'"{fragment}" lyrics'


def match_lyric_phrase(identification: LyricIdentification, *texts: str) -> LyricPhraseMatch:
    """Classify evidence without treating shared keyword fragments as identity."""
    target_exact = _tokens(identification.normalized_phrase)
    target_near = _expanded_tokens(target_exact)
    best = "no_match"
    for text in texts:
        values = _tokens(normalize_phrase(text))
        if _contains_sequence(values, target_exact):
            return LyricPhraseMatch("exact_phrase", True)
        if _contains_sequence(_expanded_tokens(values), target_near):
            best = "ordered_near_exact"
            continue
        common_run = _longest_common_run(values, target_exact)
        if common_run >= max(4, len(target_exact) - 2):
            best = "distinctive_fragment"
        elif common_run >= 2 and best == "no_match":
            best = "keyword_only"
    return LyricPhraseMatch(best, best in {"exact_phrase", "ordered_near_exact"})


def _is_lyric_like(value: str) -> bool:
    return len(_tokens(value)) >= 4


def _clean_phrase(value: str) -> str:
    return re.sub(r"[\s,;:!?\-]+$", "", value.strip())


def _tokens(value: str) -> tuple[str, ...]:
    return tuple(token.replace("\u2019", "'").casefold() for token in _LATIN_WORD.findall(value))


def _expanded_tokens(values: tuple[str, ...]) -> tuple[str, ...]:
    expanded: list[str] = []
    for value in values:
        expanded.extend(_CONTRACTIONS.get(value, (value,)))
    return tuple(expanded)


def _contains_sequence(values: tuple[str, ...], target: tuple[str, ...]) -> bool:
    if not target or len(target) > len(values):
        return False
    return any(values[index:index + len(target)] == target for index in range(len(values) - len(target) + 1))


def _longest_common_run(first: tuple[str, ...], second: tuple[str, ...]) -> int:
    longest = 0
    previous = [0] * (len(second) + 1)
    for left in first:
        current = [0]
        for index, right in enumerate(second, start=1):
            value = previous[index - 1] + 1 if left == right else 0
            current.append(value)
            longest = max(longest, value)
        previous = current
    return longest
