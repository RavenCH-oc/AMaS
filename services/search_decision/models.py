"""Immutable, provider-independent contracts for search-decision policy."""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

CURRENT_USER_TEXT_MAX_CHARS = 3000
REPLY_TEXT_MAX_CHARS = 1500
RECENT_CONTEXT_MAX_TURNS = 4
RECENT_CONTEXT_MAX_CHARS = 3000
STANDALONE_QUERY_MAX_CHARS = 500


class SearchDecisionMode(StrEnum):
    NO_SEARCH = "NO_SEARCH"
    SEARCH_PREFERRED = "SEARCH_PREFERRED"
    SEARCH_REQUIRED = "SEARCH_REQUIRED"


class ResearchFreshness(StrEnum):
    NONE = "NONE"
    RECENT = "RECENT"
    CURRENT = "CURRENT"


class SourcePreference(StrEnum):
    GENERAL = "GENERAL"
    OFFICIAL_PREFERRED = "OFFICIAL_PREFERRED"


class SearchDecisionReason(StrEnum):
    OVERRIDE_DISABLE_SEARCH = "OVERRIDE_DISABLE_SEARCH"
    OVERRIDE_FORCE_SEARCH = "OVERRIDE_FORCE_SEARCH"
    EXPLICIT_SEARCH = "EXPLICIT_SEARCH"
    EXPLICIT_VERIFICATION = "EXPLICIT_VERIFICATION"
    CURRENT_EXTERNAL_FACT = "CURRENT_EXTERNAL_FACT"
    CURRENT_WEATHER = "CURRENT_WEATHER"
    CURRENT_PRICE = "CURRENT_PRICE"
    CURRENT_VERSION_STATUS = "CURRENT_VERSION_STATUS"
    CURRENT_LAW_POLICY = "CURRENT_LAW_POLICY"
    CURRENT_NEWS_OR_LIVE_EVENT = "CURRENT_NEWS_OR_LIVE_EVENT"
    HOLIDAY_CALENDAR_DATE = "HOLIDAY_CALENDAR_DATE"
    TRUSTED_DATE_ONLY = "TRUSTED_DATE_ONLY"
    SOCIAL_SMALL_TALK = "SOCIAL_SMALL_TALK"
    TRANSFORMATIVE_TASK = "TRANSFORMATIVE_TASK"
    CLASSIFIER_EXTERNAL_RESEARCH_NEEDED = "CLASSIFIER_EXTERNAL_RESEARCH_NEEDED"
    CLASSIFIER_RESEARCH_OPTIONAL = "CLASSIFIER_RESEARCH_OPTIONAL"
    CLASSIFIER_STABLE_OR_NONFACTUAL = "CLASSIFIER_STABLE_OR_NONFACTUAL"
    REFERENTIAL_QUERY_RESOLVED = "REFERENTIAL_QUERY_RESOLVED"
    CLASSIFIER_FAILURE_FALLBACK = "CLASSIFIER_FAILURE_FALLBACK"
    INVALID_CLASSIFIER_OUTPUT_FALLBACK = "INVALID_CLASSIFIER_OUTPUT_FALLBACK"


class DecisionSource(StrEnum):
    DETERMINISTIC = "DETERMINISTIC"
    CLASSIFIER = "CLASSIFIER"
    FALLBACK = "FALLBACK"


class SearchDecisionOverride(StrEnum):
    DEFAULT = "DEFAULT"
    FORCE_SEARCH = "FORCE_SEARCH"
    DISABLE_SEARCH = "DISABLE_SEARCH"


class SearchDecisionAuthorKind(StrEnum):
    HUMAN = "HUMAN"
    BOT_SELF = "BOT_SELF"
    BOT_OTHER = "BOT_OTHER"


class SearchDecisionContextRole(StrEnum):
    USER = "USER"
    ASSISTANT = "ASSISTANT"


@dataclass(frozen=True, slots=True)
class SearchDecisionReplyContext:
    author_kind: SearchDecisionAuthorKind
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.author_kind, SearchDecisionAuthorKind):
            raise TypeError("author_kind must be a SearchDecisionAuthorKind")
        object.__setattr__(self, "text", _bounded_text(self.text, "text", REPLY_TEXT_MAX_CHARS))


@dataclass(frozen=True, slots=True)
class SearchDecisionContextTurn:
    role: SearchDecisionContextRole
    author_kind: SearchDecisionAuthorKind
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.role, SearchDecisionContextRole):
            raise TypeError("role must be a SearchDecisionContextRole")
        if not isinstance(self.author_kind, SearchDecisionAuthorKind):
            raise TypeError("author_kind must be a SearchDecisionAuthorKind")
        object.__setattr__(self, "text", _bounded_text(self.text, "text", REPLY_TEXT_MAX_CHARS))


@dataclass(frozen=True, slots=True)
class SearchDecisionInput:
    current_text: str
    trusted_date: date
    timezone_name: str
    locale: str = "zh-TW"
    override: SearchDecisionOverride = SearchDecisionOverride.DEFAULT
    has_images: bool = False
    image_count: int = 0
    selected_reply: SearchDecisionReplyContext | None = None
    recent_context: tuple[SearchDecisionContextTurn, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "current_text",
            _bounded_text(self.current_text, "current_text", CURRENT_USER_TEXT_MAX_CHARS),
        )
        if not isinstance(self.trusted_date, date):
            raise TypeError("trusted_date must be a date")
        object.__setattr__(
            self, "timezone_name", _bounded_text(self.timezone_name, "timezone_name", 64)
        )
        object.__setattr__(self, "locale", _bounded_text(self.locale, "locale", 32))
        if not isinstance(self.override, SearchDecisionOverride):
            raise TypeError("override must be a SearchDecisionOverride")
        if not isinstance(self.has_images, bool):
            raise TypeError("has_images must be a bool")
        if type(self.image_count) is not int or self.image_count < 0:
            raise ValueError("image_count must be a non-negative integer")
        if self.has_images != (self.image_count > 0):
            raise ValueError("has_images must agree with image_count")
        if self.selected_reply is not None and not isinstance(
            self.selected_reply, SearchDecisionReplyContext
        ):
            raise TypeError("selected_reply must be a SearchDecisionReplyContext or None")
        recent_context = _typed_tuple(
            self.recent_context, SearchDecisionContextTurn, "recent_context"
        )
        if len(recent_context) > RECENT_CONTEXT_MAX_TURNS:
            raise ValueError("recent_context exceeds the turn limit")
        if sum(len(turn.text) for turn in recent_context) > RECENT_CONTEXT_MAX_CHARS:
            raise ValueError("recent_context exceeds the character limit")
        object.__setattr__(self, "recent_context", recent_context)


@dataclass(frozen=True, slots=True)
class SearchDecisionClassifierInput:
    current_text: str
    trusted_date: date
    timezone_name: str
    locale: str
    has_images: bool
    image_count: int
    selected_reply: SearchDecisionReplyContext | None = None
    recent_context: tuple[SearchDecisionContextTurn, ...] = ()
    forced_mode: SearchDecisionMode | None = None

    def __post_init__(self) -> None:
        decision_input = SearchDecisionInput(
            current_text=self.current_text,
            trusted_date=self.trusted_date,
            timezone_name=self.timezone_name,
            locale=self.locale,
            has_images=self.has_images,
            image_count=self.image_count,
            selected_reply=self.selected_reply,
            recent_context=self.recent_context,
        )
        for field_name in (
            "current_text",
            "trusted_date",
            "timezone_name",
            "locale",
            "has_images",
            "image_count",
            "selected_reply",
            "recent_context",
        ):
            object.__setattr__(self, field_name, getattr(decision_input, field_name))
        if self.forced_mode is not None and not isinstance(
            self.forced_mode, SearchDecisionMode
        ):
            raise TypeError("forced_mode must be a SearchDecisionMode or None")

    @classmethod
    def from_decision_input(
        cls,
        decision_input: SearchDecisionInput,
        *,
        forced_mode: SearchDecisionMode | None = None,
    ) -> SearchDecisionClassifierInput:
        if not isinstance(decision_input, SearchDecisionInput):
            raise TypeError("decision_input must be a SearchDecisionInput")
        return cls(
            current_text=decision_input.current_text,
            trusted_date=decision_input.trusted_date,
            timezone_name=decision_input.timezone_name,
            locale=decision_input.locale,
            has_images=decision_input.has_images,
            image_count=decision_input.image_count,
            selected_reply=decision_input.selected_reply,
            recent_context=decision_input.recent_context,
            forced_mode=forced_mode,
        )


@dataclass(frozen=True, slots=True)
class SearchDecision:
    mode: SearchDecisionMode
    standalone_query: str | None
    freshness: ResearchFreshness
    source_preference: SourcePreference
    reason_codes: tuple[SearchDecisionReason, ...]
    confidence: float | None
    decision_source: DecisionSource

    def __post_init__(self) -> None:
        if not isinstance(self.mode, SearchDecisionMode):
            raise TypeError("mode must be a SearchDecisionMode")
        if not isinstance(self.freshness, ResearchFreshness):
            raise TypeError("freshness must be a ResearchFreshness")
        if not isinstance(self.source_preference, SourcePreference):
            raise TypeError("source_preference must be a SourcePreference")
        if not isinstance(self.decision_source, DecisionSource):
            raise TypeError("decision_source must be a DecisionSource")
        reasons = _typed_tuple(self.reason_codes, SearchDecisionReason, "reason_codes")
        if not reasons or len(reasons) > 8 or len(set(reasons)) != len(reasons):
            raise ValueError("reason_codes must contain one to eight unique reasons")
        object.__setattr__(self, "reason_codes", reasons)
        object.__setattr__(self, "standalone_query", normalize_standalone_query(self.standalone_query))
        if self.mode is SearchDecisionMode.NO_SEARCH:
            if self.standalone_query is not None:
                raise ValueError("NO_SEARCH decisions must not have a standalone_query")
            if self.freshness is not ResearchFreshness.NONE:
                raise ValueError("NO_SEARCH decisions require freshness NONE")
        elif self.standalone_query is None:
            raise ValueError("search decisions require a standalone_query")
        if self.confidence is not None:
            if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
                raise TypeError("confidence must be a finite number or None")
            confidence = float(self.confidence)
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError("confidence must be between zero and one")
            object.__setattr__(self, "confidence", confidence)


def normalize_standalone_query(value: object) -> str | None:
    if value is None:
        return None
    return _bounded_text(value, "standalone_query", STANDALONE_QUERY_MAX_CHARS)


def _bounded_text(value: object, name: str, max_chars: int) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    normalized = " ".join(unicodedata.normalize("NFKC", value).split())
    if not normalized:
        raise ValueError(f"{name} must not be blank")
    if any(unicodedata.category(character).startswith("C") for character in normalized):
        raise ValueError(f"{name} contains a control character")
    if len(normalized) > max_chars:
        raise ValueError(f"{name} exceeds the {max_chars}-character limit")
    return normalized


def _typed_tuple(values: object, expected_type: type[object], name: str) -> tuple:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an iterable")
    try:
        items = tuple(values)
    except TypeError:
        raise TypeError(f"{name} must be an iterable") from None
    if not all(isinstance(item, expected_type) for item in items):
        raise TypeError(f"{name} must contain only {expected_type.__name__} values")
    return items
