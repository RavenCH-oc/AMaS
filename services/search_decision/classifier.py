"""Strict classifier protocol and JSON output boundary."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Never, Protocol, runtime_checkable

from .models import (
    ResearchFreshness,
    SearchDecisionClassifierInput,
    SearchDecisionMode,
    SearchDecisionReason,
    SourcePreference,
    normalize_standalone_query,
)


class SearchDecisionClassifierOutputErrorCode(StrEnum):
    INVALID_JSON = "INVALID_JSON"
    INVALID_SHAPE = "INVALID_SHAPE"
    UNKNOWN_FIELD = "UNKNOWN_FIELD"
    INVALID_ENUM = "INVALID_ENUM"
    INVALID_QUERY = "INVALID_QUERY"
    INVALID_REASONS = "INVALID_REASONS"
    INVALID_CONFIDENCE = "INVALID_CONFIDENCE"
    INCONSISTENT_RESULT = "INCONSISTENT_RESULT"


class SearchDecisionClassifierOutputError(ValueError):
    def __init__(self, code: SearchDecisionClassifierOutputErrorCode) -> None:
        if not isinstance(code, SearchDecisionClassifierOutputErrorCode):
            raise TypeError("code must be a SearchDecisionClassifierOutputErrorCode")
        self.code = code
        super().__init__(f"Invalid search-decision classifier output ({code.value}).")


@dataclass(frozen=True, slots=True)
class SearchDecisionClassifierResult:
    mode: SearchDecisionMode
    standalone_query: str | None
    freshness: ResearchFreshness
    source_preference: SourcePreference
    reason_codes: tuple[SearchDecisionReason, ...]
    confidence: float

    def __post_init__(self) -> None:
        if not isinstance(self.mode, SearchDecisionMode):
            raise TypeError("mode must be a SearchDecisionMode")
        if not isinstance(self.freshness, ResearchFreshness):
            raise TypeError("freshness must be a ResearchFreshness")
        if not isinstance(self.source_preference, SourcePreference):
            raise TypeError("source_preference must be a SourcePreference")
        if not isinstance(self.reason_codes, tuple) or not self.reason_codes:
            raise ValueError("reason_codes must be a non-empty tuple")
        if len(self.reason_codes) > 4 or len(set(self.reason_codes)) != len(self.reason_codes):
            raise ValueError("reason_codes must contain at most four unique values")
        if not all(isinstance(reason, SearchDecisionReason) for reason in self.reason_codes):
            raise TypeError("reason_codes must contain SearchDecisionReason values")
        try:
            query = normalize_standalone_query(self.standalone_query)
        except (TypeError, ValueError):
            raise ValueError("standalone_query is invalid") from None
        object.__setattr__(self, "standalone_query", query)
        if self.mode is SearchDecisionMode.NO_SEARCH:
            if query is not None or self.freshness is not ResearchFreshness.NONE:
                raise ValueError("NO_SEARCH classifier results require no query and freshness NONE")
        elif query is None:
            raise ValueError("search classifier results require a standalone_query")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise TypeError("confidence must be numeric")
        confidence = float(self.confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between zero and one")
        object.__setattr__(self, "confidence", confidence)


@runtime_checkable
class SearchDecisionClassifier(Protocol):
    async def classify(
        self, classifier_input: SearchDecisionClassifierInput
    ) -> SearchDecisionClassifierResult: ...


_ALLOWED_FIELDS = frozenset(
    {
        "mode",
        "standalone_query",
        "freshness",
        "source_preference",
        "reason_codes",
        "confidence",
    }
)


class _DuplicateKeyError(ValueError):
    pass


class _InvalidJsonConstantError(ValueError):
    pass


def parse_search_decision_classifier_output(raw_text: str) -> SearchDecisionClassifierResult:
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string")
    try:
        parsed = json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except _DuplicateKeyError:
        _raise_output_error(SearchDecisionClassifierOutputErrorCode.INVALID_SHAPE)
    except (_InvalidJsonConstantError, json.JSONDecodeError, RecursionError):
        _raise_output_error(SearchDecisionClassifierOutputErrorCode.INVALID_JSON)
    if not isinstance(parsed, dict):
        _raise_output_error(SearchDecisionClassifierOutputErrorCode.INVALID_SHAPE)
    if set(parsed) != _ALLOWED_FIELDS:
        code = (
            SearchDecisionClassifierOutputErrorCode.UNKNOWN_FIELD
            if set(parsed).difference(_ALLOWED_FIELDS)
            else SearchDecisionClassifierOutputErrorCode.INVALID_SHAPE
        )
        _raise_output_error(code)

    mode = _parse_enum(parsed["mode"], SearchDecisionMode)
    freshness = _parse_enum(parsed["freshness"], ResearchFreshness)
    source_preference = _parse_enum(parsed["source_preference"], SourcePreference)
    reasons_value = parsed["reason_codes"]
    if not isinstance(reasons_value, list) or not 1 <= len(reasons_value) <= 4:
        _raise_output_error(SearchDecisionClassifierOutputErrorCode.INVALID_REASONS)
    try:
        reasons = tuple(SearchDecisionReason(value) for value in reasons_value)
    except (TypeError, ValueError):
        _raise_output_error(SearchDecisionClassifierOutputErrorCode.INVALID_REASONS)
    if len(set(reasons)) != len(reasons):
        _raise_output_error(SearchDecisionClassifierOutputErrorCode.INVALID_REASONS)

    confidence_value = parsed["confidence"]
    if isinstance(confidence_value, bool) or not isinstance(confidence_value, (int, float)):
        _raise_output_error(SearchDecisionClassifierOutputErrorCode.INVALID_CONFIDENCE)
    confidence = float(confidence_value)
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        _raise_output_error(SearchDecisionClassifierOutputErrorCode.INVALID_CONFIDENCE)

    try:
        return SearchDecisionClassifierResult(
            mode=mode,
            standalone_query=parsed["standalone_query"],
            freshness=freshness,
            source_preference=source_preference,
            reason_codes=reasons,
            confidence=confidence,
        )
    except (TypeError, ValueError):
        query = parsed["standalone_query"]
        if (mode is SearchDecisionMode.NO_SEARCH and query is not None) or (
            mode is not SearchDecisionMode.NO_SEARCH and query is None
        ):
            _raise_output_error(SearchDecisionClassifierOutputErrorCode.INCONSISTENT_RESULT)
        _raise_output_error(SearchDecisionClassifierOutputErrorCode.INVALID_QUERY)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> Never:
    raise _InvalidJsonConstantError


def _parse_enum(value: object, enum_type: type[StrEnum]):
    if not isinstance(value, str):
        _raise_output_error(SearchDecisionClassifierOutputErrorCode.INVALID_ENUM)
    try:
        return enum_type(value)
    except ValueError:
        _raise_output_error(SearchDecisionClassifierOutputErrorCode.INVALID_ENUM)


def _raise_output_error(code: SearchDecisionClassifierOutputErrorCode) -> Never:
    raise SearchDecisionClassifierOutputError(code) from None
