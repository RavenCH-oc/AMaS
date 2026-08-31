"""Deterministic matching and cleanup for configured bot-name message triggers."""

from dataclasses import dataclass
from enum import Enum


class ContextTriggerMode(str, Enum):
    """Supported ways a configured trigger name may occur in a message."""

    CONTAINS = "contains"
    PREFIX = "prefix"


@dataclass(frozen=True, slots=True)
class TriggerMatch:
    """A matched configured name and its span-aware model-ready text."""

    matched_name: str
    cleaned_message: str
    is_direct_address: bool
    matched_spans: tuple[tuple[int, int], ...]
    direct_address_span: tuple[int, int] | None
    trigger_type: str = "name"


class MessageTrigger:
    """Match configured names without invoking Discord, storage, or an LLM."""

    _ADJACENT_PUNCTUATION = frozenset({",", "，", ":", "：", "、"})

    def __init__(
        self,
        names: tuple[str, ...],
        mode: ContextTriggerMode,
        *,
        case_sensitive: bool,
    ) -> None:
        self._names = names
        self._mode = mode
        self._case_sensitive = case_sensitive

    @property
    def mode(self) -> ContextTriggerMode:
        """Return the configured immutable trigger mode."""
        return self._mode

    @property
    def names(self) -> tuple[str, ...]:
        """Return the configured immutable self aliases in precedence order."""
        return self._names

    def match(
        self,
        content: str,
        *,
        direct_address_start: int = 0,
    ) -> TriggerMatch | None:
        """Return one trigger and remove only its direct address span.

        All valid configured-alias matches remain available as metadata. At most
        one leading meaningful occurrence is classified as the direct address;
        incidental occurrences remain authored semantic content. A trusted
        adapter may move ``direct_address_start`` beyond Discord mention syntax.
        """
        if not content.strip():
            return None
        if (
            type(direct_address_start) is not int
            or direct_address_start < 0
            or direct_address_start > len(content)
        ):
            raise ValueError("direct_address_start must be a valid content offset.")

        all_spans = [self._match_spans(content, name) for name in self._names]
        matched_indices = [
            index
            for index, spans in enumerate(all_spans)
            if self._is_triggering_name(content, spans, direct_address_start)
        ]
        if not matched_indices:
            return None
        matched_index = max(
            matched_indices,
            key=lambda index: (len(self._normalized_name(self._names[index])), -index),
        )
        matched_spans = tuple(self._non_overlapping_spans(all_spans))
        direct_address_span = next(
            (
                span
                for span in matched_spans
                if span[0] >= direct_address_start
                and not content[direct_address_start : span[0]].strip()
            ),
            None,
        )

        return TriggerMatch(
            matched_name=self._names[matched_index],
            cleaned_message=self._remove_matches(
                content,
                [direct_address_span] if direct_address_span is not None else [],
            ),
            is_direct_address=direct_address_span is not None,
            matched_spans=matched_spans,
            direct_address_span=direct_address_span,
        )

    def _match_spans(self, content: str, name: str) -> list[tuple[int, int]]:
        haystack = self._normalized_name(content)
        needle = self._normalized_name(name)
        spans: list[tuple[int, int]] = []
        offset = 0
        while True:
            start = haystack.find(needle, offset)
            if start < 0:
                break
            end = start + len(needle)
            if self._is_valid_occurrence(content, name, start, end):
                spans.append((start, end))
            offset = end

        return spans

    def _normalized_name(self, value: str) -> str:
        return value if self._case_sensitive else value.casefold()

    def _is_triggering_name(
        self,
        content: str,
        spans: list[tuple[int, int]],
        direct_address_start: int,
    ) -> bool:
        if not spans:
            return False
        if self._mode is ContextTriggerMode.CONTAINS:
            return True
        return any(
            start >= direct_address_start
            and not content[direct_address_start:start].strip()
            for start, _ in spans
        )

    @staticmethod
    def _non_overlapping_spans(
        spans_by_name: list[list[tuple[int, int]]],
    ) -> list[tuple[int, int]]:
        """Prefer the longest alias, then configured order, at one position."""
        candidates = sorted(
            (
                (start, end, name_index)
                for name_index, spans in enumerate(spans_by_name)
                for start, end in spans
            ),
            key=lambda candidate: (
                candidate[0],
                -(candidate[1] - candidate[0]),
                candidate[2],
            ),
        )
        selected: list[tuple[int, int]] = []
        for start, end, _ in candidates:
            if selected and start < selected[-1][1]:
                continue
            selected.append((start, end))
        return selected

    def _is_valid_occurrence(
        self, content: str, name: str, start: int, end: int
    ) -> bool:
        if not self._is_ascii_word_name(name):
            return True
        left = content[start - 1] if start else None
        right = content[end] if end < len(content) else None
        return not self._is_ascii_word_character(left) and not self._is_ascii_word_character(
            right
        )

    @staticmethod
    def _is_ascii_word_name(name: str) -> bool:
        return bool(name) and all(character.isascii() and character.isalnum() for character in name)

    @staticmethod
    def _is_ascii_word_character(character: str | None) -> bool:
        return character is not None and character.isascii() and character.isalnum()

    def _remove_matches(self, content: str, spans: list[tuple[int, int]]) -> str:
        marker = "\u0000"
        text = content
        for start, end in reversed(spans):
            text = f"{text[:start]}{marker}{text[end:]}"

        while marker in text:
            position = text.index(marker)
            left = text[:position]
            right = text[position + 1 :]
            had_left_space = bool(left and left[-1].isspace())
            had_right_space = bool(right and right[0].isspace())
            left = left.rstrip()
            right = right.lstrip()
            if left and left[-1] in self._ADJACENT_PUNCTUATION:
                left = left[:-1].rstrip()
            if right and right[0] in self._ADJACENT_PUNCTUATION:
                right = right[1:].lstrip()
            separator = " " if left and right and (had_left_space or had_right_space) else ""
            text = f"{left}{separator}{right}"

        return text.strip()
