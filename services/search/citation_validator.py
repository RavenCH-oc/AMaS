"""Validate program-assigned citations and generate the only source footer."""

import re
from dataclasses import dataclass

from .models import SearchEvidenceBundle
from .page_models import PageEvidenceBundle


_CITATION = re.compile(r"\[(-?\d+)\]")
_PASSAGE_CITATION = re.compile(r"\[(-?\d+):p(-?\d+)\]")
_NAMED_CITATION = re.compile(
    r"\[(?:source|\u4f86\u6e90)\s*[:\uff1a]\s*(-?\d+)(?::p(-?\d+))?\]",
    re.IGNORECASE,
)
_URL = re.compile(r"https?://[^\s<>]+", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class CitationValidationResult:
    text: str
    cited_ids: tuple[int, ...]
    removed_invalid_count: int
    citation_missing: bool
    cited_passage_ids: tuple[str, ...] = ()


def _normalize_named_citations(text: str, *, page_mode: bool) -> tuple[str, int]:
    """Normalize supported named markers without accepting arbitrary IDs."""
    removed = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal removed
        source_id, passage_number = match.groups()
        if page_mode and passage_number is None:
            removed += 1
            return ""
        return (
            f"[{source_id}:p{passage_number}]"
            if passage_number is not None else f"[{source_id}]"
        )

    return _NAMED_CITATION.sub(replace, text), removed


class CitationValidator:
    def validate(
        self,
        text: str,
        bundle: SearchEvidenceBundle | PageEvidenceBundle,
        *,
        allowed_source_ids: frozenset[int] | None = None,
    ) -> CitationValidationResult:
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        if allowed_source_ids is not None and (
            not isinstance(allowed_source_ids, frozenset)
            or not all(type(item) is int and item > 0 for item in allowed_source_ids)
        ):
            raise TypeError("allowed_source_ids must be a frozenset of positive integers or None.")
        if isinstance(bundle, PageEvidenceBundle):
            return self._validate_page_citations(
                text, bundle, allowed_source_ids=allowed_source_ids
            )
        valid = {
            item.citation_id
            for item in bundle.items
            if allowed_source_ids is None or item.citation_id in allowed_source_ids
        }
        cited: list[int] = []
        removed = 0

        text, named_removed = _normalize_named_citations(text, page_mode=False)
        removed += named_removed

        def replace_marker(match: re.Match[str]) -> str:
            nonlocal removed
            marker = int(match.group(1))
            if marker not in valid:
                removed += 1
                return ""
            if marker not in cited:
                cited.append(marker)
            return f"[{marker}]"

        sanitized = _CITATION.sub(replace_marker, text)
        # LLM-provided URLs are not a citation source.  Program output below uses
        # only the validated URLs from the bundle.
        sanitized = _URL.sub("", sanitized).strip()
        return CitationValidationResult(
            text=sanitized, cited_ids=tuple(cited), removed_invalid_count=removed,
            citation_missing=bool(valid) and not cited,
        )

    @staticmethod
    def _validate_page_citations(
        text: str,
        bundle: PageEvidenceBundle,
        *,
        allowed_source_ids: frozenset[int] | None,
    ) -> CitationValidationResult:
        source_ids = {source.citation_source_id for source in bundle.sources}
        valid = {
            passage.passage_id
            for passage in bundle.passages
            if passage.citation_source_id in source_ids
            and (
                allowed_source_ids is None
                or passage.citation_source_id in allowed_source_ids
            )
        }
        cited_ids: list[int] = []
        cited_passages: list[str] = []
        removed = 0

        text, named_removed = _normalize_named_citations(text, page_mode=True)
        removed += named_removed

        def replace_passage(match: re.Match[str]) -> str:
            nonlocal removed
            passage_id = f"{int(match.group(1))}:p{int(match.group(2))}"
            if passage_id not in valid:
                removed += 1
                return ""
            if passage_id not in cited_passages:
                cited_passages.append(passage_id)
                source_id = int(match.group(1))
                if source_id not in cited_ids:
                    cited_ids.append(source_id)
            return f"[{passage_id}]"

        sanitized = _PASSAGE_CITATION.sub(replace_passage, text)
        # Bare [1] remains a snippet-style marker and cannot claim page evidence.
        def replace_bare(_: re.Match[str]) -> str:
            nonlocal removed
            removed += 1
            return ""
        sanitized = _CITATION.sub(replace_bare, sanitized)
        sanitized = _URL.sub("", sanitized).strip()
        return CitationValidationResult(
            text=sanitized, cited_ids=tuple(cited_ids),
            removed_invalid_count=removed, citation_missing=bool(valid) and not cited_passages,
            cited_passage_ids=tuple(cited_passages),
        )

    @staticmethod
    def format_sources(
        bundle: SearchEvidenceBundle | PageEvidenceBundle,
        result: CitationValidationResult,
        *,
        maximum: int,
        allowed_source_ids: frozenset[int] | None = None,
    ) -> str:
        if isinstance(bundle, PageEvidenceBundle):
            return CitationValidator._format_page_sources(
                bundle, result, maximum=maximum, allowed_source_ids=allowed_source_ids
            )
        eligible = [
            item for item in bundle.items
            if allowed_source_ids is None or item.citation_id in allowed_source_ids
        ]
        selected = [item for item in eligible if item.citation_id in result.cited_ids]
        if not selected and eligible:
            selected = list(eligible[:min(3, maximum)])
            heading = "搜尋參考來源："
        else:
            heading = "來源："
        lines: list[str] = []
        seen_urls: set[str] = set()
        for item in selected:
            if len(lines) // 2 >= maximum or item.url in seen_urls:
                continue
            seen_urls.add(item.url)
            lines.extend((f"[{item.citation_id}] {item.title} — {item.source_domain}", item.url))
        return "\n".join((heading, *lines)) if lines else ""

    @staticmethod
    def _format_page_sources(
        bundle: PageEvidenceBundle,
        result: CitationValidationResult,
        *,
        maximum: int,
        allowed_source_ids: frozenset[int] | None,
    ) -> str:
        source_by_id = {source.citation_source_id: source for source in bundle.sources}
        passage_numbers: dict[int, list[int]] = {}
        for passage_id in result.cited_passage_ids:
            source_part, sequence_part = passage_id.split(":p", maxsplit=1)
            passage_numbers.setdefault(int(source_part), []).append(int(sequence_part))
        lines: list[str] = []
        for source_id in result.cited_ids:
            if len(lines) // 3 >= maximum:
                break
            source = source_by_id.get(source_id)
            if source is None or (
                allowed_source_ids is not None and source_id not in allowed_source_ids
            ):
                continue
            positions = ", ".join(f"p{item}" for item in sorted(set(passage_numbers.get(source_id, []))))
            lines.extend((
                f"[{source_id}] {source.title} — {source.source_domain}",
                source.final_url,
                f"引用段落：{positions}",
            ))
        return "\n".join(("來源：", *lines)) if lines else ""
