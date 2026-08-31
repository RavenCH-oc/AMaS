"""Source-faithful, deterministic passage segmentation."""

from __future__ import annotations

import re

from .page_models import EvidencePassage, ExtractedTextBlock, RiskLevel


_SENTENCE_BOUNDARY = re.compile(r"(?<=[。！？.!?])\s+|\n+")


class PassageSegmenter:
    def __init__(
        self, *, min_characters: int, max_characters: int, max_passages_per_page: int
    ) -> None:
        if type(min_characters) is not int or type(max_characters) is not int:
            raise TypeError("Passage limits must be integers.")
        if min_characters <= 0 or max_characters <= min_characters or max_passages_per_page <= 0:
            raise ValueError("Passage limits are invalid.")
        self._minimum = min_characters
        self._maximum = max_characters
        self._max_per_page = max_passages_per_page

    def segment(
        self,
        blocks: tuple[ExtractedTextBlock, ...],
        *,
        page_id: str,
        citation_source_id: int,
        injection_risk: RiskLevel,
    ) -> tuple[EvidencePassage, ...]:
        chunks: list[tuple[str, tuple[str, ...]]] = []
        pending = ""
        pending_heading: tuple[str, ...] = ()
        for block in blocks:
            for chunk in _split_to_limit(block.text, self._maximum):
                if len(chunk) < self._minimum:
                    pending = f"{pending} {chunk}".strip()
                    pending_heading = pending_heading or block.heading_path
                    continue
                if pending:
                    chunk = f"{pending} {chunk}".strip()
                    heading = pending_heading or block.heading_path
                    pending, pending_heading = "", ()
                else:
                    heading = block.heading_path
                chunks.append((chunk[:self._maximum].rstrip(), heading))
        if pending and chunks:
            text, heading = chunks[-1]
            chunks[-1] = ((f"{text} {pending}")[:self._maximum].rstrip(), heading)
        elif pending:
            chunks.append((pending[:self._maximum].rstrip(), pending_heading))
        passages: list[EvidencePassage] = []
        seen: set[str] = set()
        for text, heading in chunks:
            key = " ".join(text.casefold().split())
            if not key or key in seen:
                continue
            seen.add(key)
            sequence = len(passages) + 1
            passages.append(EvidencePassage(
                passage_id=f"{citation_source_id}:p{sequence}", page_id=page_id,
                citation_source_id=citation_source_id, sequence_number=sequence,
                heading_path=heading, text=text, relevance_score=0.0,
                directly_extracted=True, injection_risk=injection_risk,
                character_count=len(text),
            ))
            if len(passages) >= self._max_per_page:
                break
        return tuple(passages)


def _split_to_limit(text: str, maximum: int) -> tuple[str, ...]:
    if len(text) <= maximum:
        return (text.strip(),) if text.strip() else ()
    parts: list[str] = []
    current = ""
    for sentence in _SENTENCE_BOUNDARY.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > maximum:
            if current:
                parts.append(current)
                current = ""
            parts.extend(sentence[index:index + maximum].strip() for index in range(0, len(sentence), maximum))
            continue
        if current and len(current) + 1 + len(sentence) > maximum:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        parts.append(current)
    return tuple(parts)

