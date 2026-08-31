"""Deterministic first-pass quality checks for extracted page text."""

from __future__ import annotations

import re

from .page_models import ExtractedDocument, ExtractedTextBlock, PageQualityAssessment, QualityLevel


_WORD = re.compile(r"[a-z0-9]{2,}|[\u4e00-\u9fff]{2,}", re.IGNORECASE)
_ERROR_MARKERS = ("javascript is required", "access denied", "sign in", "login required", "cookie settings")


class PageContentQualityEvaluator:
    def assess(
        self,
        document: ExtractedDocument,
        blocks: tuple[ExtractedTextBlock, ...],
        *,
        user_query: str,
    ) -> PageQualityAssessment:
        text = document.extracted_text
        characters = len(text)
        paragraphs = len(blocks)
        normalized = [" ".join(block.text.casefold().split()) for block in blocks]
        duplicate_ratio = 0.0 if not normalized else 1 - (len(set(normalized)) / len(normalized))
        query_tokens = set(_WORD.findall(user_query.casefold()))
        title_tokens = set(_WORD.findall(document.title.casefold()))
        body_tokens = set(_WORD.findall(text.casefold()))
        title_match = bool(query_tokens & title_tokens)
        entity_match = bool(query_tokens & body_tokens)
        language_match = bool(body_tokens)
        reasons: list[str] = []
        if characters < 80:
            reasons.append("content_too_short")
        if any(marker in text.casefold() for marker in _ERROR_MARKERS) and characters < 600:
            reasons.append("error_or_dynamic_shell")
        if duplicate_ratio > 0.5:
            reasons.append("duplicate_content")
        if not entity_match:
            reasons.append("query_entity_not_found")
        if characters < 80 or "error_or_dynamic_shell" in reasons:
            level = QualityLevel.NONE
        elif characters < 300 or duplicate_ratio > 0.5 or not entity_match:
            level = QualityLevel.LOW
        elif characters >= 1500 and paragraphs >= 4 and entity_match:
            level = QualityLevel.HIGH
        else:
            level = QualityLevel.MEDIUM
        return PageQualityAssessment(
            usable=level is not QualityLevel.NONE,
            quality_level=level,
            reason_codes=tuple(reasons or ("content_usable",)),
            content_character_count=characters,
            paragraph_count=paragraphs,
            navigation_ratio=0.0,
            duplicate_ratio=float(duplicate_ratio),
            language_match=language_match,
            title_match=title_match,
            entity_match=entity_match,
        )

