"""Model-free ranking of extracted passages for one user request."""

from __future__ import annotations

import re
from dataclasses import replace

from .models import SourceType
from .page_models import EvidencePassage, ExtractedDocument, PageQualityAssessment, QualityLevel, RiskLevel


_WORD = re.compile(r"[a-z0-9]{2,}|[\u4e00-\u9fff]{2,}", re.IGNORECASE)


class PassageRelevanceRanker:
    def rank(
        self,
        user_query: str,
        document: ExtractedDocument,
        passages: tuple[EvidencePassage, ...],
        quality: PageQualityAssessment,
        *,
        source_type: SourceType,
    ) -> tuple[EvidencePassage, ...]:
        tokens = set(_WORD.findall(user_query.casefold()))
        phrase = " ".join(user_query.casefold().split())
        title_tokens = set(_WORD.findall(document.title.casefold()))
        ranked: list[EvidencePassage] = []
        for passage in passages:
            if passage.injection_risk is RiskLevel.HIGH:
                continue
            content = passage.text.casefold()
            overlap = sum(token in content for token in tokens)
            score = float(overlap * 3)
            if phrase and len(phrase) > 5 and phrase in content:
                score += 6
            if any(token in " ".join(passage.heading_path).casefold() for token in tokens):
                score += 2
            if tokens & title_tokens:
                score += 1
            if quality.quality_level is QualityLevel.HIGH:
                score += 2
            elif quality.quality_level is QualityLevel.MEDIUM:
                score += 1
            if source_type in {SourceType.OFFICIAL, SourceType.PRIMARY, SourceType.GOVERNMENT}:
                score += 1
            if passage.injection_risk is RiskLevel.MEDIUM:
                score = max(0.0, score - 5)
            ranked.append(replace(passage, relevance_score=score))
        return tuple(sorted(ranked, key=lambda item: (-item.relevance_score, item.citation_source_id, item.sequence_number)))

