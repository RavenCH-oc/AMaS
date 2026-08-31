"""Atomic request-local budgeting for rendered external research evidence.

Future 7E wiring must run this budget before PromptBuilder and must never wrap
Gemini evidence in the legacy SearchEvidenceBundle/PageEvidenceBundle route.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .errors import ExternalResearchEvidenceBudgetError
from .models import ExternalResearchEvidence, ExternalResearchSource
from .observability import ExternalResearchEvidenceObserver
from .renderer import ExternalResearchEvidenceRenderer


@dataclass(frozen=True, slots=True)
class ExternalResearchBudgetResult:
    evidence: ExternalResearchEvidence
    rendered_text: str
    original_chars: int
    final_chars: int
    removed_source_count: int
    removed_citation_count: int
    removed_metadata_field_count: int


class ExternalResearchEvidenceBudgeter:
    """Remove complete evidence items without slicing external content."""

    _OPTIONAL_METADATA_ORDER = ("publisher", "published_at", "domain", "title")

    def __init__(
        self,
        max_evidence_chars: int,
        renderer: ExternalResearchEvidenceRenderer | None = None,
    ) -> None:
        if type(max_evidence_chars) is not int or max_evidence_chars <= 0:
            raise ValueError("max_evidence_chars must be a positive integer")
        self._max_evidence_chars = max_evidence_chars
        self._renderer = renderer or ExternalResearchEvidenceRenderer()

    @property
    def max_evidence_chars(self) -> int:
        return self._max_evidence_chars

    def fit(self, evidence: ExternalResearchEvidence) -> ExternalResearchBudgetResult:
        if not isinstance(evidence, ExternalResearchEvidence):
            raise TypeError("evidence must be ExternalResearchEvidence")
        original_text = self._renderer.render(evidence)
        original_chars = len(original_text)
        candidate = evidence
        removed_sources = 0
        removed_citations = 0
        removed_metadata = 0

        result = self._if_fits(
            candidate,
            original_chars=original_chars,
            removed_sources=removed_sources,
            removed_citations=removed_citations,
            removed_metadata=removed_metadata,
        )
        if result is not None:
            return result

        cited_labels = {
            citation.source_presentation_id
            for citation in candidate.citations
            if citation.source_presentation_id is not None
        }
        for source in reversed(candidate.sources):
            if source.presentation_id in cited_labels:
                continue
            candidate, citation_delta = self._without_source(candidate, source)
            removed_sources += 1
            removed_citations += citation_delta
            result = self._if_fits(
                candidate,
                original_chars=original_chars,
                removed_sources=removed_sources,
                removed_citations=removed_citations,
                removed_metadata=removed_metadata,
            )
            if result is not None:
                return result

        unlinked = [
            citation
            for citation in candidate.citations
            if citation.source_presentation_id is None
        ]
        for citation in reversed(unlinked):
            citations = list(candidate.citations)
            citations.remove(citation)
            candidate = replace(candidate, citations=tuple(citations))
            removed_citations += 1
            result = self._if_fits(
                candidate,
                original_chars=original_chars,
                removed_sources=removed_sources,
                removed_citations=removed_citations,
                removed_metadata=removed_metadata,
            )
            if result is not None:
                return result

        for field_name in self._OPTIONAL_METADATA_ORDER:
            for index in reversed(range(len(candidate.sources))):
                source = candidate.sources[index]
                if getattr(source, field_name) is None:
                    continue
                sources = list(candidate.sources)
                sources[index] = replace(source, **{field_name: None})
                candidate = replace(candidate, sources=tuple(sources))
                removed_metadata += 1
                result = self._if_fits(
                    candidate,
                    original_chars=original_chars,
                    removed_sources=removed_sources,
                    removed_citations=removed_citations,
                    removed_metadata=removed_metadata,
                )
                if result is not None:
                    return result

        for source in reversed(candidate.sources):
            candidate, citation_delta = self._without_source(candidate, source)
            removed_sources += 1
            removed_citations += citation_delta
            result = self._if_fits(
                candidate,
                original_chars=original_chars,
                removed_sources=removed_sources,
                removed_citations=removed_citations,
                removed_metadata=removed_metadata,
            )
            if result is not None:
                return result

        final_text = self._renderer.render(candidate)
        ExternalResearchEvidenceObserver.budget_failed(
            candidate,
            original_chars=original_chars,
            final_chars=len(final_text),
            removed_source_count=removed_sources,
        )
        raise ExternalResearchEvidenceBudgetError(
            max_evidence_chars=self._max_evidence_chars,
            minimum_chars=len(final_text),
        )

    def _if_fits(
        self,
        evidence: ExternalResearchEvidence,
        *,
        original_chars: int,
        removed_sources: int,
        removed_citations: int,
        removed_metadata: int,
    ) -> ExternalResearchBudgetResult | None:
        rendered = self._renderer.render(evidence)
        if len(rendered) > self._max_evidence_chars:
            return None
        ExternalResearchEvidenceObserver.budgeted(
            evidence,
            original_chars=original_chars,
            final_chars=len(rendered),
            removed_source_count=removed_sources,
        )
        return ExternalResearchBudgetResult(
            evidence=evidence,
            rendered_text=rendered,
            original_chars=original_chars,
            final_chars=len(rendered),
            removed_source_count=removed_sources,
            removed_citation_count=removed_citations,
            removed_metadata_field_count=removed_metadata,
        )

    @staticmethod
    def _without_source(
        evidence: ExternalResearchEvidence,
        source: ExternalResearchSource,
    ) -> tuple[ExternalResearchEvidence, int]:
        sources = tuple(item for item in evidence.sources if item is not source)
        citations = tuple(
            citation
            for citation in evidence.citations
            if citation.source_presentation_id != source.presentation_id
        )
        removed_citations = len(evidence.citations) - len(citations)
        return replace(evidence, sources=sources, citations=citations), removed_citations
