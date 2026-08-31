"""Convert normalized ResearchResult values into external evidence."""

from __future__ import annotations

from services.research import ResearchResult

from .errors import ExternalResearchEvidenceAdapterError
from .models import (
    ExternalResearchCitation,
    ExternalResearchEvidence,
    ExternalResearchSource,
)
from .observability import ExternalResearchEvidenceObserver


class ExternalResearchEvidenceAdapter:
    """A deterministic no-I/O boundary over accepted research contracts."""

    MAX_GROUNDED_TEXT_CHARS = 250_000
    MAX_SOURCES = 128
    MAX_CITATIONS = 512
    MAX_RESEARCH_QUERIES = 64
    MAX_WARNINGS = 64

    @classmethod
    def from_research_result(cls, result: ResearchResult) -> ExternalResearchEvidence:
        if not isinstance(result, ResearchResult):
            raise TypeError("result must be a ResearchResult")
        cls._validate_bounds(result)
        sources = tuple(
            ExternalResearchSource(
                presentation_id=f"R{index}",
                source_id=source.source_id,
                title=source.title,
                uri=source.uri,
                domain=source.domain,
                publisher=source.publisher,
                published_at=source.published_at,
            )
            for index, source in enumerate(result.sources, start=1)
        )
        source_labels: dict[str, str] = {}
        for source in sources:
            if source.source_id is not None:
                source_labels.setdefault(source.source_id, source.presentation_id)
        citations = tuple(
            ExternalResearchCitation(
                source_id=citation.source_id,
                source_presentation_id=(
                    source_labels.get(citation.source_id)
                    if citation.source_id is not None
                    else None
                ),
                text=citation.text,
                start_index=citation.start_index,
                end_index=citation.end_index,
                offset_unit=citation.offset_unit,
            )
            for citation in result.citations
        )
        evidence = ExternalResearchEvidence(
            grounded_text=result.grounded_text,
            sources=sources,
            citations=citations,
            research_provider=result.provider,
            research_model=result.model,
            research_queries=result.search_queries,
            searched_at=result.searched_at,
            search_used=result.search_used,
            grounded=result.grounded,
            warnings=result.warnings,
            provider_request_id=result.provider_request_id,
        )
        ExternalResearchEvidenceObserver.adapted(evidence)
        return evidence

    @classmethod
    def _validate_bounds(cls, result: ResearchResult) -> None:
        limits = (
            (len(result.grounded_text), cls.MAX_GROUNDED_TEXT_CHARS, "grounded_text"),
            (len(result.sources), cls.MAX_SOURCES, "sources"),
            (len(result.citations), cls.MAX_CITATIONS, "citations"),
            (len(result.search_queries), cls.MAX_RESEARCH_QUERIES, "search_queries"),
            (len(result.warnings), cls.MAX_WARNINGS, "warnings"),
        )
        for actual, maximum, field_name in limits:
            if actual > maximum:
                raise ExternalResearchEvidenceAdapterError(
                    f"Normalized {field_name} exceeds the external evidence boundary."
                )
