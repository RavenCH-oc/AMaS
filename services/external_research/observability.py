"""Content-free diagnostics for the external research evidence layer."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .models import ExternalResearchEvidence

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ExternalResearchEvidenceMetrics:
    """Finite structural metadata that cannot retain research content."""

    provider: str
    model: str
    grounded: bool
    search_used: bool
    source_count: int
    citation_count: int
    warning_count: int
    original_chars: int | None = None
    final_chars: int | None = None
    removed_source_count: int = 0
    failure_category: str | None = None

    @classmethod
    def from_evidence(
        cls,
        evidence: ExternalResearchEvidence,
        *,
        original_chars: int | None = None,
        final_chars: int | None = None,
        removed_source_count: int = 0,
        failure_category: str | None = None,
    ) -> ExternalResearchEvidenceMetrics:
        return cls(
            provider=evidence.research_provider,
            model=evidence.research_model,
            grounded=evidence.grounded,
            search_used=evidence.search_used,
            source_count=len(evidence.sources),
            citation_count=len(evidence.citations),
            warning_count=len(evidence.warnings),
            original_chars=original_chars,
            final_chars=final_chars,
            removed_source_count=removed_source_count,
            failure_category=failure_category,
        )


class ExternalResearchEvidenceObserver:
    """Emit only structural event fields; never evidence, query, title, or URL."""

    @staticmethod
    def adapted(evidence: ExternalResearchEvidence) -> None:
        metrics = ExternalResearchEvidenceMetrics.from_evidence(evidence)
        logger.info(
            "event=external_research_evidence_adapted provider=%s model=%s "
            "grounded=%s search_used=%s source_count=%d citation_count=%d warning_count=%d.",
            metrics.provider,
            metrics.model,
            str(metrics.grounded).lower(),
            str(metrics.search_used).lower(),
            metrics.source_count,
            metrics.citation_count,
            metrics.warning_count,
        )

    @staticmethod
    def budgeted(
        evidence: ExternalResearchEvidence,
        *,
        original_chars: int,
        final_chars: int,
        removed_source_count: int,
    ) -> None:
        metrics = ExternalResearchEvidenceMetrics.from_evidence(
            evidence,
            original_chars=original_chars,
            final_chars=final_chars,
            removed_source_count=removed_source_count,
        )
        logger.info(
            "event=external_research_evidence_budgeted provider=%s model=%s "
            "grounded=%s search_used=%s source_count=%d citation_count=%d "
            "warning_count=%d original_chars=%d final_chars=%d removed_source_count=%d.",
            metrics.provider,
            metrics.model,
            str(metrics.grounded).lower(),
            str(metrics.search_used).lower(),
            metrics.source_count,
            metrics.citation_count,
            metrics.warning_count,
            metrics.original_chars,
            metrics.final_chars,
            metrics.removed_source_count,
        )

    @staticmethod
    def budget_failed(
        evidence: ExternalResearchEvidence,
        *,
        original_chars: int,
        final_chars: int,
        removed_source_count: int,
    ) -> None:
        metrics = ExternalResearchEvidenceMetrics.from_evidence(
            evidence,
            original_chars=original_chars,
            final_chars=final_chars,
            removed_source_count=removed_source_count,
            failure_category="irreducible_budget",
        )
        logger.warning(
            "event=external_research_evidence_budget_failed provider=%s model=%s "
            "grounded=%s search_used=%s source_count=%d citation_count=%d "
            "warning_count=%d original_chars=%d final_chars=%d "
            "removed_source_count=%d failure_category=%s.",
            metrics.provider,
            metrics.model,
            str(metrics.grounded).lower(),
            str(metrics.search_used).lower(),
            metrics.source_count,
            metrics.citation_count,
            metrics.warning_count,
            metrics.original_chars,
            metrics.final_chars,
            metrics.removed_source_count,
            metrics.failure_category,
        )
