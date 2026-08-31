"""Build a bounded final prompt bundle without retaining research scratch state."""

from __future__ import annotations

from services.config_loader import ImageResearchFinalAnswerSettings

from .entity_models import (
    EntityResolutionResult, FinalImageResearchBundle, VisualWebConsistencyAssessment,
)
from .page_models import PageEvidenceBundle
from .visual_evidence_models import VisualEvidenceReport


class FinalImageResearchBundleBuilder:
    def __init__(self, settings: ImageResearchFinalAnswerSettings) -> None:
        self._settings = settings

    def build(
        self, *, report: VisualEvidenceReport, resolution: EntityResolutionResult,
        consistency: VisualWebConsistencyAssessment, page_bundle: PageEvidenceBundle | None,
    ) -> FinalImageResearchBundle:
        facts = tuple(
            f"圖片{item.source_image_index + 1}（{item.region_hint}）中可見：{item.text}"
            for item in report.visible_text_items if item.directly_visible
        )
        text_facts = tuple(dict.fromkeys(
            item.normalized_text.strip()
            for item in report.visible_text_items
            if item.directly_visible and item.normalized_text.strip()
        ))
        object_facts = tuple(dict.fromkeys(
            item.visible_description.strip()
            for item in report.object_clues
            if item.directly_visible and item.visible_description.strip()
        ))
        feature_facts = tuple(dict.fromkeys(
            item.description.strip()
            for item in report.distinctive_features
            if item.description.strip()
        ))
        passages = () if page_bundle is None else page_bundle.passages
        preferred_ids = set((*resolution.supporting_passage_ids, *resolution.contradicting_passage_ids))
        selected = tuple(item for item in passages if item.passage_id in preferred_ids)
        # Do not fill a final image-research prompt with unrelated fetched
        # passages when no passage supports or contradicts this candidate.
        # Absence of candidate-relevant evidence is not negative evidence.
        selected = selected[:self._settings.max_passages]
        selected_ids = {item.citation_source_id for item in selected}
        sources = () if page_bundle is None else tuple(
            source for source in page_bundle.sources if source.citation_source_id in selected_ids
        )[:self._settings.max_sources]
        source_ids = {source.citation_source_id for source in sources}
        selected = tuple(item for item in selected if item.citation_source_id in source_ids)
        contradicted = tuple(item for item in selected if item.passage_id in resolution.contradicting_passage_ids)
        supported = tuple(item for item in selected if item.passage_id not in resolution.contradicting_passage_ids)
        candidate_summaries = tuple(
            candidate.candidate.canonical_name
            for candidate in resolution.ranked_candidates[:3]
        )
        limitations = list(report.uncertainty_notes)
        limitations.extend(resolution.unresolved_reasons)
        limitations.extend(consistency.warnings)
        return FinalImageResearchBundle(
            visual_evidence_summary=report.evidence_summary,
            directly_visible_facts=facts,
            unresolved_visual_items=report.uncertainty_notes,
            resolution_status=resolution.status,
            confirmed_entity_name=(
                resolution.confirmed_candidate.canonical_name
                if resolution.confirmed_candidate is not None else None
            ),
            candidate_summaries=candidate_summaries,
            consistency_level=consistency.consistency_level,
            supporting_passages=supported,
            contradicting_passages=contradicted,
            limitations=tuple(dict.fromkeys(limitations)), citation_sources=sources,
            directly_visible_text_facts=text_facts,
            directly_visible_object_facts=object_facts,
            directly_visible_feature_facts=feature_facts,
        )
