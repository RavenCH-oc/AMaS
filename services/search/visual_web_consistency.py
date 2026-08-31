"""Compare explicit visual facts with supplied page passages without rewriting either."""

from __future__ import annotations

from .entity_models import ConsistencyLevel, EntityResolutionResult, VisualWebConsistencyAssessment
from .page_models import PageEvidenceBundle
from .visual_evidence_models import VisualEvidenceReport


class VisualWebConsistencyEvaluator:
    def assess(
        self, *, report: VisualEvidenceReport, resolution: EntityResolutionResult,
        page_bundle: PageEvidenceBundle | None,
    ) -> VisualWebConsistencyAssessment:
        if page_bundle is None:
            return VisualWebConsistencyAssessment(False, ConsistencyLevel.NONE, (), (), (), (), ("No fetched page evidence is available.",))
        matched: list[str] = []
        mappings: list[tuple[str, str]] = []
        text = tuple(item for item in report.visible_text_items if item.directly_visible)
        passages = tuple(page_bundle.passages)
        for item in text:
            found = next((passage for passage in passages if item.normalized_text.casefold() in passage.text.casefold()), None)
            if found is not None:
                fact = f"圖片{item.source_image_index + 1}中可見文字"
                matched.append(fact)
                mappings.append((fact, found.passage_id))
        conflicting: list[str] = []
        if resolution.status.value == "rejected":
            conflicting.append("可見型號或版本與候選頁面內容不一致")
        if conflicting:
            level = ConsistencyLevel.CONFLICTING
            consistent = False
        elif len(matched) >= 2:
            level = ConsistencyLevel.STRONG
            consistent = True
        elif matched:
            level = ConsistencyLevel.MODERATE
            consistent = True
        else:
            level = ConsistencyLevel.NONE
            consistent = False
        return VisualWebConsistencyAssessment(
            consistent, level, tuple(matched), tuple(conflicting), (), tuple(mappings),
            (() if matched or conflicting else ("Page text does not mention direct visual facts; this is not a conflict.",)),
        )
