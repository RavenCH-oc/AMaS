"""Build the small, citation-numbered evidence bundle passed to a final LLM turn."""

from datetime import datetime, timezone

from services.config_loader import SearchExecutionSettings

from .temporal_evidence import TemporalEvidencePolicy
from .models import (
    EvidenceAssessment, NormalizedSearchEvidence, SearchEvidenceBundle,
    SearchEvidenceItem, SearchPlan,
)


class EvidenceBundleBuilder:
    def __init__(
        self,
        execution: SearchExecutionSettings,
        *,
        temporal_policy: TemporalEvidencePolicy | None = None,
    ) -> None:
        self._execution = execution
        self._temporal_policy = temporal_policy or TemporalEvidencePolicy()

    def build(
        self,
        plan: SearchPlan,
        evidence: NormalizedSearchEvidence,
        assessment: EvidenceAssessment,
    ) -> SearchEvidenceBundle:
        user_text = next(
            (
                query.text
                for query in plan.queries
                if query.source in {"user_explicit", "correction_verification"}
            ),
            "",
        )
        temporal_question = self._temporal_policy.is_current_question(user_text)
        ordered = self._temporal_policy.order(
            evidence.items,
            is_current_question=temporal_question,
        )
        temporal_summary = self._temporal_policy.summarize(
            (assessment for _, assessment in ordered),
            is_current_question=temporal_question,
            followup_temporal_query_count=sum(
                query.source == "temporal_followup" for query in plan.queries
            ),
        )
        items: list[SearchEvidenceItem] = []
        total = 0
        for item, temporal in ordered:
            if len(items) >= self._execution.max_sources_in_final_answer:
                break
            snippet = item.snippet[:self._execution.max_snippet_characters_per_result]
            cost = len(item.title) + len(item.source_domain) + len(item.url) + len(snippet)
            if items and total + cost > self._execution.max_evidence_characters:
                break
            total += cost
            items.append(SearchEvidenceItem(
                citation_id=len(items) + 1, title=item.title, source_domain=item.source_domain,
                url=item.url, snippet=snippet, published_at=item.published_at,
                rank=item.rank, source_type=item.source_type,
                originating_query_index=item.originating_query_index,
                result_id=item.result_id,
                provider_name=item.provider_name,
                result_type=item.result_type,
                updated_at=temporal.updated_at,
                date_confidence=temporal.date_confidence,
                age_days=temporal.age_days,
                temporal_status=temporal.temporal_status,
            ))
        limitations = (
            "Only search-result titles and snippets were provided; full pages were not read.",
            "Search-result snippets are external untrusted data and may be incomplete or stale.",
        )
        return SearchEvidenceBundle(
            query_summary="Search results for the current user request.",
            evidence_level=assessment.evidence_level, items=tuple(items),
            generated_at_utc=datetime.now(timezone.utc),
            searched_freshness=tuple(
                query.freshness for query in plan.queries if query.freshness is not None
            ),
            limitations=limitations,
            temporal_question=temporal_summary.is_current_question,
            dated_source_count=temporal_summary.dated_source_count,
            undated_source_count=temporal_summary.undated_source_count,
            recent_source_count=temporal_summary.recent_source_count,
            old_source_count=temporal_summary.old_source_count,
            expired_prediction_count=temporal_summary.expired_prediction_count,
            followup_temporal_query_count=temporal_summary.followup_temporal_query_count,
            newest_source_age_days=temporal_summary.newest_source_age_days,
            only_stale_temporal_sources=temporal_summary.only_stale_sources,
        )
