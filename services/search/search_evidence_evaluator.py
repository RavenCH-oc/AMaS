"""Conservative, deterministic snippet-level evidence assessment."""

import re

from .models import (
    EvidenceAssessment, EvidenceLevel, NormalizedSearchEvidence, SearchDecision,
    SearchFreshness, SearchPlan, SourceType,
)


_WORD = re.compile(r"[a-z0-9]{2,}|[\u4e00-\u9fff]{2,}", re.IGNORECASE)


class SearchEvidenceEvaluator:
    def assess(
        self,
        decision: SearchDecision,
        plan: SearchPlan,
        evidence: NormalizedSearchEvidence,
    ) -> EvidenceAssessment:
        if not evidence.items:
            return EvidenceAssessment(False, EvidenceLevel.NONE, ("no_usable_results",), 0, 0, False, False, False)
        domains = {item.source_domain for item in evidence.items}
        entity_match = self._entity_match(plan, evidence)
        freshness_required = any(query.freshness is not None for query in plan.queries)
        date_match = not freshness_required or any(item.published_at is not None for item in evidence.items)
        official = any(item.source_type in {SourceType.OFFICIAL, SourceType.PRIMARY} for item in evidence.items)
        reason_codes: list[str] = []
        if not entity_match:
            reason_codes.append("entity_match_uncertain")
        if not date_match:
            reason_codes.append("freshness_date_unavailable")
        if entity_match and date_match and (official or len(domains) >= 2):
            level = EvidenceLevel.STRONG
        elif entity_match and date_match:
            level = EvidenceLevel.MODERATE
        else:
            level = EvidenceLevel.WEAK
        reason_codes.insert(0, f"snippet_{level.value}")
        return EvidenceAssessment(
            usable=True, evidence_level=level, reason_codes=tuple(reason_codes),
            usable_source_count=len(evidence.items), independent_domain_count=len(domains),
            official_source_present=official, date_match=date_match, entity_match=entity_match,
        )

    @staticmethod
    def _entity_match(plan: SearchPlan, evidence: NormalizedSearchEvidence) -> bool:
        query_tokens = {
            token.casefold() for query in plan.queries
            for token in _WORD.findall(query.text)
        }
        if not query_tokens:
            return False
        result_text = " ".join(
            f"{item.title} {item.snippet}".casefold() for item in evidence.items
        )
        return any(token in result_text for token in query_tokens)
