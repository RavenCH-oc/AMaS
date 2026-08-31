"""Bounded, deterministic normalization and deduplication for request-RAM results."""

from dataclasses import replace
from datetime import datetime

from services.config_loader import SearchExecutionSettings, SearchSourcePreferences

from .models import NormalizedSearchEvidence, SearchResponse, SearchResultItem, SourceType
from .source_classifier import SourceClassifier


class SearchResultNormalizer:
    def __init__(
        self,
        execution: SearchExecutionSettings,
        source_preferences: SearchSourcePreferences,
        *,
        max_total_results: int | None = None,
    ) -> None:
        self._execution = execution
        self._classifier = SourceClassifier(source_preferences)
        self._max_total_results_value = max_total_results or execution.max_sources_in_final_answer
        if type(self._max_total_results_value) is not int or self._max_total_results_value <= 0:
            raise ValueError("max_total_results must be positive.")

    def normalize(self, responses: tuple[SearchResponse, ...]) -> NormalizedSearchEvidence:
        """Keep response/query order, filter unsafe preferences, then bound total evidence."""
        original_count = sum(len(response.items) for response in responses)
        accepted: list[SearchResultItem] = []
        seen_urls: set[str] = set()
        seen_domain_titles: set[tuple[str, str]] = set()
        duplicate_count = 0
        blocked_result_count = 0
        for query_index, response in enumerate(responses, start=1):
            for item in response.items:
                if self._classifier.is_blocked(item.source_domain):
                    blocked_result_count += 1
                    continue
                canonical_url = item.url
                title_key = _normalize_title(item.title)
                duplicate_key = (item.source_domain, title_key)
                if canonical_url in seen_urls or duplicate_key in seen_domain_titles:
                    duplicate_count += 1
                    continue
                seen_urls.add(canonical_url)
                seen_domain_titles.add(duplicate_key)
                accepted.append(replace(
                    item,
                    snippet=item.snippet[:self._execution.max_snippet_characters_per_result],
                    source_type=self._classifier.classify(item.source_domain, item.url),
                    originating_query_index=query_index,
                ))

        # Stable partition: retain API/query rank for normal sources and place only
        # configured low-quality domains after them.  No model ranking occurs.
        deduplicated_result_count = len(accepted)
        accepted = [
            *[item for item in accepted if not self._classifier.is_low_quality(item.source_domain)],
            *[item for item in accepted if self._classifier.is_low_quality(item.source_domain)],
        ]
        result_limit_rejected_count = max(0, len(accepted) - self._max_total_results)
        accepted = accepted[:self._max_total_results]
        domains = {item.source_domain for item in accepted}
        dates = [item.published_at for item in accepted if item.published_at is not None]
        evidence_characters = sum(len(item.title) + len(item.snippet) for item in accepted)
        return NormalizedSearchEvidence(
            items=tuple(accepted), original_result_count=original_count,
            usable_result_count=len(accepted), duplicate_count=duplicate_count,
            deduplicated_result_count=deduplicated_result_count,
            blocked_result_count=blocked_result_count,
            result_limit_rejected_count=result_limit_rejected_count,
            query_count=len(responses), source_domain_count=len(domains),
            official_source_count=sum(item.source_type is SourceType.OFFICIAL for item in accepted),
            newest_published_at=max(dates) if dates else None,
            evidence_character_count=evidence_characters,
        )

    @property
    def _max_total_results(self) -> int:
        # The provider config caps collection; execution caps model-facing evidence.
        return self._max_total_results_value


def _normalize_title(title: str) -> str:
    return " ".join(title.casefold().split())
