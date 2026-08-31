"""Construct a finite, direct-evidence-only search plan for entity candidates."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from services.config_loader import EntityResolutionSettings, SearchPolicySettings

from .entity_models import CandidateSearchPlan, EntityCandidate, EntityCandidateType
from .models import SearchFreshness, SearchQuery


_WORK_TITLE_TYPES = frozenset({
    EntityCandidateType.GAME_TITLE,
    EntityCandidateType.WORK_TITLE,
    EntityCandidateType.SOFTWARE_TITLE,
})


@dataclass(frozen=True, slots=True)
class CandidateQueryPlanDiagnostics:
    """Content-free facts about direct-evidence query anchoring."""

    query_anchor_type_counts: tuple[tuple[str, int], ...]
    unanchored_query_rejected_count: int
    query_primary_anchor_role_counts: tuple[tuple[str, int], ...]
    developer_only_query_rejected_count: int
    query_token_count_buckets: tuple[tuple[str, int], ...]
    quoted_query_count: int


class CandidateSearchPlanner:
    def __init__(self, policy: SearchPolicySettings, resolution: EntityResolutionSettings) -> None:
        self._policy = policy
        self._resolution = resolution

    def build(
        self, *, user_query: str, candidates: tuple[EntityCandidate, ...], recent: bool,
        locale: str | None = None, allow_reverse_image_candidates: bool = False,
    ) -> CandidateSearchPlan:
        plan, _ = self.build_with_diagnostics(
            user_query=user_query, candidates=candidates, recent=recent, locale=locale,
            allow_reverse_image_candidates=allow_reverse_image_candidates,
        )
        return plan

    def build_with_diagnostics(
        self, *, user_query: str, candidates: tuple[EntityCandidate, ...], recent: bool,
        locale: str | None = None, allow_reverse_image_candidates: bool = False,
    ) -> tuple[CandidateSearchPlan, CandidateQueryPlanDiagnostics]:
        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("user_query must be non-blank.")
        high_confidence = tuple(
            candidate for candidate in candidates
            if (
                candidate.direct_text_support
                and candidate.initial_score >= self._resolution.minimum_candidate_score
            ) or (
                allow_reverse_image_candidates
                and candidate.generation_source == "search_result_title"
                and candidate.initial_score >= 0.40
            )
        )
        freshness = SearchFreshness.MONTH if recent else None
        candidates_by_query: list[tuple[str, str, str]] = []
        work_titles = tuple(
            candidate for candidate in high_confidence
            if candidate.candidate_type in _WORK_TITLE_TYPES
        )
        unanchored_query_rejected_count = 0
        developer_only_query_rejected_count = 0
        if work_titles:
            # Title-screen queries are deliberately short.  They are anchored
            # only by observed canonical/alias work titles; user wording,
            # screen labels, object clues, and studio marks cannot displace it.
            primary_title = work_titles[0]
            canonical = _bounded(
                primary_title.canonical_name, self._policy.max_query_characters
            )
            candidates_by_query.append((
                canonical,
                "image_visible_clue",
                "work_title_canonical",
            ))
            for alias in primary_title.aliases:
                bounded_alias = _bounded(alias, self._policy.max_query_characters)
                candidates_by_query.append((
                    bounded_alias,
                    "image_visible_clue",
                    "work_title_alias",
                ))
                candidates_by_query.append((
                    _bounded(
                        f"{canonical} {bounded_alias}",
                        self._policy.max_query_characters,
                    ),
                    "image_visible_clue",
                    "work_title_canonical_alias",
                ))
            unanchored_query_rejected_count = 1
        else:
            candidates_by_query.append((
                _bounded(user_query, self._policy.max_query_characters), "user_explicit", "user_explicit"
            ))
        for candidate in high_confidence:
            if work_titles:
                if candidate.candidate_type not in _WORK_TITLE_TYPES:
                    # Once directly visible title evidence exists, a region,
                    # UI label, or studio mark may not create its own query.
                    unanchored_query_rejected_count += 1
                    if candidate.candidate_type is EntityCandidateType.ORGANIZATION:
                        developer_only_query_rejected_count += 1
                # The primary title and its aliases were already emitted as
                # bounded short queries above; do not re-add quoted variants.
                continue
            quoted = _quoted(candidate.canonical_name)
            anchor_type = (
                "work_title_canonical"
                if candidate.candidate_type in _WORK_TITLE_TYPES
                else (
                    "developer_studio"
                    if candidate.candidate_type is EntityCandidateType.ORGANIZATION
                    else "image_visible_clue"
                )
            )
            candidates_by_query.append((quoted, "image_visible_clue", anchor_type))
            if self._resolution.max_queries_per_candidate >= 2:
                if candidate.candidate_type in _WORK_TITLE_TYPES:
                    suffix = " official game" if not recent else " official latest game news"
                elif candidate.candidate_type is EntityCandidateType.ORGANIZATION:
                    suffix = " official studio" if not recent else " official studio news"
                else:
                    suffix = " official specifications" if not recent else " official latest specifications"
                candidates_by_query.append((
                    _bounded(f"{quoted}{suffix}", self._policy.max_query_characters),
                    "image_visible_clue",
                    anchor_type,
                ))
        queries: list[SearchQuery] = []
        query_anchor_types: list[str] = []
        query_anchor_roles: list[str] = []
        seen: set[str] = set()
        for text, source, anchor_type in candidates_by_query:
            key = " ".join(text.split()).casefold()
            if not key or key in seen:
                continue
            seen.add(key)
            queries.append(SearchQuery(
                query_id=f"iq{len(queries) + 1}", text=text, source=source,
                priority=len(queries) + 1, language=locale, freshness=freshness,
            ))
            query_anchor_types.append(anchor_type)
            query_anchor_roles.append(_anchor_role(anchor_type))
            if len(queries) >= self._policy.max_query_count:
                break
        requirements = ["direct_visual_text_required"]
        if recent:
            requirements.extend(("recent_entity", "official_or_independent_sources"))
        plan = CandidateSearchPlan(
            base_user_query=_bounded(user_query, 2_000), candidates=high_confidence,
            queries=tuple(queries), verification_requirements=tuple(requirements),
            freshness=freshness, requires_multiple_sources=recent,
        )
        return plan, CandidateQueryPlanDiagnostics(
            query_anchor_type_counts=tuple(sorted(
                Counter(query_anchor_types).items()
            )),
            unanchored_query_rejected_count=unanchored_query_rejected_count,
            query_primary_anchor_role_counts=tuple(sorted(
                Counter(query_anchor_roles).items()
            )),
            developer_only_query_rejected_count=developer_only_query_rejected_count,
            query_token_count_buckets=tuple(sorted(
                Counter(_query_token_bucket(text) for text in (query.text for query in queries)).items()
            )),
            quoted_query_count=sum(
                1 for query in queries if '"' in query.text
            ),
        )


def _quoted(value: str) -> str:
    return '"' + value.replace('"', r'\"') + '"'


def _bounded(value: str, maximum: int) -> str:
    return " ".join(value.split())[:maximum].strip()


def _anchor_role(anchor_type: str) -> str:
    if anchor_type.startswith("work_title"):
        return "game_or_work_title"
    if anchor_type == "image_visible_clue":
        return "visible_entity"
    if anchor_type == "developer_studio":
        return "developer_or_studio"
    return "user_query"


def _query_token_bucket(value: str) -> str:
    count = len(value.split())
    if count <= 2:
        return "1_2"
    if count <= 4:
        return "3_4"
    if count <= 8:
        return "5_8"
    return "9_plus"
