"""Request-local evidence distilled from reverse-image search responses.

The bundle intentionally contains only bounded counts, source kinds, and
candidate keys.  It never makes a visually-similar page a citation or a final
claim; the entity resolver decides whether the evidence is sufficient.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .entity_models import EntityCandidate
from .reverse_image_search_provider import ReverseImageSearchResponse


_SOURCE_KINDS = frozenset({
    "best_guess_label",
    "web_entity",
    "matching_page_title",
})


def _key(value: str) -> str:
    return " ".join(re.sub(r"[^\w\s]+", " ", value.casefold()).split())


def _candidate_matches_text(candidate: EntityCandidate, value: str | None) -> bool:
    if not value:
        return False
    text = _key(value)
    return any(
        name and name in text
        for name in (_key(candidate.canonical_name), *(_key(alias) for alias in candidate.aliases))
    )


@dataclass(frozen=True, slots=True)
class ReverseImageCandidateEvidence:
    """Aggregated Google Web Detection signals for one candidate key."""

    candidate_key: str
    candidate_source_types: tuple[str, ...]
    google_entity_score: float | None
    matching_page_count: int
    matching_source_domain_count: int
    full_match_count: int
    partial_match_count: int
    similar_match_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_key, str) or not self.candidate_key:
            raise ValueError("candidate_key must be non-blank.")
        if not isinstance(self.candidate_source_types, tuple) or not self.candidate_source_types:
            raise TypeError("candidate_source_types must be a non-empty tuple.")
        if not set(self.candidate_source_types).issubset(_SOURCE_KINDS):
            raise ValueError("candidate_source_types contains an unsupported value.")
        if self.google_entity_score is not None and (
            type(self.google_entity_score) not in (int, float)
            or not 0 <= float(self.google_entity_score) <= 1
        ):
            raise ValueError("google_entity_score must be from 0 through 1 or None.")
        for field_name in (
            "matching_page_count",
            "matching_source_domain_count",
            "full_match_count",
            "partial_match_count",
            "similar_match_count",
        ):
            value = getattr(self, field_name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field_name} must be non-negative.")

    @property
    def supports_probable_resolution(self) -> bool:
        """Apply the bounded reverse-image evidence policy, never confirmation."""
        return (
            self.matching_source_domain_count >= 2
            or (
                self.full_match_count >= 1
                and (
                    self.matching_page_count >= 1
                    or (self.google_entity_score or 0.0) >= 0.75
                )
            )
        )


@dataclass(frozen=True, slots=True)
class ReverseImageEvidenceBundle:
    """Bounded non-citation evidence attached to a single image request."""

    candidates: tuple[ReverseImageCandidateEvidence, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.candidates, tuple) or not all(
            isinstance(item, ReverseImageCandidateEvidence)
            for item in self.candidates
        ):
            raise TypeError("candidates must contain ReverseImageCandidateEvidence values.")
        if len({item.candidate_key for item in self.candidates}) != len(self.candidates):
            raise ValueError("Reverse-image candidate evidence keys must be unique.")

    def evidence_for(self, candidate: EntityCandidate) -> ReverseImageCandidateEvidence | None:
        candidate_keys = {
            _key(candidate.canonical_name),
            *(_key(alias) for alias in candidate.aliases),
        }
        return next(
            (item for item in self.candidates if item.candidate_key in candidate_keys),
            None,
        )

    @property
    def probable_candidate_count(self) -> int:
        return sum(item.supports_probable_resolution for item in self.candidates)

    @property
    def full_match_supported_candidate_count(self) -> int:
        return sum(
            item.full_match_count > 0
            and (
                item.matching_page_count > 0
                or (item.google_entity_score or 0.0) >= 0.75
            )
            for item in self.candidates
        )

    @property
    def matching_domain_consensus_count(self) -> int:
        return sum(
            item.matching_source_domain_count >= 2 for item in self.candidates
        )


def build_reverse_image_evidence(
    response: ReverseImageSearchResponse,
    candidates: tuple[EntityCandidate, ...],
) -> ReverseImageEvidenceBundle:
    """Link provider-normalized metadata to candidates without exposing URLs."""
    evidence: list[ReverseImageCandidateEvidence] = []
    for candidate in candidates:
        source_types: set[str] = set()
        entity_scores: list[float] = []
        for hint in response.entity_hints:
            if not _candidate_matches_text(candidate, hint.name):
                continue
            source_types.add(hint.source_kind)
            if hint.source_kind == "web_entity":
                entity_scores.append(float(hint.score))
        matching_domains: set[str] = set()
        matching_page_count = 0
        for page in response.matching_pages:
            if _candidate_matches_text(candidate, page.page_title):
                source_types.add("matching_page_title")
                matching_page_count += 1
                matching_domains.add(page.source_domain.casefold())
        if not source_types:
            continue
        evidence.append(ReverseImageCandidateEvidence(
            candidate_key=_key(candidate.canonical_name),
            candidate_source_types=tuple(sorted(source_types)),
            google_entity_score=max(entity_scores) if entity_scores else None,
            matching_page_count=matching_page_count,
            matching_source_domain_count=len(matching_domains),
            full_match_count=len(response.full_matching_images),
            partial_match_count=len(response.partial_matching_images),
            similar_match_count=len(response.visually_similar_images),
        ))
    return ReverseImageEvidenceBundle(tuple(evidence))
