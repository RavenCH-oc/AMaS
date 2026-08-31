"""Offline policy tests for Google reverse-image evidence in resolution."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from pathlib import Path

from services.config_loader import load_bot_settings
from services.image_input import ImageInput
from services.search.entity_models import (
    EntityCandidate,
    EntityCandidateType,
    EntityResolutionStatus,
)
from services.search.entity_resolver import EntityResolver
from services.search.hybrid_image_search_router import HybridImageSearchRouter
from services.search.models import NormalizedSearchEvidence, SearchExecutionContext, SearchResultItem, SourceType
from services.search.reverse_image_evidence import build_reverse_image_evidence
from services.search.reverse_image_search_provider import (
    ReverseImageEntityHint,
    ReverseImageMatchingPage,
    ReverseImageSearchAvailability,
    ReverseImageSearchProvider,
    ReverseImageSearchResponse,
)
from services.search.visual_evidence_models import VisualEvidenceReport, VisualEvidenceStatus


ROOT = Path(__file__).resolve().parents[1]


def _settings():
    settings = load_bot_settings(ROOT / "config" / "bot_config.json")
    assert settings.search.image_research is not None
    return settings.search.image_research


def _report() -> VisualEvidenceReport:
    return VisualEvidenceReport(
        status=VisualEvidenceStatus.PARTIAL,
        visible_text_items=(),
        object_clues=(),
        distinctive_features=(),
        date_clues=(),
        visible_brand_candidates=(),
        visible_model_candidates=(),
        visible_version_candidates=(),
        image_count=1,
        evidence_summary="",
        uncertainty_notes=("No directly readable title.",),
        generated_at_utc=datetime.now(timezone.utc),
    )


def _candidate(
    name: str,
    candidate_type: EntityCandidateType = EntityCandidateType.UNKNOWN_NAMED_ENTITY,
    *,
    direct: bool = False,
) -> EntityCandidate:
    return EntityCandidate(
        candidate_id=f"candidate-{name.casefold().replace(' ', '-')}",
        candidate_type=candidate_type,
        canonical_name=name,
        aliases=(),
        originating_clue_ids=("reverse-result",),
        generation_source="search_result_title",
        initial_score=0.45 if not direct else 0.60,
        direct_text_support=direct,
        visual_feature_support=True,
        date_support=False,
        uncertainty_notes=(),
    )


def _response(
    name: str,
    *,
    full: int = 1,
    domains: tuple[str, ...] = ("one.example",),
    score: float = 0.90,
) -> ReverseImageSearchResponse:
    return ReverseImageSearchResponse(
        availability=ReverseImageSearchAvailability.AVAILABLE,
        provider_name="fake_google",
        entity_hints=(ReverseImageEntityHint(name, score, "web_entity"),),
        matching_pages=tuple(
            ReverseImageMatchingPage(
                f"https://{domain}/entry",
                f"{name} official entry",
                domain,
            )
            for domain in domains
        ),
        full_matching_images=tuple(
            f"https://images.example/full-{index}.jpg" for index in range(full)
        ),
    )


def _evidence_for(name: str) -> NormalizedSearchEvidence:
    now = datetime.now(timezone.utc)
    items = tuple(
        SearchResultItem(
            result_id=f"r{index}",
            title=f"{name} profile",
            url=f"https://brave-{index}.example/{index}",
            snippet=f"{name} is listed here.",
            source_domain=f"brave-{index}.example",
            published_at=None,
            retrieved_at_utc=now,
            rank=index,
            source_type=SourceType.NEWS,
            provider_name="fake_brave",
        )
        for index in (1, 2)
    )
    return NormalizedSearchEvidence(
        items=items,
        original_result_count=2,
        usable_result_count=2,
        duplicate_count=0,
        deduplicated_result_count=2,
        blocked_result_count=0,
        result_limit_rejected_count=0,
        query_count=1,
        source_domain_count=2,
        official_source_count=0,
        newest_published_at=None,
        evidence_character_count=sum(len(item.title) + len(item.snippet) for item in items),
    )


class _GenericHintProvider(ReverseImageSearchProvider):
    provider_name = "fake_google"

    @property
    def available(self) -> bool:
        return True

    async def search(
        self, image_bytes: bytes, media_type: str, max_results: int,
    ) -> ReverseImageSearchResponse:
        del image_bytes, media_type, max_results
        return ReverseImageSearchResponse(
            availability=ReverseImageSearchAvailability.AVAILABLE,
            provider_name=self.provider_name,
            entity_hints=(
                ReverseImageEntityHint("anime", 0.90, "web_entity"),
                ReverseImageEntityHint("game", 0.80, "best_guess_label"),
            ),
            visually_similar_images=("https://images.example/similar.jpg",),
        )


class ReverseImageEvidenceResolutionTests(unittest.IsolatedAsyncioTestCase):
    def _resolver(self) -> EntityResolver:
        return EntityResolver(_settings().entity_resolution)

    async def test_full_match_can_be_probable_when_brave_is_insufficient(self) -> None:
        router = HybridImageSearchRouter(
            _settings().reverse_image_search,
            _StaticResponseProvider(_response("Fixture Character")),
        )
        decision = router.decide(_report(), ())
        execution = await router.search_once(
            images=(ImageInput(
                data=b"image",
                media_type="image/jpeg",
                filename="fixture.jpg",
                source_message_id=1,
                source_author_id=2,
                source_attachment_id=3,
            ),),
            decision=decision,
            attempt=router.new_attempt(),
            request_id="reverse-full-match",
            fallback_reason="low_identifying_signal",
            context=SearchExecutionContext(
                "reverse-full-match", 1, 2, 3, datetime.now(timezone.utc)
            ),
        )
        candidate = execution.provisional_candidates[0]

        with self.assertLogs("services.search.entity_resolver", level="INFO") as logs:
            result = self._resolver().resolve(
                report=_report(),
                candidates=(candidate,),
                normalized_evidence=None,
                page_bundle=None,
                verified_candidate_evidence_pair_count=0,
                reverse_image_evidence=execution.evidence_bundle,
                request_id="reverse-full-match",
            )

        self.assertIs(result.status, EntityResolutionStatus.PROBABLE)
        self.assertEqual("reverse_image_evidence", result.final_resolution_basis)
        metadata = "\n".join(logs.output)
        self.assertIn("reverse_evidence_used_by_resolver=True", metadata)
        self.assertIn("final_resolution_basis=reverse_image_evidence", metadata)

    async def test_two_matching_page_domains_can_be_probable(self) -> None:
        candidate = _candidate("Fixture Work", EntityCandidateType.WORK_TITLE)
        bundle = build_reverse_image_evidence(
            _response(candidate.canonical_name, full=0, domains=("one.example", "two.example")),
            (candidate,),
        )

        result = self._resolver().resolve(
            report=_report(),
            candidates=(candidate,),
            normalized_evidence=None,
            page_bundle=None,
            verified_candidate_evidence_pair_count=0,
            reverse_image_evidence=bundle,
        )

        self.assertIs(result.status, EntityResolutionStatus.PROBABLE)

    async def test_only_generic_labels_or_similar_images_cannot_be_probable(self) -> None:
        router = HybridImageSearchRouter(
            _settings().reverse_image_search, _GenericHintProvider()
        )
        decision = router.decide(_report(), ())
        execution = await router.search_once(
            images=(ImageInput(
                data=b"image",
                media_type="image/jpeg",
                filename="fixture.jpg",
                source_message_id=1,
                source_author_id=2,
                source_attachment_id=3,
            ),),
            decision=decision,
            attempt=router.new_attempt(),
            request_id="generic-only",
            fallback_reason="low_identifying_signal",
            context=SearchExecutionContext(
                "generic-only", 1, 2, 3, datetime.now(timezone.utc)
            ),
        )

        self.assertEqual(execution.provisional_candidates, ())
        self.assertEqual(execution.evidence_bundle.candidates, ())

    async def test_google_and_candidate_relevant_brave_evidence_conflict_is_ambiguous(self) -> None:
        reverse_candidate = _candidate("Alpha Reverse")
        brave_candidate = _candidate("Zulu Brave", direct=True)
        bundle = build_reverse_image_evidence(_response(reverse_candidate.canonical_name), (reverse_candidate,))

        result = self._resolver().resolve(
            report=_report(),
            candidates=(reverse_candidate, brave_candidate),
            normalized_evidence=_evidence_for(brave_candidate.canonical_name),
            page_bundle=None,
            verified_candidate_evidence_pair_count=2,
            reverse_image_evidence=bundle,
        )

        self.assertIs(result.status, EntityResolutionStatus.AMBIGUOUS)

    async def test_reverse_character_hint_is_never_mapped_to_product(self) -> None:
        response = _response("Fixture Character")
        router = HybridImageSearchRouter(
            _settings().reverse_image_search,
            _StaticResponseProvider(response),
        )
        decision = router.decide(_report(), ())
        execution = await router.search_once(
            images=(ImageInput(
                data=b"image",
                media_type="image/jpeg",
                filename="fixture.jpg",
                source_message_id=1,
                source_author_id=2,
                source_attachment_id=3,
            ),),
            decision=decision,
            attempt=router.new_attempt(),
            request_id="character-role",
            fallback_reason="low_identifying_signal",
            context=SearchExecutionContext(
                "character-role", 1, 2, 3, datetime.now(timezone.utc)
            ),
        )

        self.assertEqual(1, len(execution.provisional_candidates))
        self.assertIs(
            execution.provisional_candidates[0].candidate_type,
            EntityCandidateType.CHARACTER_NAME,
        )
        self.assertIsNot(
            execution.provisional_candidates[0].candidate_type,
            EntityCandidateType.PRODUCT,
        )


class _StaticResponseProvider(ReverseImageSearchProvider):
    provider_name = "fake_google"

    def __init__(self, response: ReverseImageSearchResponse) -> None:
        self._response = response

    @property
    def available(self) -> bool:
        return True

    async def search(
        self, image_bytes: bytes, media_type: str, max_results: int,
    ) -> ReverseImageSearchResponse:
        del image_bytes, media_type, max_results
        return self._response
