"""Routing regressions for the optional SerpApi Lens image-research backends."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from services.image_input import ImageInput
from services.search.image_research_backend import (
    ImageResearchEvidence,
    ImageResearchRequest,
    ImageResearchResult,
)
from services.search.hybrid_image_search_router import IdentifyingSignalAssessment
from services.search.lens_result_consensus_resolver import LensConsensusResult
from services.search.models import SearchExecutionContext
from services.search.serpapi_lens_models import SerpApiLensResult
from services.search.serpapi_lens_request_coordinator import SerpApiLensExecution
from services.search.serpapi_lens_image_research_backend import (
    HybridLensImageResearchBackend,
    SerpApiLensImageResearchBackend,
)


def _request() -> ImageResearchRequest:
    return ImageResearchRequest(
        user_text="Who is this?",
        images=(ImageInput(
            filename="fixture.png",
            media_type="image/png",
            data=b"fixture-image",
            source_message_id=1,
            source_author_id=2,
            source_attachment_id=3,
            source_url="https://cdn.example.test/image.png",
        ),),
        context=SearchExecutionContext(
            request_id="lens-request",
            guild_id=1,
            channel_id=2,
            user_id=3,
            started_at_utc=datetime.now(timezone.utc),
        ),
        is_reply_to_assistant=False,
        reply_image_count=0,
    )


def _current_result(
    status: str,
    *,
    entity_name: str | None = None,
    answer_basis: str = "none",
) -> ImageResearchResult:
    return ImageResearchResult(
        status=status,
        entity_name=entity_name,
        entity_type=None,
        aliases=(),
        confidence=0.0,
        evidence=ImageResearchEvidence(None, None, None),
        citations=(),
        answer_basis=answer_basis,
        provider_name="current_pipeline",
        preparation=None,
    )


def _lens_result(*, available: bool = True) -> SerpApiLensResult:
    if not available:
        return SerpApiLensResult.unavailable(reason="missing_api_key")
    return SerpApiLensResult(
        search_status="success",
        search_id="fixture",
        duration_ms=3,
        raw_visual_match_count=3,
        provider_available=True,
        search_invoked=True,
    )


def _consensus(status: str = "probable") -> LensConsensusResult:
    return LensConsensusResult(
        status=status,
        entity_name="Iris Nova" if status != "insufficient" else None,
        entity_type="character" if status != "insufficient" else None,
        work_name="Orbit Legends" if status != "insufficient" else None,
        aliases=(),
        work_aliases=(),
        supporting_result_positions=(1, 2, 3) if status != "insufficient" else (),
        supporting_domains=("one.example", "two.example") if status != "insufficient" else (),
        confidence_score=0.75 if status != "insufficient" else 0.0,
        evidence_summary="fixture",
        raw_candidate_count=1,
        validated_candidate_count=1,
        winner_support_count=3 if status != "insufficient" else 0,
        winner_domain_count=2 if status != "insufficient" else 0,
    )


class _CurrentBackend:
    def __init__(self, result: ImageResearchResult) -> None:
        self.result = result
        self.calls = 0

    async def research(self, request: ImageResearchRequest) -> ImageResearchResult:
        del request
        self.calls += 1
        return self.result


class _IntentCurrentBackend(_CurrentBackend):
    def __init__(self, result: ImageResearchResult, intent: str) -> None:
        super().__init__(result)
        self._intent = intent

    def image_research_intent(self, _request: ImageResearchRequest) -> str:
        return self._intent


class _VisualCurrentBackend(_CurrentBackend):
    def __init__(
        self,
        result: ImageResearchResult,
        signals: IdentifyingSignalAssessment,
    ) -> None:
        super().__init__(result)
        self._signals = signals
        self.extraction_calls = 0
        self.continuation_calls = 0

    async def extract_visual_evidence(self, _request: ImageResearchRequest):
        self.extraction_calls += 1
        return object(), object()

    def assess_visual_signals(self, _report: object) -> IdentifyingSignalAssessment:
        return self._signals

    async def research_with_visual_evidence(
        self, request: ImageResearchRequest, _visual_evidence: object,
    ) -> ImageResearchResult:
        self.continuation_calls += 1
        return await self.research(request)

    def image_research_intent(self, _request: ImageResearchRequest) -> str:
        return "external_identification"


def _signals(*, score: int, strong: bool = False) -> IdentifyingSignalAssessment:
    return IdentifyingSignalAssessment(
        score=score,
        score_bucket="4_plus" if score >= 4 else "1_3" if score >= 1 else "0_or_less",
        clear_identity_count=1 if strong else 0,
        weak_character_name_count=0,
        brand_or_studio_count=0,
        logo_or_event_count=0,
        generic_text_only=False,
        generic_visual_only=False,
        no_searchable_text=False,
        strong_direct_identity=strong,
    )


class _Coordinator:
    def __init__(
        self,
        result: SerpApiLensResult,
        *,
        quota_decision: str | None = None,
    ) -> None:
        self.result = result
        self.quota_decision = quota_decision
        self.calls = 0
        self.images: list[ImageInput] = []

    async def search_once(self, **kwargs) -> SerpApiLensExecution:
        image = kwargs["image"]
        assert isinstance(image, ImageInput)
        self.images.append(image)
        self.calls += 1
        return SerpApiLensExecution(
            result=self.result,
            invoked=self.result.search_invoked,
            quota_decision=(
                self.quota_decision
                or ("committed" if self.result.search_invoked else "provider_unavailable")
            ),
            route_reason="fixture",
        )


class _ConsensusResolver:
    def __init__(self, result: LensConsensusResult) -> None:
        self.result = result
        self.calls = 0

    async def resolve(self, *args, **kwargs) -> LensConsensusResult:
        del args, kwargs
        self.calls += 1
        return self.result


class SerpApiLensImageResearchBackendTests(unittest.IsolatedAsyncioTestCase):
    async def test_serpapi_probable_returns_bounded_consensus_answer_once(self) -> None:
        current = _CurrentBackend(_current_result("ambiguous"))
        coordinator = _Coordinator(_lens_result())
        resolver = _ConsensusResolver(_consensus())
        backend = SerpApiLensImageResearchBackend(
            current_backend=current,
            lens_coordinator=coordinator,  # type: ignore[arg-type]
            consensus_resolver=resolver,  # type: ignore[arg-type]
        )

        result = await backend.research(_request())

        self.assertEqual("probable", result.status)
        self.assertEqual("serpapi_lens", result.provider_name)
        self.assertEqual("serpapi_lens_consensus", result.answer_basis)
        self.assertIn("Iris Nova", result.direct_response_text or "")
        self.assertNotIn("one.example", result.direct_response_text or "")
        self.assertEqual(1, coordinator.calls)
        self.assertEqual(1, resolver.calls)
        self.assertEqual(0, current.calls)

    async def test_unavailable_serpapi_falls_back_to_current_backend(self) -> None:
        current = _CurrentBackend(_current_result("ambiguous"))
        coordinator = _Coordinator(_lens_result(available=False))
        backend = SerpApiLensImageResearchBackend(
            current_backend=current,
            lens_coordinator=coordinator,  # type: ignore[arg-type]
            consensus_resolver=_ConsensusResolver(_consensus()),  # type: ignore[arg-type]
        )

        result = await backend.research(_request())

        self.assertIs(result, current.result)
        self.assertEqual(1, coordinator.calls)
        self.assertEqual(1, current.calls)

    async def test_serpapi_quota_fallback_logs_current_pipeline_as_the_final_backend(self) -> None:
        current = _CurrentBackend(_current_result("ambiguous"))
        quota_result = SerpApiLensResult(
            search_status="unavailable",
            search_id=None,
            duration_ms=0,
            provider_available=True,
            search_invoked=False,
            error_category="quota_exceeded",
            unavailable_reason="user_daily_limit_exceeded",
        )
        backend = SerpApiLensImageResearchBackend(
            current_backend=current,
            lens_coordinator=_Coordinator(
                quota_result,
                quota_decision="user_daily_limit_exceeded",
            ),  # type: ignore[arg-type]
            consensus_resolver=_ConsensusResolver(_consensus()),  # type: ignore[arg-type]
        )

        with self.assertLogs(
            "services.search.serpapi_lens_image_research_backend", level="INFO"
        ) as logs:
            result = await backend.research(_request())

        self.assertIs(result, current.result)
        rendered = "\n".join(logs.output)
        self.assertIn("requested_backend=serpapi_lens", rendered)
        self.assertIn("effective_backend=current_pipeline", rendered)
        self.assertIn("final_backend_used=current_pipeline", rendered)
        self.assertIn("backend_fallback_applied=True", rendered)
        self.assertIn("backend_fallback_reason=serpapi_quota_exceeded", rendered)

    async def test_non_entity_image_intents_never_call_lens(self) -> None:
        for intent in ("visible_description", "text_reading", "component_inspection"):
            with self.subTest(intent=intent):
                current = _IntentCurrentBackend(_current_result("probable"), intent)
                coordinator = _Coordinator(_lens_result())
                backend = SerpApiLensImageResearchBackend(
                    current_backend=current,
                    lens_coordinator=coordinator,  # type: ignore[arg-type]
                    consensus_resolver=_ConsensusResolver(_consensus()),  # type: ignore[arg-type]
                )

                result = await backend.research(_request())

                self.assertIs(result, current.result)
                self.assertEqual(1, current.calls)
                self.assertEqual(0, coordinator.calls)

    async def test_hybrid_keeps_current_probable_without_serpapi(self) -> None:
        current = _CurrentBackend(_current_result("probable"))
        coordinator = _Coordinator(_lens_result())
        backend = HybridLensImageResearchBackend(
            current_backend=current,
            lens_coordinator=coordinator,  # type: ignore[arg-type]
            consensus_resolver=_ConsensusResolver(_consensus()),  # type: ignore[arg-type]
        )

        result = await backend.research(_request())

        self.assertIs(result, current.result)
        self.assertEqual(1, current.calls)
        self.assertEqual(0, coordinator.calls)

    async def test_serpapi_backend_uses_lens_for_a_strong_direct_identity(self) -> None:
        current = _VisualCurrentBackend(
            _current_result("probable"), _signals(score=4, strong=True)
        )
        coordinator = _Coordinator(_lens_result())
        backend = SerpApiLensImageResearchBackend(
            current_backend=current,
            lens_coordinator=coordinator,  # type: ignore[arg-type]
            consensus_resolver=_ConsensusResolver(_consensus()),  # type: ignore[arg-type]
        )

        result = await backend.research(_request())

        self.assertEqual("probable", result.status)
        self.assertEqual(1, current.extraction_calls)
        self.assertEqual(0, current.continuation_calls)
        self.assertEqual(1, coordinator.calls)

    async def test_current_attachment_public_url_is_passed_to_lens(self) -> None:
        current = _CurrentBackend(_current_result("ambiguous"))
        coordinator = _Coordinator(_lens_result())
        backend = SerpApiLensImageResearchBackend(
            current_backend=current,
            lens_coordinator=coordinator,  # type: ignore[arg-type]
            consensus_resolver=_ConsensusResolver(_consensus()),  # type: ignore[arg-type]
        )

        with self.assertLogs(
            "services.search.serpapi_lens_image_research_backend", level="INFO"
        ) as logs:
            await backend.research(_request())

        self.assertEqual(1, coordinator.calls)
        self.assertEqual(
            "https://cdn.example.test/image.png", coordinator.images[0].source_url
        )
        rendered = "\n".join(logs.output)
        self.assertIn("public_image_url_available=True", rendered)
        self.assertIn("public_image_url_source=current", rendered)
        self.assertIn("serpapi_search_invoked=True", rendered)
        self.assertNotIn("https://", rendered)

    async def test_reply_attachment_public_url_is_passed_to_lens(self) -> None:
        request = _request()
        reply_image = request.images[0]
        request = ImageResearchRequest(
            user_text=request.user_text,
            images=(reply_image,),
            context=request.context,
            is_reply_to_assistant=True,
            reply_image_count=1,
        )
        coordinator = _Coordinator(_lens_result())
        backend = SerpApiLensImageResearchBackend(
            current_backend=_CurrentBackend(_current_result("ambiguous")),
            lens_coordinator=coordinator,  # type: ignore[arg-type]
            consensus_resolver=_ConsensusResolver(_consensus()),  # type: ignore[arg-type]
        )

        with self.assertLogs(
            "services.search.serpapi_lens_image_research_backend", level="INFO"
        ) as logs:
            await backend.research(request)

        self.assertEqual(1, coordinator.calls)
        self.assertIs(reply_image, coordinator.images[0])
        rendered = "\n".join(logs.output)
        self.assertIn("public_image_url_source=reply", rendered)
        self.assertNotIn("https://", rendered)

    async def test_reply_attachment_without_url_does_not_hide_current_public_url(self) -> None:
        request = _request()
        reply_image = ImageInput(
            filename="reply.png",
            media_type="image/png",
            data=b"reply",
            source_message_id=10,
            source_author_id=20,
            source_attachment_id=30,
            source_url=None,
        )
        current_image = request.images[0]
        request = ImageResearchRequest(
            user_text=request.user_text,
            images=(reply_image, current_image),
            context=request.context,
            is_reply_to_assistant=request.is_reply_to_assistant,
            reply_image_count=1,
        )
        coordinator = _Coordinator(_lens_result())
        backend = SerpApiLensImageResearchBackend(
            current_backend=_CurrentBackend(_current_result("ambiguous")),
            lens_coordinator=coordinator,  # type: ignore[arg-type]
            consensus_resolver=_ConsensusResolver(_consensus()),  # type: ignore[arg-type]
        )

        await backend.research(request)

        self.assertEqual(1, coordinator.calls)
        self.assertIs(current_image, coordinator.images[0])

    async def test_request_with_only_bytes_falls_back_without_reaching_lens(self) -> None:
        request = _request()
        image = request.images[0]
        request = ImageResearchRequest(
            user_text=request.user_text,
            images=(ImageInput(
                filename=image.filename,
                media_type=image.media_type,
                data=image.data,
                source_message_id=image.source_message_id,
                source_author_id=image.source_author_id,
                source_attachment_id=image.source_attachment_id,
                source_url=None,
            ),),
            context=request.context,
            is_reply_to_assistant=False,
            reply_image_count=0,
        )
        current = _CurrentBackend(_current_result("insufficient"))
        coordinator = _Coordinator(_lens_result())
        backend = SerpApiLensImageResearchBackend(
            current_backend=current,
            lens_coordinator=coordinator,  # type: ignore[arg-type]
            consensus_resolver=_ConsensusResolver(_consensus()),  # type: ignore[arg-type]
        )

        with self.assertLogs(
            "services.search.serpapi_lens_image_research_backend", level="INFO"
        ) as logs:
            result = await backend.research(request)

        self.assertIs(result, current.result)
        self.assertEqual(0, coordinator.calls)
        rendered = "\n".join(logs.output)
        self.assertIn("public_image_url_available=False", rendered)
        self.assertIn("backend_fallback_reason=missing_public_image_url", rendered)
        self.assertNotIn("https://", rendered)

    async def test_hybrid_uses_lens_when_current_is_ambiguous(self) -> None:
        current = _CurrentBackend(_current_result("ambiguous"))
        coordinator = _Coordinator(_lens_result())
        backend = HybridLensImageResearchBackend(
            current_backend=current,
            lens_coordinator=coordinator,  # type: ignore[arg-type]
            consensus_resolver=_ConsensusResolver(_consensus()),  # type: ignore[arg-type]
        )

        result = await backend.research(_request())

        self.assertEqual("probable", result.status)
        self.assertEqual(1, current.calls)
        self.assertEqual(1, coordinator.calls)

    async def test_lens_ambiguous_never_claims_confirmation(self) -> None:
        backend = SerpApiLensImageResearchBackend(
            current_backend=_CurrentBackend(_current_result("ambiguous")),
            lens_coordinator=_Coordinator(_lens_result()),  # type: ignore[arg-type]
            consensus_resolver=_ConsensusResolver(_consensus("ambiguous")),  # type: ignore[arg-type]
        )

        result = await backend.research(_request())

        self.assertEqual("ambiguous", result.status)
        self.assertEqual("我找到幾個相近的結果，但目前還不能確定是哪個角色。", result.direct_response_text)

    async def test_conflicting_cloud_vision_and_lens_candidates_are_ambiguous(self) -> None:
        current = _VisualCurrentBackend(
            _current_result(
                "ambiguous",
                entity_name="Cloud Candidate",
                answer_basis="reverse_image_evidence",
            ),
            _signals(score=1),
        )
        backend = HybridLensImageResearchBackend(
            current_backend=current,
            lens_coordinator=_Coordinator(_lens_result()),  # type: ignore[arg-type]
            consensus_resolver=_ConsensusResolver(_consensus()),  # type: ignore[arg-type]
        )

        result = await backend.research(_request())

        self.assertEqual("ambiguous", result.status)
        self.assertNotIn("Iris Nova", result.direct_response_text or "")


if __name__ == "__main__":
    unittest.main()
