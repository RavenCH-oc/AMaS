"""Offline tests for Phase 17E-A deterministic hybrid image search routing."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from pathlib import Path

import httpx

from services.config_loader import ReverseImageSearchSettings, load_bot_settings
from services.image_input import ImageInput
from services.search.entity_models import EntityCandidate, EntityCandidateType, EntityResolutionStatus
from services.search.hybrid_image_search_router import (
    HybridImageSearchRoute,
    HybridImageSearchRouter,
    identifying_signal_score,
)
from services.search.google_cloud_vision_web_detection_provider import (
    GoogleCloudVisionWebDetectionProvider,
)
from services.search.reverse_image_search_provider import (
    ReverseImageSearchAvailability,
    ReverseImageSearchProvider,
    ReverseImageSearchResponse,
    VisuallySimilarResult,
)
from services.search.external_http_attempt import (
    ExternalHttpAttempt,
    ExternalProviderCallAttemptedError,
)
from services.search.models import SearchExecutionContext
from services.search.visual_evidence_models import (
    VisualEvidenceReport,
    VisualEvidenceStatus,
    VisualObjectClue,
    VisualTextItem,
)


def _settings(*, enabled: bool = True) -> ReverseImageSearchSettings:
    return ReverseImageSearchSettings(
        enabled=enabled,
        provider="fake_reverse",
        api_key_env="GOOGLE_CLOUD_VISION_API_KEY",
        max_results=5,
        daily_user_limit=10,
        daily_global_limit=100,
        fallback_on_insufficient_text_search=True,
        timeout_seconds=15.0,
        max_retries=1,
        privacy_notice_enabled=True,
    )


def _cloud_settings() -> ReverseImageSearchSettings:
    return ReverseImageSearchSettings(
        enabled=True,
        provider="google_cloud_vision",
        api_key_env="GOOGLE_CLOUD_VISION_API_KEY",
        max_results=5,
        daily_user_limit=10,
        daily_global_limit=100,
        fallback_on_insufficient_text_search=True,
        timeout_seconds=15.0,
        max_retries=1,
        privacy_notice_enabled=True,
    )


def _cloud_success_payload() -> dict[str, object]:
    return {"responses": [{"webDetection": {"bestGuessLabels": [{"label": "Fixture"}]}}]}


def _image() -> ImageInput:
    return ImageInput(
        filename="fixture.png",
        media_type="image/png",
        data=b"image-data",
        source_message_id=1,
        source_author_id=2,
        source_attachment_id=3,
    )


def _report(*, texts: tuple[str, ...] = (), object_clues: bool = False) -> VisualEvidenceReport:
    return VisualEvidenceReport(
        status=(
            VisualEvidenceStatus.SUFFICIENT
            if texts else VisualEvidenceStatus.PARTIAL
        ),
        visible_text_items=tuple(
            VisualTextItem(value, value, 0.95, 0, "center", True, True)
            for value in texts
        ),
        object_clues=(
            VisualObjectClue("character", "generic character artwork", 0.9, 0, "center", True),
        ) if object_clues else (),
        distinctive_features=(),
        date_clues=(),
        visible_brand_candidates=(),
        visible_model_candidates=(),
        visible_version_candidates=(),
        image_count=1,
        evidence_summary="Fixture visual evidence.",
        uncertainty_notes=(),
        generated_at_utc=datetime.now(timezone.utc),
    )


def _candidate(
    candidate_type: EntityCandidateType, *, score: float = 0.80,
) -> EntityCandidate:
    return EntityCandidate(
        candidate_id="candidate-fixture",
        candidate_type=candidate_type,
        canonical_name="Fixture Entity",
        aliases=(),
        originating_clue_ids=("visual-text-0",),
        generation_source="exact_visible_text",
        initial_score=score,
        direct_text_support=True,
        visual_feature_support=False,
        date_support=False,
        uncertainty_notes=(),
    )


class RecordingReverseProvider(ReverseImageSearchProvider):
    provider_name = "fake_reverse"

    def __init__(self) -> None:
        self.calls: list[tuple[bytes, str, int]] = []

    @property
    def available(self) -> bool:
        return True

    async def search(
        self, image_bytes: bytes, media_type: str, max_results: int
    ) -> ReverseImageSearchResponse:
        self.calls.append((image_bytes, media_type, max_results))
        return ReverseImageSearchResponse(
            availability=ReverseImageSearchAvailability.AVAILABLE,
            provider_name=self.provider_name,
            # This fixture represents a completed external provider call.
            # Local validation failures deliberately use http_attempted=False.
            http_attempted=True,
            http_attempts=(ExternalHttpAttempt(
                attempt_index=1,
                outcome="success",
                error_category=None,
                duration_ms=1,
                result_count=1,
                usable_result_count=1,
            ),),
            results=(
                VisuallySimilarResult(
                    result_id="similar-1",
                    title="Fixture Similar Page",
                    page_url="https://example.test/fixture",
                    source_domain="example.test",
                    similarity_score=0.91,
                ),
            ),
        )


class _RetryingReverseProvider(ReverseImageSearchProvider):
    provider_name = "google_cloud_vision"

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
            http_attempted=True,
            http_attempts=(
                ExternalHttpAttempt(1, "provider_error", "provider_5xx", 1, 0, 0),
                ExternalHttpAttempt(2, "success", None, 1, 1, 1),
            ),
        )


class _PostHttpFailureReverseProvider(ReverseImageSearchProvider):
    provider_name = "google_cloud_vision"

    @property
    def available(self) -> bool:
        return True

    async def search(
        self, image_bytes: bytes, media_type: str, max_results: int,
    ) -> ReverseImageSearchResponse:
        del image_bytes, media_type, max_results
        raise ExternalProviderCallAttemptedError(
            http_attempts=(ExternalHttpAttempt(
                1,
                "provider_error",
                "internal_response_processing_error",
                1,
                0,
                0,
            ),),
        )


class _RecordingReverseUsage:
    def __init__(self) -> None:
        self.reservation = object()
        self.recorded: list[dict[str, object]] = []
        self.committed: list[object] = []
        self.released: list[object] = []

    async def reserve_reverse_image_search(self, context, settings, *, ttl_seconds):  # type: ignore[no-untyped-def]
        del context, settings, ttl_seconds
        return self.reservation

    async def record_external_result(self, **kwargs: object) -> bool:
        self.recorded.append(kwargs)
        return True

    async def commit_reverse_image_search(self, reservation: object) -> None:
        self.committed.append(reservation)

    async def release_reverse_image_search(self, reservation: object) -> None:
        self.released.append(reservation)


class _ReleaseFailingReverseUsage(_RecordingReverseUsage):
    async def release_reverse_image_search(self, reservation: object) -> None:
        del reservation
        raise RuntimeError("fixture ledger release failure")


class _LocalFailureReverseProvider(ReverseImageSearchProvider):
    provider_name = "fixture_reverse"

    @property
    def available(self) -> bool:
        return True

    async def search(
        self, image_bytes: bytes, media_type: str, max_results: int,
    ) -> ReverseImageSearchResponse:
        del image_bytes, media_type, max_results
        # This fixture represents a local validation exception before HTTP.
        raise ValueError("fixture_local_validation")


class _UnavailableCountingReverseProvider(ReverseImageSearchProvider):
    provider_name = "fixture_unavailable"

    def __init__(self) -> None:
        self.calls = 0

    @property
    def available(self) -> bool:
        return False

    async def search(
        self, image_bytes: bytes, media_type: str, max_results: int,
    ) -> ReverseImageSearchResponse:
        del image_bytes, media_type, max_results
        self.calls += 1
        raise AssertionError("unavailable reverse provider must not be invoked")


class HybridImageSearchRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_reverse_image_settings_load_from_the_production_config(self) -> None:
        root = Path(__file__).resolve().parents[1]
        settings = load_bot_settings(root / "config" / "bot_config.json")
        image_research = settings.search.image_research
        assert image_research is not None

        self.assertTrue(image_research.reverse_image_search.enabled)
        self.assertEqual(image_research.reverse_image_search.provider, "google_cloud_vision")
        self.assertEqual(image_research.reverse_image_search.max_results, 5)

    async def test_clear_game_title_with_successful_text_resolution_never_calls_reverse(self) -> None:
        provider = RecordingReverseProvider()
        router = HybridImageSearchRouter(_settings(), provider)
        decision = router.decide(_report(texts=("Fixture Game",)), (_candidate(EntityCandidateType.GAME_TITLE),))

        self.assertIs(decision.route, HybridImageSearchRoute.TEXT_THEN_REVERSE_FALLBACK)
        self.assertFalse(router.should_run_fallback(decision, EntityResolutionStatus.PROBABLE))
        self.assertEqual(provider.calls, [])

    async def test_no_searchable_text_character_art_prefers_reverse_once(self) -> None:
        provider = RecordingReverseProvider()
        router = HybridImageSearchRouter(_settings(), provider)
        decision = router.decide(_report(object_clues=True), ())

        self.assertIs(decision.route, HybridImageSearchRoute.REVERSE_THEN_TEXT)
        result = await router.search_once(
            images=(_image(),), decision=decision, attempt=router.new_attempt(), request_id="request-1",
            fallback_reason="low_identifying_signal",
        )

        self.assertTrue(result.invoked)
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(len(result.provisional_candidates), 1)
        self.assertFalse(result.provisional_candidates[0].direct_text_support)

    async def test_generic_caption_prefers_reverse(self) -> None:
        router = HybridImageSearchRouter(_settings(), RecordingReverseProvider())
        decision = router.decide(_report(texts=("Subscribe",)), ())

        self.assertIs(decision.route, HybridImageSearchRoute.REVERSE_THEN_TEXT)
        self.assertEqual(decision.identifying_signals.score, 0)
        self.assertEqual(identifying_signal_score(_report(texts=("Subscribe",)), ()), 0)

    async def test_generic_visual_only_scores_negative_one_and_an_empty_report_scores_negative_two(self) -> None:
        self.assertEqual(identifying_signal_score(_report(object_clues=True), ()), -1)
        self.assertEqual(identifying_signal_score(_report(), ()), -2)

    async def test_high_confidence_candidate_and_successful_text_search_do_not_call_reverse(self) -> None:
        provider = RecordingReverseProvider()
        router = HybridImageSearchRouter(_settings(), provider)
        decision = router.decide(
            _report(texts=("Fixture Model",)),
            (_candidate(EntityCandidateType.PRODUCT), _candidate(EntityCandidateType.ORGANIZATION)),
        )

        self.assertIs(decision.route, HybridImageSearchRoute.TEXT_SEARCH)
        self.assertFalse(router.should_run_fallback(decision, EntityResolutionStatus.INSUFFICIENT))
        self.assertEqual(provider.calls, [])

    async def test_strong_direct_identity_never_falls_back_when_resolution_is_ambiguous(self) -> None:
        provider = RecordingReverseProvider()
        router = HybridImageSearchRouter(_settings(), provider)
        decision = router.decide(
            _report(texts=("Fixture Game",)),
            (_candidate(EntityCandidateType.GAME_TITLE),),
        )

        self.assertFalse(router.should_run_fallback(decision, EntityResolutionStatus.AMBIGUOUS))
        self.assertEqual(provider.calls, [])

    async def test_ambiguous_or_insufficient_text_resolution_uses_reverse_fallback(self) -> None:
        provider = RecordingReverseProvider()
        router = HybridImageSearchRouter(_settings(), provider)
        decision = router.decide(
            _report(texts=("Fixture Studio",)),
            (_candidate(EntityCandidateType.ORGANIZATION),),
        )
        self.assertTrue(router.should_run_fallback(decision, EntityResolutionStatus.INSUFFICIENT))

        result = await router.search_once(
            images=(_image(),), decision=decision, attempt=router.new_attempt(), request_id="request-2",
            fallback_reason="text_resolution_insufficient",
        )

        self.assertTrue(result.invoked)
        self.assertEqual(len(provider.calls), 1)

    async def test_weak_character_name_waits_for_insufficient_text_resolution(self) -> None:
        provider = RecordingReverseProvider()
        router = HybridImageSearchRouter(_settings(), provider)
        decision = router.decide(
            _report(texts=("Mira",)),
            (_candidate(EntityCandidateType.CHARACTER_NAME, score=0.58),),
        )

        self.assertIs(decision.route, HybridImageSearchRoute.TEXT_THEN_REVERSE_FALLBACK)
        self.assertFalse(decision.identifying_signals.strong_direct_identity)
        self.assertEqual(decision.identifying_signals.score, 1)
        self.assertTrue(router.should_run_fallback(
            decision, EntityResolutionStatus.INSUFFICIENT
        ))
        self.assertFalse(router.should_run_fallback(
            decision, EntityResolutionStatus.PROBABLE
        ))

    async def test_disabled_or_unavailable_provider_is_safe(self) -> None:
        router = HybridImageSearchRouter(_settings(enabled=False))
        decision = router.decide(_report(object_clues=True), ())
        result = await router.search_once(
            images=(_image(),), decision=decision, attempt=router.new_attempt(), request_id="request-3",
            fallback_reason="low_identifying_signal",
        )

        self.assertFalse(result.invoked)
        self.assertIs(result.response.availability, ReverseImageSearchAvailability.UNAVAILABLE)
        self.assertEqual(result.fallback_reason, "disabled")

    async def test_one_request_can_invoke_reverse_search_at_most_once(self) -> None:
        provider = RecordingReverseProvider()
        router = HybridImageSearchRouter(_settings(), provider)
        attempt = router.new_attempt()
        decision = router.decide(_report(object_clues=True), ())

        first = await router.search_once(
            images=(_image(),), decision=decision, attempt=attempt, request_id="request-4",
            fallback_reason="low_identifying_signal",
        )
        second = await router.search_once(
            images=(_image(),), decision=decision, attempt=attempt, request_id="request-4",
            fallback_reason="text_resolution_insufficient",
        )

        self.assertTrue(first.invoked)
        self.assertFalse(second.invoked)
        self.assertEqual(second.fallback_reason, "already_invoked")
        self.assertEqual(len(provider.calls), 1)

    async def test_pre_http_failure_releases_reverse_hold_without_external_usage_event(self) -> None:
        usage = _RecordingReverseUsage()
        router = HybridImageSearchRouter(
            _settings(), _LocalFailureReverseProvider(), usage_accounting=usage
        )
        decision = router.decide(_report(object_clues=True), ())
        execution = await router.search_once(
            images=(_image(),),
            decision=decision,
            attempt=router.new_attempt(),
            request_id="request-local-failure",
            fallback_reason="low_identifying_signal",
            context=SearchExecutionContext(
                "request-local-failure", 1, 2, 3, datetime.now(timezone.utc)
            ),
        )

        self.assertFalse(execution.invoked)
        self.assertEqual(usage.recorded, [])
        self.assertEqual(usage.committed, [])
        self.assertEqual(usage.released, [usage.reservation])

    async def test_unavailable_reverse_provider_is_not_called_or_accounted(self) -> None:
        usage = _RecordingReverseUsage()
        provider = _UnavailableCountingReverseProvider()
        router = HybridImageSearchRouter(_settings(), provider, usage_accounting=usage)
        decision = router.decide(_report(object_clues=True), ())
        execution = await router.search_once(
            images=(_image(),),
            decision=decision,
            attempt=router.new_attempt(),
            request_id="request-provider-unavailable",
            fallback_reason="low_identifying_signal",
            context=SearchExecutionContext(
                "request-provider-unavailable", 1, 2, 3, datetime.now(timezone.utc)
            ),
        )

        self.assertEqual(provider.calls, 0)
        self.assertFalse(execution.invoked)
        self.assertEqual(usage.recorded, [])
        self.assertEqual(usage.committed, [])
        self.assertEqual(usage.released, [])

    async def test_pre_http_release_failure_does_not_mask_reverse_route_result(self) -> None:
        usage = _ReleaseFailingReverseUsage()
        router = HybridImageSearchRouter(
            _settings(), _LocalFailureReverseProvider(), usage_accounting=usage
        )
        decision = router.decide(_report(object_clues=True), ())
        with self.assertLogs("services.search.hybrid_image_search_router", level="CRITICAL") as captured:
            execution = await router.search_once(
                images=(_image(),),
                decision=decision,
                attempt=router.new_attempt(),
                request_id="request-release-failure",
                fallback_reason="low_identifying_signal",
                context=SearchExecutionContext(
                    "request-release-failure", 1, 2, 3, datetime.now(timezone.utc)
                ),
            )

        self.assertFalse(execution.invoked)
        self.assertEqual(usage.recorded, [])
        self.assertIn("action=release", "\n".join(captured.output))

    async def test_completed_reverse_response_commits_hold_and_records_one_event(self) -> None:
        usage = _RecordingReverseUsage()
        router = HybridImageSearchRouter(
            _settings(), RecordingReverseProvider(), usage_accounting=usage
        )
        decision = router.decide(_report(object_clues=True), ())
        execution = await router.search_once(
            images=(_image(),),
            decision=decision,
            attempt=router.new_attempt(),
            request_id="request-http-complete",
            fallback_reason="low_identifying_signal",
            context=SearchExecutionContext(
                "request-http-complete", 1, 2, 3, datetime.now(timezone.utc)
            ),
        )

        self.assertTrue(execution.invoked)
        self.assertEqual(len(usage.recorded), 1)
        self.assertEqual(usage.committed, [usage.reservation])
        self.assertEqual(usage.released, [])

    async def test_each_completed_reverse_http_attempt_has_its_own_ledger_index(self) -> None:
        usage = _RecordingReverseUsage()
        router = HybridImageSearchRouter(
            _settings(), _RetryingReverseProvider(), usage_accounting=usage
        )
        decision = router.decide(_report(object_clues=True), ())
        execution = await router.search_once(
            images=(_image(),),
            decision=decision,
            attempt=router.new_attempt(),
            request_id="request-two-attempts",
            fallback_reason="low_identifying_signal",
            context=SearchExecutionContext(
                "request-two-attempts", 1, 2, 3, datetime.now(timezone.utc)
            ),
        )

        self.assertTrue(execution.invoked)
        self.assertEqual(
            [(entry["query_index"], entry["outcome"]) for entry in usage.recorded],
            [(1, "provider_error"), (2, "success")],
        )
        self.assertEqual(usage.committed, [usage.reservation])

    async def test_cloud_retry_writes_one_event_per_actual_http_attempt(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            del request
            calls += 1
            return httpx.Response(500 if calls == 1 else 200, json=_cloud_success_payload())

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        provider = GoogleCloudVisionWebDetectionProvider(
            _cloud_settings(), api_key="fixture", client=client
        )
        usage = _RecordingReverseUsage()
        router = HybridImageSearchRouter(
            _cloud_settings(), provider, usage_accounting=usage
        )
        decision = router.decide(_report(object_clues=True), ())
        execution = await router.search_once(
            images=(_image(),),
            decision=decision,
            attempt=router.new_attempt(),
            request_id="cloud-retry",
            fallback_reason="low_identifying_signal",
            context=SearchExecutionContext(
                "cloud-retry", 1, 2, 3, datetime.now(timezone.utc)
            ),
        )
        await client.aclose()

        self.assertTrue(execution.invoked)
        self.assertEqual(calls, 2)
        self.assertEqual(
            [(entry["query_index"], entry["outcome"], entry["error_category"])
             for entry in usage.recorded],
            [(1, "provider_error", "provider_5xx"), (2, "success", None)],
        )
        self.assertEqual(usage.committed, [usage.reservation])

    async def test_post_http_provider_error_keeps_attempt_ledger_and_commits_hold(self) -> None:
        usage = _RecordingReverseUsage()
        router = HybridImageSearchRouter(
            _settings(), _PostHttpFailureReverseProvider(), usage_accounting=usage
        )
        decision = router.decide(_report(object_clues=True), ())
        execution = await router.search_once(
            images=(_image(),),
            decision=decision,
            attempt=router.new_attempt(),
            request_id="request-post-http-error",
            fallback_reason="low_identifying_signal",
            context=SearchExecutionContext(
                "request-post-http-error", 1, 2, 3, datetime.now(timezone.utc)
            ),
        )

        self.assertTrue(execution.invoked)
        self.assertEqual(len(usage.recorded), 1)
        self.assertEqual(
            usage.recorded[0]["error_category"], "internal_response_processing_error"
        )
        self.assertEqual(usage.committed, [usage.reservation])


if __name__ == "__main__":
    unittest.main()
