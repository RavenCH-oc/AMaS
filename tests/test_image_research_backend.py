"""Offline regression tests for the switchable image-research backend boundary."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from services.config_loader import load_bot_settings
from services.image_input import ImageInput
from services.search.entity_models import (
    EntityCandidate,
    EntityCandidateType,
    EntityResolutionResult,
    EntityResolutionStatus,
    RankedEntityCandidate,
)
from services.search.image_research_backend import (
    CURRENT_PIPELINE_BACKEND,
    CurrentImageResearchBackend,
    ImageResearchBackendRouter,
    ImageResearchRequest,
)
from services.search.image_research_orchestrator import ImageResearchPreparation
from services.search.image_research_policy import ImageResearchDecision
from services.search.models import (
    ImageResearchIntent,
    SearchExecutionContext,
    SearchMode,
)


ROOT = Path(__file__).resolve().parents[1]


def _request() -> ImageResearchRequest:
    return ImageResearchRequest(
        user_text="Identify this image",
        images=(ImageInput(
            filename="fixture.png",
            media_type="image/png",
            data=b"fixture-image",
            source_message_id=1,
            source_author_id=2,
            source_attachment_id=3,
        ),),
        context=SearchExecutionContext(
            request_id="backend-fixture",
            guild_id=1,
            channel_id=2,
            user_id=3,
            started_at_utc=datetime.now(timezone.utc),
        ),
        is_reply_to_assistant=False,
        reply_image_count=0,
    )


def _preparation(*, final_resolution_basis: str = "none") -> ImageResearchPreparation:
    candidate = EntityCandidate(
        candidate_id="fixture-entity",
        candidate_type=EntityCandidateType.CHARACTER_NAME,
        canonical_name="Fixture Character",
        aliases=("Fixture Alias",),
        originating_clue_ids=("visual-0",),
        generation_source="exact_visible_text",
        initial_score=0.80,
        direct_text_support=True,
        visual_feature_support=False,
        date_support=False,
        uncertainty_notes=(),
    )
    resolution = EntityResolutionResult(
        status=EntityResolutionStatus.PROBABLE,
        confirmed_candidate=None,
        ranked_candidates=(RankedEntityCandidate(
            candidate=candidate,
            total_score=0.70,
            direct_text_score=0.80,
            model_number_score=0.0,
            visual_feature_score=0.0,
            date_score=0.0,
            official_page_score=0.0,
            independent_source_score=0.70,
            contradiction_penalty=0.0,
            supporting_source_count=2,
        ),),
        confidence=0.70,
        score_margin=0.20,
        supporting_passage_ids=(),
        contradicting_passage_ids=(),
        unresolved_reasons=("snippet_only",),
        generated_at_utc=datetime.now(timezone.utc),
        final_resolution_basis=final_resolution_basis,
    )
    return ImageResearchPreparation(
        decision=ImageResearchDecision(
            ImageResearchIntent.EXTERNAL_IDENTIFICATION,
            SearchMode.REQUIRED,
            True,
            "fixture",
        ),
        scratch=None,
        search_result=None,
        visual_report=None,
        resolution=resolution,
        final_bundle=None,
        visual_extraction_result=None,
        requires_final_qwen=True,
        execution_context=_request().context,
    )


class _RecordingCurrentPipeline:
    def __init__(self, preparation: ImageResearchPreparation | None) -> None:
        self.preparation = preparation
        self.decisions: list[tuple[str, int, bool]] = []
        self.requests: list[dict[str, object]] = []

    def decide(
        self,
        user_text: str,
        *,
        image_count: int,
        is_reply_to_assistant: bool = False,
    ) -> ImageResearchDecision:
        self.decisions.append((user_text, image_count, is_reply_to_assistant))
        return ImageResearchDecision(
            ImageResearchIntent.EXTERNAL_IDENTIFICATION,
            SearchMode.REQUIRED,
            True,
            "fixture",
        )

    async def prepare(self, **kwargs: object) -> ImageResearchPreparation | None:
        self.requests.append(kwargs)
        return self.preparation


class _StaticBackend:
    def __init__(self, result: object) -> None:
        self.result = result
        self.calls = 0

    async def research(self, _request: ImageResearchRequest) -> object:
        self.calls += 1
        return self.result


class ImageResearchBackendTests(unittest.IsolatedAsyncioTestCase):
    async def test_current_backend_preserves_the_existing_preparation_and_projects_public_result(self) -> None:
        preparation = _preparation()
        pipeline = _RecordingCurrentPipeline(preparation)

        result = await CurrentImageResearchBackend(pipeline).research(_request())  # type: ignore[arg-type]

        self.assertIs(result.preparation, preparation)
        self.assertIs(result.search_result, preparation.search_result)
        self.assertEqual("probable", result.status)
        self.assertEqual("Fixture Character", result.entity_name)
        self.assertEqual("character_name", result.entity_type)
        self.assertEqual(("Fixture Alias",), result.aliases)
        self.assertEqual(0.70, result.confidence)
        self.assertIsNone(result.evidence.visual_report)
        self.assertEqual((), result.citations)
        self.assertEqual("none", result.answer_basis)
        self.assertEqual(CURRENT_PIPELINE_BACKEND, result.provider_name)
        self.assertEqual([("Identify this image", 1, False)], pipeline.decisions)
        self.assertEqual(1, len(pipeline.requests))

    async def test_current_pipeline_config_selects_current_backend_without_behavior_change(self) -> None:
        settings = load_bot_settings(ROOT / "config" / "bot_config.json")
        assert settings.search.image_research is not None
        pipeline = _RecordingCurrentPipeline(_preparation())
        router = ImageResearchBackendRouter(
            replace(settings.search.image_research, backend=CURRENT_PIPELINE_BACKEND),
            current_backend=CurrentImageResearchBackend(pipeline),  # type: ignore[arg-type]
        )

        result = await router.research(_request())

        self.assertEqual(CURRENT_PIPELINE_BACKEND, router.selected_backend_name)
        self.assertEqual(CURRENT_PIPELINE_BACKEND, result.provider_name)
        self.assertEqual(1, len(pipeline.requests))

    def test_project_config_defaults_to_serpapi_lens_backend(self) -> None:
        settings = load_bot_settings(ROOT / "config" / "bot_config.json")
        assert settings.search.image_research is not None

        self.assertEqual("serpapi_lens", settings.search.image_research.backend)
        self.assertTrue(settings.search.image_research.serpapi_lens.enabled)

    async def test_current_backend_passes_a_preextracted_visual_report_to_pipeline(self) -> None:
        pipeline = _RecordingCurrentPipeline(_preparation())
        visual_evidence = (object(), object())

        await CurrentImageResearchBackend(pipeline).research_with_visual_evidence(  # type: ignore[arg-type]
            _request(), visual_evidence  # type: ignore[arg-type]
        )

        self.assertEqual(1, len(pipeline.requests))
        self.assertIs(
            visual_evidence,
            pipeline.requests[0]["preextracted_visual_evidence"],
        )

    async def test_installed_lens_backends_are_selected_only_when_configured(self) -> None:
        settings = load_bot_settings(ROOT / "config" / "bot_config.json")
        assert settings.search.image_research is not None
        current = _StaticBackend("current")
        lens = _StaticBackend("lens")
        hybrid = _StaticBackend("hybrid")
        for configured_backend, expected_backend, expected_result in (
            ("serpapi_lens", lens, "lens"),
            ("hybrid_lens", hybrid, "hybrid"),
        ):
            with self.subTest(configured_backend=configured_backend):
                router = ImageResearchBackendRouter(
                    replace(settings.search.image_research, backend=configured_backend),
                    current_backend=current,  # type: ignore[arg-type]
                    serpapi_lens_backend=lens,  # type: ignore[arg-type]
                    hybrid_lens_backend=hybrid,  # type: ignore[arg-type]
                )

                result = await router.research(_request())

                self.assertEqual(configured_backend, router.selected_backend_name)
                self.assertEqual(expected_result, result)
                self.assertEqual(1, expected_backend.calls)

    async def test_reserved_uninstalled_backends_warn_and_safely_fall_back_to_current_pipeline(self) -> None:
        settings = load_bot_settings(ROOT / "config" / "bot_config.json")
        assert settings.search.image_research is not None
        for configured_backend in ("gemini_grounded", "hybrid"):
            with self.subTest(configured_backend=configured_backend):
                pipeline = _RecordingCurrentPipeline(_preparation())
                with self.assertLogs("services.search.image_research_backend", level="WARNING") as logs:
                    router = ImageResearchBackendRouter(
                        replace(settings.search.image_research, backend=configured_backend),
                        current_backend=CurrentImageResearchBackend(pipeline),  # type: ignore[arg-type]
                    )

                result = await router.research(_request())

                self.assertEqual(CURRENT_PIPELINE_BACKEND, router.selected_backend_name)
                self.assertEqual(CURRENT_PIPELINE_BACKEND, result.provider_name)
                self.assertIn(
                    f"configured_backend={configured_backend}", "\n".join(logs.output)
                )
                self.assertEqual(1, len(pipeline.requests))

    async def test_unknown_backend_falls_back_with_a_bounded_reason(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config_path = Path(temporary_directory) / "bot_config.json"
            config = json.loads(
                (ROOT / "config" / "bot_config.json").read_text(encoding="utf-8")
            )
            config["search"]["image_research"]["backend"] = "invalid_backend"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            settings = load_bot_settings(config_path)
            assert settings.search.image_research is not None
            pipeline = _RecordingCurrentPipeline(_preparation())
            with self.assertLogs("services.search.image_research_backend", level="WARNING") as logs:
                router = ImageResearchBackendRouter(
                    settings.search.image_research,
                    current_backend=CurrentImageResearchBackend(pipeline),  # type: ignore[arg-type]
                )

            result = await router.research(_request())

            self.assertEqual(CURRENT_PIPELINE_BACKEND, router.selected_backend_name)
            self.assertTrue(router.backend_fallback_applied)
            self.assertEqual("unknown_backend", router.backend_fallback_reason)
            self.assertEqual(CURRENT_PIPELINE_BACKEND, result.provider_name)
            self.assertIn("configured_backend=invalid_backend", "\n".join(logs.output))

    async def test_no_current_preparation_is_a_safe_not_applicable_result(self) -> None:
        pipeline = _RecordingCurrentPipeline(None)

        result = await CurrentImageResearchBackend(pipeline).research(_request())  # type: ignore[arg-type]

        self.assertEqual("not_applicable", result.status)
        self.assertIsNone(result.preparation)
        self.assertEqual((), result.citations)
        self.assertEqual("none", result.answer_basis)

    async def test_backend_preserves_resolver_basis_without_inferring_from_page_bundles(self) -> None:
        expected = {
            "reverse_image_evidence": "reverse_image_evidence",
            "brave_evidence": "page_evidence",
            "page_evidence": "page_evidence",
            "combined": "combined",
            "none": "none",
        }
        for resolver_basis, result_basis in expected.items():
            with self.subTest(resolver_basis=resolver_basis):
                pipeline = _RecordingCurrentPipeline(
                    _preparation(final_resolution_basis=resolver_basis)
                )

                result = await CurrentImageResearchBackend(pipeline).research(_request())  # type: ignore[arg-type]

                self.assertEqual(result_basis, result.answer_basis)
