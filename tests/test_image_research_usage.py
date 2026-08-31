"""Content-free accounting regressions for internal image-research LLM calls."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from services.config_loader import (
    CostLimitSettings,
    UsagePricingSettings,
    UsageSettings,
    load_bot_settings,
)
from services.image_input import ImageInput
from services.llm.base import LLMProvider, LLMRequest, ProviderCapabilities
from services.llm.provider_errors import (
    ProviderCallNotAttemptedError,
    ProviderTimeoutError,
)
from services.search.image_research_usage import (
    ImageResearchExecutionContext,
    ImageResearchUsageRecorder,
)
from services.search.qwen_visual_evidence_extractor import (
    QwenVisualEvidenceExtractor,
    VisualExtractionProviderTimeoutError,
    VisualExtractionSchemaInvalidError,
)
from services.search.lens_result_consensus_resolver import (
    DeepSeekLensCandidateCanonicalizer,
    DeepSeekLensCandidateExtractor,
    LensResultConsensusResolver,
)
from services.search.serpapi_lens_models import (
    NormalizedLensVisualMatch,
    SerpApiLensResult,
)
from services.usage.cost_calculator import ProviderPricing
import services.usage.models as usage_models
from services.usage.models import ImageResearchUsageEvent, LLMResult, ProviderUsage
from services.usage.sqlite_usage_repository import (
    SQLiteUsageRepository,
    UsageRepositoryError,
)
from services.usage.usage_query_service import UsageQueryService


NOW = datetime(2026, 8, 4, 12, tzinfo=timezone.utc)


class _UsageGeneration(Enum):
    LEGACY_V4 = 4
    SAFETY_CLASSIFIER_V5 = 5


def _detect_usage_generation() -> _UsageGeneration:
    """Identify the closed Usage generation from source capability alone."""
    capabilities = (
        find_spec("services.usage.safety_classifier_usage") is not None,
        isinstance(getattr(usage_models, "SafetyClassifierUsageEvent", None), type),
        callable(getattr(SQLiteUsageRepository, "insert_safety_classifier_event", None)),
    )
    if capabilities == (False, False, False):
        return _UsageGeneration.LEGACY_V4
    if capabilities == (True, True, True):
        return _UsageGeneration.SAFETY_CLASSIFIER_V5
    raise AssertionError("Unsupported or mixed Usage source capability surface.")


def _assert_usage_schema_matches_generation(
    observed_schema_version: int,
    generation: _UsageGeneration | None = None,
) -> None:
    expected_generation = generation or _detect_usage_generation()
    if observed_schema_version != expected_generation.value:
        raise AssertionError(
            "Usage schema version does not match the detected source generation."
        )


def _settings(database_path: Path) -> UsageSettings:
    pricing = UsagePricingSettings(
        currency="USD",
        deepseek=ProviderPricing(Decimal("1"), Decimal("2"), None),
        qwen_vision=ProviderPricing(Decimal("3"), Decimal("4"), None),
        brave_search_per_1000_requests=Decimal("0"),
    )
    return UsageSettings(
        database_path=database_path,
        timezone=ZoneInfo("UTC"),
        retention_days=30,
        rate_limits=None,  # type: ignore[arg-type]
        pricing=pricing,
        cost_limits=CostLimitSettings(False, None, None, None),
    )


def _result(*, text: str = "{}") -> LLMResult:
    usage = ProviderUsage(
        provider_name="qwen_vision",
        model_name="qwen-fixture",
        input_tokens=7,
        output_tokens=11,
        total_tokens=18,
        cached_input_tokens=0,
        image_count=1,
        usage_available=True,
    )
    return LLMResult(
        text=text,
        provider_name="qwen_vision",
        model_name="qwen-fixture",
        usage=usage,
        finish_reason="stop",
        duration_ms=8,
    )


def _deepseek_result(*, text: str) -> LLMResult:
    usage = ProviderUsage(
        provider_name="deepseek",
        model_name="deepseek-fixture",
        input_tokens=5,
        output_tokens=9,
        total_tokens=14,
        cached_input_tokens=0,
        image_count=0,
        usage_available=True,
    )
    return LLMResult(
        text=text,
        provider_name="deepseek",
        model_name="deepseek-fixture",
        usage=usage,
        finish_reason="stop",
        duration_ms=6,
    )


def _fixture_image() -> ImageInput:
    return ImageInput(
        filename="fixture.png",
        media_type="image/png",
        data=b"fixture",
        source_message_id=1,
        source_author_id=2,
        source_attachment_id=3,
    )


class _StaticDeepSeekProvider(LLMProvider):
    def __init__(self, result: LLMResult) -> None:
        self._result = result

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_text=True,
            supports_images=False,
            max_images_per_request=None,
            supported_image_media_types=frozenset(),
        )

    async def generate_request(self, request: LLMRequest) -> LLMResult:
        del request
        return self._result


class _SequenceDeepSeekProvider(LLMProvider):
    def __init__(self, results: tuple[LLMResult, ...]) -> None:
        self._results = iter(results)
        self.calls = 0

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_text=True,
            supports_images=False,
            max_images_per_request=None,
            supported_image_media_types=frozenset(),
        )

    async def generate_request(self, request: LLMRequest) -> LLMResult:
        del request
        self.calls += 1
        return next(self._results)


class _NeverCalledVisualProvider(LLMProvider):
    def __init__(self) -> None:
        self.calls = 0

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_text=True,
            supports_images=True,
            max_images_per_request=4,
            supported_image_media_types=frozenset({"image/png"}),
        )

    async def generate_request(self, request: LLMRequest) -> LLMResult:
        del request
        self.calls += 1
        raise AssertionError("the Qwen provider must not be called while circuit-open")


class _ExplodingCostCalculator:
    def calculate(self, usage: ProviderUsage, pricing: ProviderPricing) -> Decimal:
        del usage, pricing
        raise RuntimeError("fixture_cost_failure")


class _ExplodingImageResearchRepository:
    async def insert_image_research_event(self, event: ImageResearchUsageEvent) -> bool:
        del event
        raise UsageRepositoryError("fixture_repository_failure")


class _InvalidEventRecorder:
    """Drive the real recorder through an ImageResearchUsageEvent validation error."""

    def __init__(self, delegate: ImageResearchUsageRecorder) -> None:
        self._delegate = delegate

    async def record(self, **kwargs: object) -> bool:
        kwargs["image_count"] = -1
        return await self._delegate.record(**kwargs)  # type: ignore[arg-type]


class _FailingCanonicalizer:
    async def canonicalize_with_usage(self, prompt: str) -> tuple[str, LLMResult]:
        del prompt
        raise ProviderTimeoutError("fixture_canonicalizer_timeout")


class _StaticLensExtractor:
    def __init__(self, payload: str) -> None:
        self._payload = payload

    async def extract_candidates(self, prompt: str) -> str:
        del prompt
        return self._payload


def _canonicalization_lens_result() -> SerpApiLensResult:
    return SerpApiLensResult(
        search_status="success",
        search_id="fixture",
        duration_ms=1,
        provider_available=True,
        search_invoked=True,
        raw_visual_match_count=6,
        visual_matches=tuple(
            NormalizedLensVisualMatch(
                position=position,
                title=title,
                source="Fixture",
                source_domain=domain,
                target_url=f"https://{domain}/result-{position}",
                exact_match=position in {1, 4},
                result_type="visual_match",
            )
            for position, title, domain in (
                (1, "Hero Alpha - Orbit Quest", "alpha.example"),
                (2, "Hero Alpha from Orbit Quest", "beta.example"),
                (3, "Orbit Quest character Hero Alpha", "gamma.example"),
                (4, "Hero Beta - Orbit Quest", "delta.example"),
                (5, "Hero Beta from Orbit Quest", "epsilon.example"),
                (6, "Orbit Quest character Hero Beta", "zeta.example"),
            )
        ),
    )


class ImageResearchUsageTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.repository = SQLiteUsageRepository(
            Path(self._temporary.name) / "usage.sqlite3"
        )
        await self.repository.initialize()
        settings = _settings(self.repository.database_path)
        query_service = UsageQueryService(
            self.repository,
            timezone=ZoneInfo("UTC"),
            retention_days=30,
            pricing=settings.pricing,
            cost_limits=settings.cost_limits,
        )
        self.recorder = ImageResearchUsageRecorder(
            self.repository, settings, query_service
        )
        self.context = ImageResearchExecutionContext(
            parent_request_id="image-parent",
            guild_id=1,
            channel_id=2,
            user_id=3,
            started_at_utc=NOW,
        )

    async def asyncTearDown(self) -> None:
        await self.repository.aclose()
        self._temporary.cleanup()

    def test_usage_generation_detector_rejects_mixed_capability_surface(self) -> None:
        generation = _detect_usage_generation()
        if generation is _UsageGeneration.LEGACY_V4:
            with patch.object(
                usage_models,
                "SafetyClassifierUsageEvent",
                object,
                create=True,
            ):
                with self.assertRaises(AssertionError):
                    _detect_usage_generation()
            return
        with patch(__name__ + ".find_spec", return_value=None):
            with self.assertRaises(AssertionError):
                _detect_usage_generation()

    async def test_v5_safety_classifier_ledger_is_writable_when_capability_exists(self) -> None:
        if _detect_usage_generation() is _UsageGeneration.LEGACY_V4:
            self.assertIsNone(find_spec("services.usage.safety_classifier_usage"))
            return

        event_type = getattr(usage_models, "SafetyClassifierUsageEvent")
        event_id = getattr(usage_models, "safety_classifier_operation_id")(
            "transitional-bridge", 1
        )
        event = event_type(
            event_id=event_id,
            parent_request_id="transitional-bridge",
            operation_index=1,
            occurred_at_utc=NOW,
            local_usage_date=NOW.date(),
            guild_id=1,
            channel_id=2,
            user_id=3,
            provider_name="deepseek",
            model_name="deepseek-v4-flash",
            operation="safety_classification",
            prompt_version="amas-safety-classifier-v1",
            provider_call_attempted=True,
            outcome="SUCCESS",
            error_category=None,
            action="ALLOW",
            reason=None,
            input_tokens=1,
            output_tokens=2,
            total_tokens=3,
            cached_input_tokens=0,
            estimated_cost=Decimal("0"),
            currency="USD",
            duration_ms=1,
        )
        self.assertTrue(await self.repository.insert_safety_classifier_event(event))
        self.assertEqual(
            await self.repository.get_safety_classifier_events_for_day(NOW.date()),
            (event,),
        )

    async def test_internal_qwen_events_are_stable_and_reject_mismatched_replays(self) -> None:
        inserted = await self.recorder.record(
            context=self.context,
            provider_name="qwen_vision",
            operation_type="visual_evidence_extraction",
            operation_index=1,
            image_count=1,
            visible_text_count=2,
            result=_result(),
        )
        self.assertTrue(inserted)
        self.assertFalse(await self.recorder.record(
            context=self.context,
            provider_name="qwen_vision",
            operation_type="visual_evidence_extraction",
            operation_index=1,
            image_count=1,
            visible_text_count=2,
            result=_result(),
        ))
        connection = sqlite3.connect(self.repository.database_path)
        try:
            row = connection.execute(
                "SELECT provider_name, operation_type, input_tokens, output_tokens, estimated_cost "
                "FROM image_research_usage_events"
            ).fetchone()
        finally:
            connection.close()
        self.assertEqual(("qwen_vision", "visual_evidence_extraction", 7, 11), row[:4])
        self.assertIsNotNone(row[4])

    async def test_qwen_parse_failure_after_provider_result_keeps_provider_usage(self) -> None:
        config = load_bot_settings(Path(__file__).resolve().parents[1] / "config" / "bot_config.json")

        async def generate(_provider: object, _request: object) -> LLMResult:
            return _result(text="{}")

        extractor = QwenVisualEvidenceExtractor(
            object(),
            config.search.image_research.visual_extraction,  # type: ignore[union-attr]
            generate=generate,
            usage_recorder=self.recorder,
        )
        image = ImageInput(
            filename="fixture.png", media_type="image/png", data=b"fixture",
            source_message_id=1, source_author_id=2, source_attachment_id=3,
        )
        with self.assertRaises(VisualExtractionSchemaInvalidError):
            await extractor.extract(
                images=(image,), request_id=self.context.parent_request_id,
                execution_context=self.context,
            )
        connection = sqlite3.connect(self.repository.database_path)
        try:
            row = connection.execute(
                "SELECT outcome, input_tokens, output_tokens, visible_text_count "
                "FROM image_research_usage_events"
            ).fetchone()
        finally:
            connection.close()
        self.assertEqual(("success", 7, 11, 0), row)

    async def test_qwen_circuit_open_does_not_record_an_operation_that_never_started(self) -> None:
        config = load_bot_settings(Path(__file__).resolve().parents[1] / "config" / "bot_config.json")
        wrapper_calls = 0
        provider = _NeverCalledVisualProvider()

        async def generate(_provider: object, _request: object) -> LLMResult:
            nonlocal wrapper_calls
            wrapper_calls += 1
            raise ProviderCallNotAttemptedError("fixture_circuit_open")

        extractor = QwenVisualEvidenceExtractor(
            provider,
            config.search.image_research.visual_extraction,  # type: ignore[union-attr]
            generate=generate,
            usage_recorder=self.recorder,
        )
        with self.assertRaises(ProviderCallNotAttemptedError):
            await extractor.extract(
                images=(_fixture_image(),), request_id=self.context.parent_request_id,
                execution_context=self.context,
            )

        self.assertEqual(wrapper_calls, 1)
        self.assertEqual(provider.calls, 0)
        self.assertEqual(
            await self.repository.get_image_research_events_for_day(NOW.date()), ()
        )

    async def test_qwen_provider_failure_records_one_actual_call(self) -> None:
        config = load_bot_settings(Path(__file__).resolve().parents[1] / "config" / "bot_config.json")
        calls = 0

        async def generate(_provider: object, _request: object) -> LLMResult:
            nonlocal calls
            calls += 1
            raise ProviderTimeoutError("fixture_timeout")

        extractor = QwenVisualEvidenceExtractor(
            object(),
            config.search.image_research.visual_extraction,  # type: ignore[union-attr]
            generate=generate,
            usage_recorder=self.recorder,
        )
        with self.assertRaises(VisualExtractionProviderTimeoutError):
            await extractor.extract(
                images=(_fixture_image(),), request_id=self.context.parent_request_id,
                execution_context=self.context,
            )

        events = await self.repository.get_image_research_events_for_day(NOW.date())
        self.assertEqual(calls, 1)
        self.assertEqual(len(events), 1)
        self.assertEqual((events[0].outcome, events[0].error_category), (
            "timeout", "provider_timeout",
        ))

    async def test_qwen_truncated_retry_records_each_actual_provider_call(self) -> None:
        config = load_bot_settings(Path(__file__).resolve().parents[1] / "config" / "bot_config.json")
        results = iter((
            replace(_result(), finish_reason="length"),
            _result(text="{}"),
        ))
        calls = 0

        async def generate(_provider: object, _request: object) -> LLMResult:
            nonlocal calls
            calls += 1
            return next(results)

        extractor = QwenVisualEvidenceExtractor(
            object(),
            config.search.image_research.visual_extraction,  # type: ignore[union-attr]
            generate=generate,
            usage_recorder=self.recorder,
        )
        with self.assertRaises(VisualExtractionSchemaInvalidError):
            await extractor.extract(
                images=(_fixture_image(),), request_id=self.context.parent_request_id,
                execution_context=self.context,
            )

        events = await self.repository.get_image_research_events_for_day(NOW.date())
        self.assertEqual(calls, 2)
        self.assertEqual(
            [(event.operation_type, event.outcome) for event in events],
            [
                ("visual_evidence_extraction", "success"),
                ("visual_evidence_extraction", "success"),
            ],
        )

    async def test_recorder_ledger_faults_are_best_effort(self) -> None:
        cost_recorder = ImageResearchUsageRecorder(
            self.repository,
            _settings(self.repository.database_path),
            UsageQueryService(
                self.repository,
                timezone=ZoneInfo("UTC"),
                retention_days=30,
                pricing=_settings(self.repository.database_path).pricing,
                cost_limits=_settings(self.repository.database_path).cost_limits,
            ),
            cost_calculator=_ExplodingCostCalculator(),  # type: ignore[arg-type]
        )
        self.assertFalse(await cost_recorder.record(
            context=self.context,
            provider_name="qwen_vision",
            operation_type="visual_evidence_extraction",
            operation_index=1,
            image_count=1,
            result=_result(),
        ))

        failing_repository_recorder = ImageResearchUsageRecorder(
            _ExplodingImageResearchRepository(),  # type: ignore[arg-type]
            _settings(self.repository.database_path),
            UsageQueryService(
                self.repository,
                timezone=ZoneInfo("UTC"),
                retention_days=30,
                pricing=_settings(self.repository.database_path).pricing,
                cost_limits=_settings(self.repository.database_path).cost_limits,
            ),
        )
        self.assertFalse(await failing_repository_recorder.record(
            context=self.context,
            provider_name="qwen_vision",
            operation_type="visual_evidence_extraction",
            operation_index=1,
            image_count=1,
            result=_result(),
        ))
        # Event construction must be contained as well, after the only
        # intentional operation-index fail-fast validation.
        self.assertFalse(await self.recorder.record(
            context=self.context,
            provider_name="qwen_vision",
            operation_type="visual_evidence_extraction",
            operation_index=1,
            image_count=-1,
            result=_result(),
        ))

    async def test_recorder_faults_do_not_mask_one_qwen_provider_result_or_parse_error(self) -> None:
        config = load_bot_settings(Path(__file__).resolve().parents[1] / "config" / "bot_config.json")

        async def assert_parse_failure(recorder: object) -> None:
            calls = 0

            async def generate(_provider: object, _request: object) -> LLMResult:
                nonlocal calls
                calls += 1
                return _result(text="{}")

            extractor = QwenVisualEvidenceExtractor(
                object(),
                config.search.image_research.visual_extraction,  # type: ignore[union-attr]
                generate=generate,
                usage_recorder=recorder,  # type: ignore[arg-type]
            )
            with self.assertRaises(VisualExtractionSchemaInvalidError):
                await extractor.extract(
                    images=(_fixture_image(),), request_id=self.context.parent_request_id,
                    execution_context=self.context,
                )
            self.assertEqual(calls, 1)

        query_service = UsageQueryService(
            self.repository,
            timezone=ZoneInfo("UTC"),
            retention_days=30,
            pricing=_settings(self.repository.database_path).pricing,
            cost_limits=_settings(self.repository.database_path).cost_limits,
        )
        await assert_parse_failure(ImageResearchUsageRecorder(
            self.repository,
            _settings(self.repository.database_path),
            query_service,
            cost_calculator=_ExplodingCostCalculator(),  # type: ignore[arg-type]
        ))
        await assert_parse_failure(ImageResearchUsageRecorder(
            _ExplodingImageResearchRepository(),  # type: ignore[arg-type]
            _settings(self.repository.database_path),
            query_service,
        ))
        await assert_parse_failure(_InvalidEventRecorder(self.recorder))

    async def test_schema_v4_legacy_rows_are_readable_but_not_writable(self) -> None:
        rows = (
            ("legacy-brave-entity", "brave", "image_entity_search"),
            ("legacy-brave-page", "brave", "image_page_fetch"),
            ("legacy-qwen-final", "qwen_vision", "image_research_final_answer"),
            ("legacy-cloud", "google_cloud_vision", "reverse_image_search"),
        )
        connection = sqlite3.connect(self.repository.database_path)
        try:
            connection.executemany(
                """INSERT INTO image_research_usage_events (
                    event_id, parent_request_id, occurred_at_utc, local_usage_date,
                    guild_id, channel_id, user_id, provider_name, operation_type,
                    image_count, visible_text_count, candidate_count, query_count,
                    source_count, resolution_status, consistency_level, evidence_status,
                    input_tokens, output_tokens, cached_input_tokens, estimated_cost,
                    currency, outcome, error_category, duration_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        event_id, "legacy-parent", NOW.isoformat(), NOW.date().isoformat(),
                        1, 2, 3, provider_name, operation_type,
                        1, 0, 0, 0, 0, None, None, None, None, None, None,
                        None, "USD", "success", None, 1,
                    )
                    for event_id, provider_name, operation_type in rows
                ],
            )
            connection.commit()
        finally:
            connection.close()

        events = await self.repository.get_image_research_events_for_day(NOW.date())
        self.assertEqual(
            {(event.provider_name, event.operation_type) for event in events},
            {(provider_name, operation_type) for _, provider_name, operation_type in rows},
        )
        _assert_usage_schema_matches_generation(await self.repository.schema_version())
        if _detect_usage_generation() is _UsageGeneration.SAFETY_CLASSIFIER_V5:
            connection = sqlite3.connect(self.repository.database_path)
            try:
                row = connection.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table' AND name = 'safety_classifier_usage_events'"
                ).fetchone()
            finally:
                connection.close()
            self.assertIsNotNone(row)
        self.assertFalse(await self.recorder.record(
            context=self.context,
            provider_name="brave",
            operation_type="image_entity_search",
            operation_index=1,
            image_count=1,
        ))

    async def test_deepseek_empty_candidate_payload_after_provider_result_keeps_usage(self) -> None:
        resolver = LensResultConsensusResolver(
            DeepSeekLensCandidateExtractor(_StaticDeepSeekProvider(_deepseek_result(text=""))),
            usage_recorder=self.recorder,
        )
        result = SerpApiLensResult(
            search_status="success",
            search_id="fixture",
            duration_ms=1,
            provider_available=True,
            search_invoked=True,
            raw_visual_match_count=1,
            visual_matches=(NormalizedLensVisualMatch(
                position=1,
                title="Example Hero - Example Work",
                source="Fixture",
                source_domain="fixture.example",
                target_url="https://fixture.example/result",
                exact_match=True,
                result_type="visual_match",
            ),),
        )

        consensus = await resolver.resolve(
            result,
            None,
            "Who is this?",
            "external_identification",
            execution_context=self.context,
            image_count=1,
        )

        self.assertEqual("insufficient", consensus.status)
        connection = sqlite3.connect(self.repository.database_path)
        try:
            row = connection.execute(
                "SELECT provider_name, operation_type, outcome, input_tokens, output_tokens "
                "FROM image_research_usage_events"
            ).fetchone()
        finally:
            connection.close()
        self.assertEqual(
            ("deepseek", "lens_candidate_extraction", "success", 5, 9), row
        )

    async def test_deepseek_canonicalizer_records_input_candidate_count_not_group_count(self) -> None:
        proposals = json.dumps({"candidates": [
            {
                "entity_name": "Hero Alpha",
                "entity_type": "character",
                "work_name": "Orbit Quest",
                "aliases": [],
                "work_aliases": [],
                "supporting_result_positions": [1, 2, 3],
            },
            {
                "entity_name": "Hero Beta",
                "entity_type": "character",
                "work_name": "Orbit Quest",
                "aliases": [],
                "work_aliases": [],
                "supporting_result_positions": [4, 5, 6],
            },
        ]})
        provider = _SequenceDeepSeekProvider((
            _deepseek_result(text=proposals),
            _deepseek_result(text=json.dumps({"groups": []})),
        ))
        resolver = LensResultConsensusResolver(
            DeepSeekLensCandidateExtractor(provider),
            candidate_canonicalizer=DeepSeekLensCandidateCanonicalizer(provider),
            usage_recorder=self.recorder,
        )
        result = SerpApiLensResult(
            search_status="success",
            search_id="fixture",
            duration_ms=1,
            provider_available=True,
            search_invoked=True,
            raw_visual_match_count=6,
            visual_matches=tuple(
                NormalizedLensVisualMatch(
                    position=position,
                    title=title,
                    source="Fixture",
                    source_domain=domain,
                    target_url=f"https://{domain}/result-{position}",
                    exact_match=position in {1, 4},
                    result_type="visual_match",
                )
                for position, title, domain in (
                    (1, "Hero Alpha - Orbit Quest", "alpha.example"),
                    (2, "Hero Alpha from Orbit Quest", "beta.example"),
                    (3, "Orbit Quest character Hero Alpha", "gamma.example"),
                    (4, "Hero Beta - Orbit Quest", "delta.example"),
                    (5, "Hero Beta from Orbit Quest", "epsilon.example"),
                    (6, "Orbit Quest character Hero Beta", "zeta.example"),
                )
            ),
        )

        await resolver.resolve(
            result,
            None,
            "Who is this?",
            "external_identification",
            execution_context=self.context,
            image_count=1,
        )

        events = await self.repository.get_image_research_events_for_day(NOW.date())
        by_operation = {event.operation_type: event for event in events}
        self.assertEqual(provider.calls, 2)
        self.assertEqual(by_operation["lens_candidate_extraction"].candidate_count, 2)
        self.assertEqual(by_operation["lens_candidate_canonicalization"].candidate_count, 2)

    async def test_canonicalizer_parse_and_provider_failures_keep_input_candidate_count(self) -> None:
        proposals = json.dumps({"candidates": [
            {
                "entity_name": "Hero Alpha", "entity_type": "character",
                "work_name": "Orbit Quest", "aliases": [], "work_aliases": [],
                "supporting_result_positions": [1, 2, 3],
            },
            {
                "entity_name": "Hero Beta", "entity_type": "character",
                "work_name": "Orbit Quest", "aliases": [], "work_aliases": [],
                "supporting_result_positions": [4, 5, 6],
            },
        ]})
        lens_result = _canonicalization_lens_result()

        parse_provider = _SequenceDeepSeekProvider((
            _deepseek_result(text=proposals), _deepseek_result(text="not-json"),
        ))
        await LensResultConsensusResolver(
            DeepSeekLensCandidateExtractor(parse_provider),
            candidate_canonicalizer=DeepSeekLensCandidateCanonicalizer(parse_provider),
            usage_recorder=self.recorder,
        ).resolve(
            lens_result, None, "Who is this?", "external_identification",
            execution_context=self.context, image_count=1,
        )
        parse_events = await self.repository.get_image_research_events_for_day(NOW.date())
        self.assertEqual(
            next(event for event in parse_events if event.operation_type == "lens_candidate_canonicalization").candidate_count,
            2,
        )

        other_context = replace(self.context, parent_request_id="provider-failure")
        await LensResultConsensusResolver(
            _StaticLensExtractor(proposals),
            candidate_canonicalizer=_FailingCanonicalizer(),
            usage_recorder=self.recorder,
        ).resolve(
            lens_result, None, "Who is this?", "external_identification",
            execution_context=other_context, image_count=1,
        )
        events = await self.repository.get_image_research_events_for_day(NOW.date())
        failure = next(
            event for event in events
            if event.parent_request_id == other_context.parent_request_id
        )
        self.assertEqual((failure.operation_type, failure.candidate_count, failure.outcome), (
            "lens_candidate_canonicalization", 2, "timeout",
        ))

    def test_provider_operation_matrix_is_fail_closed_but_legacy_rows_stay_readable(self) -> None:
        common = dict(
            event_id="event", parent_request_id="parent", occurred_at_utc=NOW,
            local_usage_date=NOW.date(), guild_id=1, channel_id=2, user_id=3,
            image_count=1, visible_text_count=0, candidate_count=0, query_count=0,
            source_count=0, resolution_status=None, consistency_level=None,
            evidence_status=None, input_tokens=None, output_tokens=None,
            cached_input_tokens=None, estimated_cost=None, currency="USD",
            outcome="success", error_category=None, duration_ms=1,
        )
        ImageResearchUsageEvent(
            **common, provider_name="qwen_vision",
            operation_type="image_research_final_answer",
        )
        ImageResearchUsageEvent(
            **common, provider_name="google_cloud_vision",
            operation_type="reverse_image_search",
        )
        ImageResearchUsageEvent(
            **common, provider_name="brave",
            operation_type="image_entity_search",
        )
        ImageResearchUsageEvent(
            **common, provider_name="brave",
            operation_type="image_page_fetch",
        )
        for provider_name, operation_type in (
            ("google_cloud_vision", "visual_evidence_extraction"),
            ("deepseek", "image_research_final_answer"),
            ("qwen_vision", "lens_candidate_extraction"),
        ):
            with self.assertRaises(ValueError):
                ImageResearchUsageEvent(
                    **common,
                    provider_name=provider_name,
                    operation_type=operation_type,
                )


if __name__ == "__main__":
    unittest.main()
