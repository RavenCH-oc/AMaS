"""Offline end-to-end regression coverage for Phase 17D page research."""

from __future__ import annotations

import json
import logging
import unittest
from datetime import datetime, timezone
from pathlib import Path

from services.config_loader import load_bot_settings
from services.application.lifecycle import ApplicationLifecycle
from services.image_input import ImageInput
from services.llm.base import LLMProvider, ProviderCapabilities
from services.search.evidence_bundle_builder import EvidenceBundleBuilder
from services.search.entity_resolver import EntityResolver
from services.search.entity_models import EntityResolutionStatus
from services.search.image_research_orchestrator import (
    ImageResearchOrchestrator,
    ImageResearchSearchError,
)
from services.search.models import (
    EvidenceLevel,
    SearchExecutionContext,
    SearchEvidenceBundle,
    SearchOverride,
    SearchPolicyInput,
    SearchQuery,
    SearchResponse,
    SearchResultItem,
    SourceType,
)
from services.search.page_models import (
    FetchedPage,
    PageEvidenceBundle,
    PageEvidenceLevel,
    PageFetchStatus,
)
from services.search.page_research_service import (
    PageResearchExecutionError,
    PageResearchService,
)
from services.search.qwen_visual_evidence_extractor import QwenVisualEvidenceExtractor
from services.search.search_orchestrator import (
    SearchExecutionFailedError,
    SearchOrchestrator,
)
from services.search.search_plan_builder import SearchPlanBuilder
from services.search.search_policy_engine import SearchPolicyEngine
from services.search.search_result_normalizer import SearchResultNormalizer
from services.observability.health_registry import HealthRegistry
from services.usage.models import LLMResult, ProviderUsage
from services.chat_service import _select_output_evidence


ROOT = Path(__file__).resolve().parents[1]


def _settings():
    return load_bot_settings(ROOT / "config" / "bot_config.json")


def _image() -> ImageInput:
    return ImageInput(
        data=b"jpeg", media_type="image/jpeg", filename="fixture.jpg",
        source_message_id=1, source_author_id=2, source_attachment_id=3,
    )


def _context() -> SearchExecutionContext:
    return SearchExecutionContext(
        "page-pipeline-request", 1, 2, 3, datetime.now(timezone.utc)
    )


def _visual_payload() -> str:
    return json.dumps({
        "status": "sufficient",
        "visible_text_items": [{
            "text": "BrandX X200 Pro", "normalized_text": "BrandX X200 Pro",
            "confidence": 0.99, "source_image_index": 0,
            "region_hint": "center", "directly_visible": True,
            "searchable": True,
        }],
        "object_clues": [], "distinctive_features": [], "date_clues": [],
        "visible_brand_candidates": ["BrandX"],
        "visible_model_candidates": ["X200 Pro"],
        "visible_version_candidates": [],
        "evidence_summary": "Direct product name is visible.",
        "uncertainty_notes": [],
    })


class _VisualProvider(LLMProvider):
    def __init__(self) -> None:
        self.calls = 0

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(True, True, 4, frozenset({"image/jpeg"}))

    async def generate_request(self, request):  # type: ignore[no-untyped-def]
        self.calls += 1
        return LLMResult(
            _visual_payload(), "qwen_vision", "qwen3.7-plus",
            ProviderUsage("qwen_vision", "qwen3.7-plus", 1, 1, 2, 0, len(request.images), True),
            "stop", 1,
        )


class _FourResultProvider:
    provider_name = "fake_brave"

    def __init__(self, *, source_type: SourceType = SourceType.OFFICIAL) -> None:
        self.calls: list[SearchQuery] = []
        self._source_type = source_type

    async def search(
        self, query: SearchQuery, context: SearchExecutionContext
    ) -> SearchResponse:
        del context
        self.calls.append(query)
        now = datetime.now(timezone.utc)
        items = tuple(
            SearchResultItem(
                result_id=f"result-{index}", title=f"BrandX X200 Pro source {index}",
                url=f"https://source{index}.example/x200", snippet="BrandX X200 Pro release details.",
                source_domain=f"source{index}.example", published_at=None,
                retrieved_at_utc=now, rank=index, source_type=self._source_type,
                provider_name=self.provider_name,
            )
            for index in range(1, 5)
        )
        return SearchResponse(query, items, self.provider_name, 1, True)


class _MixedPageFetcher:
    def __init__(self) -> None:
        self.selected = ()

    async def fetch_selected(self, selected):  # type: ignore[no-untyped-def]
        self.selected = selected
        pages: list[FetchedPage] = []
        for index, item in enumerate(selected, start=1):
            if index <= 2:
                content = (
                    "BrandX X200 Pro is the current product. "
                    "This official release page documents specifications and availability. "
                    "The page provides independently verifiable product information."
                )
                pages.append(FetchedPage(
                    page_id=f"page-{index}", source_result_id=item.result_id,
                    original_url=item.url, final_url=item.url,
                    source_domain=item.source_domain, status=PageFetchStatus.SUCCESS,
                    http_status=200, content_type="text/html", charset="utf-8", title=None,
                    raw_byte_count=len(content.encode()), decoded_character_count=len(content),
                    redirect_count=0, fetched_at_utc=datetime.now(timezone.utc), duration_ms=1,
                    content=f"<article><p>{content}</p></article>", error_code=None,
                ))
            else:
                pages.append(FetchedPage(
                    page_id=f"page-{index}", source_result_id=item.result_id,
                    original_url=item.url, final_url=item.url,
                    source_domain=item.source_domain, status=PageFetchStatus.HTTP_ERROR,
                    http_status=503, content_type=None, charset=None, title=None,
                    raw_byte_count=0, decoded_character_count=0, redirect_count=0,
                    fetched_at_utc=datetime.now(timezone.utc), duration_ms=1,
                    content=None, error_code="http_503",
                ))
        return tuple(pages)


class _EmptyPageFetcher:
    async def fetch_selected(self, selected):  # type: ignore[no-untyped-def]
        return ()


class _AllFailedPageFetcher:
    async def fetch_selected(self, selected):  # type: ignore[no-untyped-def]
        pages: list[FetchedPage] = []
        for item in selected:
            pages.append(FetchedPage(
                page_id=f"page-{item.citation_id}", source_result_id=item.result_id,
                original_url=item.url, final_url=item.url, source_domain=item.source_domain,
                status=PageFetchStatus.HTTP_ERROR, http_status=403, content_type=None,
                charset=None, title=None, raw_byte_count=0, decoded_character_count=0,
                redirect_count=0, fetched_at_utc=datetime.now(timezone.utc), duration_ms=1,
                content=None, error_code="http_403",
            ))
        return tuple(pages)


class _BrokenPageFetcher:
    async def fetch_selected(self, selected):  # type: ignore[no-untyped-def]
        del selected
        raise TypeError("fixture_page_fetch_type_mismatch")


class _RecordingSearchUsage:
    def __init__(self) -> None:
        self.reservation = object()
        self.released: list[object] = []

    async def reserve_event(self, context, *, ttl_seconds):  # type: ignore[no-untyped-def]
        del context, ttl_seconds
        return self.reservation

    async def record_success(self, response, context, *, query_index):  # type: ignore[no-untyped-def]
        del response, context, query_index
        return True

    async def release(self, reservation):  # type: ignore[no-untyped-def]
        self.released.append(reservation)


class _RecordingResolver:
    def __init__(self, delegate: EntityResolver) -> None:
        self._delegate = delegate
        self.bundles: list[object] = []

    def resolve(self, **kwargs):  # type: ignore[no-untyped-def]
        self.bundles.append(kwargs["page_bundle"])
        return self._delegate.resolve(**kwargs)


class _RecordingImageResearchUsage:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    async def record(self, **kwargs: object) -> None:
        self.events.append(kwargs)


def _search_orchestrator(
    fetcher, *, health_registry: HealthRegistry | None = None,
    provider: _FourResultProvider | None = None,
) -> SearchOrchestrator:  # type: ignore[no-untyped-def]
    config = _settings()
    assert config.search.execution is not None
    assert config.search.page_fetch is not None
    return SearchOrchestrator(
        config.search,
        SearchPolicyEngine(config.search.policy, config.search.image_research),
        SearchPlanBuilder(config.search.policy),
        provider=provider or _FourResultProvider(), is_fake_provider=True,
        result_normalizer=SearchResultNormalizer(
            config.search.execution, config.search.source_preferences,
        ),
        bundle_builder=EvidenceBundleBuilder(config.search.execution),
        page_research_service=PageResearchService(
            config.search.page_fetch, fetcher, health_registry=health_registry
        ),
        health_registry=health_registry,
    )


class ImageResearchPagePipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_prepared_path_keeps_tuple_page_evidence_until_final_bundle(self) -> None:
        config = _settings()
        research = config.search.image_research
        assert research is not None
        fetcher = _MixedPageFetcher()
        health = HealthRegistry(
            ApplicationLifecycle(), recent_error_capacity=10, rate_limits_enabled=True
        )
        orchestrator = _search_orchestrator(fetcher, health_registry=health)
        resolver = _RecordingResolver(EntityResolver(research.entity_resolution))
        usage = _RecordingImageResearchUsage()
        prepared = await ImageResearchOrchestrator(
            settings=research,
            visual_extractor=QwenVisualEvidenceExtractor(_VisualProvider(), research.visual_extraction),
            search_orchestrator=orchestrator,
            entity_resolver=resolver,  # type: ignore[arg-type]
            usage_recorder=usage,  # type: ignore[arg-type]
        ).prepare(
            user_text="Please verify this current product.", images=(_image(),),
            context=_context(),
        )

        assert prepared is not None
        assert prepared.search_result is not None
        assert prepared.final_bundle is not None
        self.assertTrue(prepared.requires_final_qwen)
        self.assertEqual(len(fetcher.selected), 4)
        self.assertFalse(hasattr(prepared.search_result, "fetched_pages"))
        self.assertIsInstance(prepared.search_result.scratch.fetched_pages, tuple)
        self.assertEqual(len(prepared.search_result.scratch.fetched_pages), 4)
        self.assertIsNotNone(prepared.search_result.page_evidence_bundle)
        self.assertTrue(prepared.final_bundle.supporting_passages)
        self.assertTrue(prepared.final_bundle.citation_sources)
        self.assertEqual(len(resolver.bundles), 1)
        self.assertIsInstance(resolver.bundles[0], PageEvidenceBundle)
        # Phase 3B-2 keeps Brave/page HTTP accounting in the external
        # search ledger.  The image-research LLM ledger is not a fallback
        # shadow ledger for page fetches.
        self.assertEqual([], usage.events)

    async def test_related_non_official_results_reach_page_fetch_with_safe_counts(self) -> None:
        config = _settings()
        research = config.search.image_research
        assert research is not None
        fetcher = _MixedPageFetcher()
        search = _search_orchestrator(
            fetcher,
            provider=_FourResultProvider(source_type=SourceType.NEWS),
        )
        with self.assertLogs("services.search", level="INFO") as logs:
            prepared = await ImageResearchOrchestrator(
                settings=research,
                visual_extractor=QwenVisualEvidenceExtractor(
                    _VisualProvider(), research.visual_extraction
                ),
                search_orchestrator=search,
            ).prepare(
                user_text="Please verify this current product.", images=(_image(),),
                context=_context(),
            )

        assert prepared is not None
        self.assertEqual(4, len(fetcher.selected))
        output = "\n".join(logs.output)
        self.assertIn("raw_result_count=", output)
        self.assertIn("deduplicated_result_count=", output)
        self.assertIn("candidate_input_type=EntityCandidate", output)
        self.assertIn("candidate_objects_received_count=1", output)
        self.assertIn("candidate_names_extracted_count=1", output)
        self.assertIn("candidate_aliases_extracted_count=0", output)
        self.assertIn("empty_candidate_name_count=0", output)
        self.assertIn("brand_token_count=1", output)
        self.assertIn("family_token_count=0", output)
        self.assertIn("model_token_count=3", output)
        self.assertIn("candidate_evidence_pair_count=4", output)
        self.assertIn("normalized_candidate_name_nonempty_count=4", output)
        self.assertIn("normalized_evidence_title_nonempty_count=4", output)
        self.assertIn("normalized_evidence_snippet_nonempty_count=4", output)
        self.assertIn("candidate_token_comparison_count=", output)
        self.assertIn("brand_token_comparison_count=", output)
        self.assertIn("family_token_comparison_count=", output)
        self.assertIn("model_token_group_evaluated_count=4", output)
        self.assertIn("model_token_group_matched_count=", output)
        self.assertIn("compact_model_comparison_count=4", output)
        self.assertIn("compact_model_match_count=", output)
        self.assertIn("model_identity_group_count=4", output)
        self.assertIn("model_identity_token_count=", output)
        self.assertIn("invalid_model_identity_group_count=0", output)
        self.assertIn("oversized_model_identity_group_count=0", output)
        self.assertIn("compact_model_identity_nonempty_count=4", output)
        self.assertIn("model_identity_full_match_count=", output)
        self.assertIn("model_identity_partial_match_count=", output)
        self.assertIn("relevance_threshold=", output)
        self.assertIn("relevance_score_bucket_counts=", output)
        self.assertIn("exact_name_match_count=", output)
        self.assertIn("alias_match_count=", output)
        self.assertIn("brand_match_count=", output)
        self.assertIn("family_match_count=", output)
        self.assertIn("model_match_count=", output)
        self.assertIn("title_match_count=", output)
        self.assertIn("snippet_match_count=", output)
        self.assertIn("relevance_accepted_count=", output)
        self.assertIn("relevance_rejected_count=", output)
        self.assertIn("official_source_count=0", output)
        self.assertIn("page_fetch_candidate_count=4", output)
        self.assertIn("snippet_evidence_count=", output)
        self.assertIn("rejection_reason_counts=", output)

    async def test_empty_page_fetch_is_a_safe_snippet_only_result(self) -> None:
        config = _settings()
        assert config.search.execution is not None
        assert config.search.page_fetch is not None
        service = PageResearchService(config.search.page_fetch, _EmptyPageFetcher())
        search = _search_orchestrator(_EmptyPageFetcher())
        decision = search._policy_engine.decide(  # type: ignore[attr-defined]
            SearchPolicyInput("BrandX X200 Pro", is_explicit_search_command=True),
            override=SearchOverride.FORCE_SEARCH,
        )
        plan = search._plan_builder.build(decision, "BrandX X200 Pro")  # type: ignore[attr-defined]
        response = await search._provider.search(plan.queries[0], _context())  # type: ignore[union-attr]
        normalized = SearchResultNormalizer(
            config.search.execution, config.search.source_preferences
        ).normalize((response,))
        assessment = search._evidence_evaluator.assess(  # type: ignore[attr-defined]
            decision, plan, normalized
        )
        bundle = EvidenceBundleBuilder(config.search.execution).build(
            plan, normalized, assessment
        )
        result = await service.research(bundle, plan, user_query="BrandX X200 Pro")
        self.assertEqual(result.fetched_pages, ())
        self.assertIsNone(result.bundle)

    async def test_no_usable_page_passages_use_snippet_only_fallback(self) -> None:
        config = _settings()
        research = config.search.image_research
        assert research is not None
        visual_provider = _VisualProvider()
        prepared = await ImageResearchOrchestrator(
            settings=research,
            visual_extractor=QwenVisualEvidenceExtractor(
                visual_provider, research.visual_extraction
            ),
            search_orchestrator=_search_orchestrator(_AllFailedPageFetcher()),
        ).prepare(
            user_text="Please verify this current product.", images=(_image(),),
            context=_context(),
        )
        self.assertEqual(1, visual_provider.calls)
        assert prepared is not None
        assert prepared.search_result is not None
        self.assertTrue(prepared.requires_final_qwen)
        self.assertIsNone(prepared.search_result.page_evidence_bundle)
        self.assertIsNotNone(prepared.search_result.evidence_bundle)
        self.assertTrue(prepared.search_result.scratch.fetched_pages)
        self.assertTrue(all(
            page.status is PageFetchStatus.HTTP_ERROR
            for page in prepared.search_result.scratch.fetched_pages
        ))
        self.assertIsNone(prepared.final_bundle)
        assert prepared.resolution is not None
        self.assertIs(prepared.resolution.status, EntityResolutionStatus.PROBABLE)

    async def test_page_fetch_type_error_is_logged_with_stage_and_chained_fail_closed(self) -> None:
        config = _settings()
        research = config.search.image_research
        assert research is not None
        search = _search_orchestrator(_BrokenPageFetcher())
        usage = _RecordingSearchUsage()
        search.set_usage_accounting(usage)  # type: ignore[arg-type]
        with self.assertLogs("services.search.search_orchestrator", level="ERROR") as logs:
            with self.assertRaises(ImageResearchSearchError) as caught:
                await ImageResearchOrchestrator(
                    settings=research,
                    visual_extractor=QwenVisualEvidenceExtractor(
                        _VisualProvider(), research.visual_extraction
                    ),
                    search_orchestrator=search,
                ).prepare(
                    user_text="Please verify this current product.", images=(_image(),),
                    context=_context(),
                )
        self.assertIsInstance(caught.exception.__cause__, SearchExecutionFailedError)
        assert caught.exception.__cause__ is not None
        self.assertIsInstance(caught.exception.__cause__.__cause__, PageResearchExecutionError)
        self.assertIn("stage=image_page_fetch", "\n".join(logs.output))
        self.assertIn("error_type=TypeError", "\n".join(logs.output))
        self.assertIsNotNone(logs.records[0].exc_info)
        self.assertEqual(usage.released, [usage.reservation])


class SearchEvidenceSelectionTests(unittest.TestCase):
    def test_no_page_bundle_uses_snippet_evidence_fallback(self) -> None:
        snippet_bundle = SearchEvidenceBundle(
            "Snippet evidence", EvidenceLevel.WEAK, (),
            datetime.now(timezone.utc), (), (),
        )
        self.assertIs(
            snippet_bundle,
            _select_output_evidence(None, snippet_bundle),
        )

    def test_empty_page_bundle_does_not_mask_snippet_evidence(self) -> None:
        snippet_bundle = SearchEvidenceBundle(
            "Snippet evidence", EvidenceLevel.WEAK, (),
            datetime.now(timezone.utc), (), (),
        )
        empty_page_bundle = PageEvidenceBundle(
            evidence_level=PageEvidenceLevel.NONE,
            sources=(), passages=(), limitations=(),
        )
        self.assertIs(
            snippet_bundle,
            _select_output_evidence(empty_page_bundle, snippet_bundle),
        )


class HttpxLoggingTests(unittest.TestCase):
    def test_httpx_request_logger_is_not_enabled_at_info(self) -> None:
        from services.observability.logging_config import configure_logging

        root = logging.getLogger()
        original_handlers = list(root.handlers)
        try:
            root.handlers.clear()
            configure_logging(level="INFO")
            self.assertGreaterEqual(logging.getLogger("httpx").level, logging.WARNING)
        finally:
            root.handlers.clear()
            root.handlers.extend(original_handlers)
