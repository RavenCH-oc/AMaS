from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import unittest

from services.config_loader import PageFetchSettings
from services.search.models import (
    EvidenceLevel,
    SearchDecision,
    SearchEvidenceBundle,
    SearchEvidenceItem,
    SearchMode,
    SearchPlan,
    SearchQuery,
    SourceType,
)
from services.search.page_models import FetchedPage, PageEvidenceLevel, PageFetchStatus
from services.search.html_content_extractor import HtmlContentExtractor
from services.search.page_research_service import (
    PageResearchExecutionError,
    PageResearchService,
)
from services.search.source_selector import EvidenceTextMappingError


def _settings() -> PageFetchSettings:
    return PageFetchSettings(
        True, 15.0, 5.0, 1, 3, 3, 10.0, 4, 2_000_000, 6_000_000,
        1_000_000, 60_000, 120_000, 8, 20, 1800, 80, 24_000,
        frozenset({"text/html", "text/plain"}), "AMI-DiscordBot/1.0", False,
        True, True, True, True, True,
    )


class _Fetcher:
    async def fetch_selected(self, selected: tuple[SearchEvidenceItem, ...]) -> tuple[FetchedPage, ...]:
        item = selected[0]
        content = """<article><h1>Widget X100 Release</h1>
        <p>The official Widget X100 version 2.0 release is available now for supported systems.</p>
        <p>Version 2.0 adds the requested security fixes and documents the release date.</p>
        <p>This paragraph provides additional official release details for Widget X100 users.</p>
        <p>Compatibility, installation guidance, and a changelog are included so that users can
        compare this Widget X100 version with their current deployment before upgrading.</p>
        </article>"""
        return (FetchedPage(
            page_id="page-1", source_result_id=item.result_id, original_url=item.url,
            final_url=item.url, source_domain=item.source_domain,
            status=PageFetchStatus.SUCCESS, http_status=200, content_type="text/html",
            charset="utf-8", title=None, raw_byte_count=len(content.encode()),
            decoded_character_count=len(content), redirect_count=0,
            fetched_at_utc=datetime.now(timezone.utc), duration_ms=1,
            content=content, error_code=None,
        ),)


class _PagesFetcher:
    def __init__(self, pages: tuple[FetchedPage, ...]) -> None:
        self._pages = pages

    async def fetch_selected(self, selected: tuple[SearchEvidenceItem, ...]) -> tuple[FetchedPage, ...]:
        del selected
        return self._pages


class _ReplacementFetcher:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    async def fetch_selected(self, selected: tuple[SearchEvidenceItem, ...]) -> tuple[FetchedPage, ...]:
        self.calls.append(tuple(item.result_id for item in selected))
        pages: list[FetchedPage] = []
        for item in selected:
            if item.result_id == "brave-result-1":
                pages.append(FetchedPage(
                    page_id=f"page-{item.citation_id}", source_result_id=item.result_id,
                    original_url=item.url, final_url=item.url, source_domain=item.source_domain,
                    status=PageFetchStatus.HTTP_ERROR, http_status=403, content_type=None,
                    charset=None, title=None, raw_byte_count=0, decoded_character_count=0,
                    redirect_count=0, fetched_at_utc=datetime.now(timezone.utc),
                    duration_ms=1, content=None, error_code="http_403",
                ))
            else:
                pages.append(_page(item, content=_GOOD_HTML))
        return tuple(pages)


class _FailingHtmlExtractor:
    def __init__(self) -> None:
        self._delegate = HtmlContentExtractor(max_characters=60_000)

    def extract_html(self, html: str):  # type: ignore[no-untyped-def]
        if "EXTRACTION_FAILURE" in html:
            raise TypeError("fixture_extraction_failure")
        return self._delegate.extract_html(html)

    def extract_plain_text(self, text: str):  # type: ignore[no-untyped-def]
        return self._delegate.extract_plain_text(text)


class _RecordingHealth:
    def __init__(self) -> None:
        self.statuses: list[str] = []

    async def record_page_fetch_started(self, count: int) -> None:
        del count

    async def record_page_fetch_result(self, *, status: str, raw_bytes: int, injection_detected: bool = False) -> None:
        del raw_bytes, injection_detected
        self.statuses.append(status)


def _item(index: int) -> SearchEvidenceItem:
    return SearchEvidenceItem(
        citation_id=index, title=f"Official Widget X100 {index}",
        source_domain=f"source{index}.example", url=f"https://source{index}.example/widget-x100",
        snippet="Widget X100 version 2.0", published_at=None, rank=index,
        source_type=SourceType.OFFICIAL, originating_query_index=1,
        result_id=f"brave-result-{index}",
    )


def _page(item: SearchEvidenceItem, *, content: str) -> FetchedPage:
    return FetchedPage(
        page_id=f"page-{item.citation_id}", source_result_id=item.result_id,
        original_url=item.url, final_url=item.url, source_domain=item.source_domain,
        status=PageFetchStatus.SUCCESS, http_status=200, content_type="text/html",
        charset="utf-8", title=None, raw_byte_count=len(content.encode()),
        decoded_character_count=len(content), redirect_count=0,
        fetched_at_utc=datetime.now(timezone.utc), duration_ms=1,
        content=content, error_code=None,
    )


def _bundle_and_plan(count: int) -> tuple[SearchEvidenceBundle, SearchPlan]:
    items = tuple(_item(index) for index in range(1, count + 1))
    bundle = SearchEvidenceBundle(
        "Current widget version", EvidenceLevel.STRONG, items,
        datetime.now(timezone.utc), (), (),
    )
    decision = SearchDecision(SearchMode.REQUIRED, ("version",), (), "high", False, True)
    plan = SearchPlan(
        decision, (SearchQuery("q1", "Widget X100 version", "user_explicit", 1),),
        False, ("official",), False,
    )
    return bundle, plan


_GOOD_HTML = """<article>
<p>Widget X100 version 2.0 is now available with official product details and supported features.</p>
<p>The Widget X100 official release documentation describes compatibility, availability, and version information.</p>
<p>Additional Widget X100 release notes provide useful current product details for verification.</p>
</article>"""


class PageResearchServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_logs_typed_evidence_text_mapping_before_relevance_selection(self) -> None:
        bundle, plan = _bundle_and_plan(1)

        with self.assertLogs("services.search.page_research_service", level="INFO") as logs:
            await PageResearchService(_settings(), _Fetcher()).research(
                bundle, plan, user_query="Widget X100 version", request_id="text-map-1"
            )

        message = "\n".join(logs.output)
        self.assertIn("evidence_input_type=SearchEvidenceItem", message)
        self.assertIn("evidence_objects_received_count=1", message)
        self.assertIn("nonempty_title_count=1", message)
        self.assertIn("nonempty_snippet_count=1", message)
        self.assertIn("title_field_name_used=SearchEvidenceItem.title", message)
        self.assertIn("snippet_field_name_used=SearchEvidenceItem.snippet", message)

    async def test_empty_evidence_text_mapping_fails_before_low_relevance_rejection(self) -> None:
        # Production dataclass validation prevents this shape.  Bypass it only
        # to cover the defensive mapping boundary itself.
        item = object.__new__(SearchEvidenceItem)
        object.__setattr__(item, "title", "")
        object.__setattr__(item, "snippet", "")
        bundle = object.__new__(SearchEvidenceBundle)
        object.__setattr__(bundle, "items", (item,))
        _, plan = _bundle_and_plan(1)

        with self.assertLogs("services.search.page_research_service", level="ERROR") as logs:
            with self.assertRaises(PageResearchExecutionError) as caught:
                await PageResearchService(_settings(), _Fetcher()).research(
                    bundle,  # type: ignore[arg-type]
                    plan, user_query="Widget X100 version", request_id="text-map-2"
                )

        self.assertEqual("image_page_selection", caught.exception.stage)
        self.assertIsInstance(caught.exception.__cause__, EvidenceTextMappingError)
        message = "\n".join(logs.output)
        self.assertIn("error_category=evidence_text_mapping_empty", message)
        self.assertNotIn("candidate_relevance_below_threshold", message)

    async def test_only_bundle_sources_become_traceable_page_passages(self) -> None:
        item = SearchEvidenceItem(
            citation_id=1, title="Official Widget X100", source_domain="example.com",
            url="https://example.com/widget-x100", snippet="Widget X100 version 2.0",
            published_at=None, rank=1, source_type=SourceType.OFFICIAL,
            originating_query_index=1, result_id="brave-result-1",
        )
        bundle = SearchEvidenceBundle(
            "Current widget version", EvidenceLevel.STRONG, (item,),
            datetime.now(timezone.utc), (), (),
        )
        decision = SearchDecision(SearchMode.REQUIRED, ("version",), (), "high", False, True)
        plan = SearchPlan(
            decision, (SearchQuery("q1", "Widget X100 version", "user_explicit", 1),),
            False, ("official",), False,
        )
        result = await PageResearchService(_settings(), _Fetcher()).research(
            bundle, plan, user_query="Widget X100 version"
        )
        self.assertEqual(("brave-result-1",), result.selected_result_ids)
        self.assertIsNotNone(result.bundle)
        assert result.bundle is not None
        self.assertIn(result.bundle.evidence_level, {PageEvidenceLevel.MODERATE, PageEvidenceLevel.STRONG})
        self.assertTrue(result.bundle.passages)
        self.assertTrue(all(item.passage_id.startswith("1:p") for item in result.bundle.passages))
        self.assertTrue(all("Widget X100" in item.text for item in result.bundle.passages))

    async def test_failed_page_fetch_is_replaced_by_next_ranked_source(self) -> None:
        bundle, plan = _bundle_and_plan(2)
        fetcher = _ReplacementFetcher()
        service = PageResearchService(
            replace(_settings(), max_pages_per_request=1), fetcher  # type: ignore[arg-type]
        )

        with self.assertLogs("services.search.page_research_service", level="INFO") as logs:
            result = await service.research(
                bundle, plan, user_query="Widget X100 version", request_id="replacement-1"
            )

        self.assertEqual(
            [("brave-result-1",), ("brave-result-2",)], fetcher.calls
        )
        self.assertEqual(
            ("brave-result-1", "brave-result-2"), result.selected_result_ids
        )
        self.assertEqual(1, result.fetch_success_count)
        self.assertEqual(1, result.fetch_failed_count)
        self.assertEqual(1, result.replacement_source_count)
        self.assertEqual(1, result.replacement_candidate_pool_count)
        self.assertEqual(1, result.replacement_attempt_count)
        self.assertFalse(result.snippet_only_fallback_used)
        self.assertIsNotNone(result.bundle)
        message = "\n".join(logs.output)
        self.assertIn("fetch_success_count=1", message)
        self.assertIn("fetch_failed_count=1", message)
        self.assertIn("replacement_source_count=1", message)
        self.assertIn("replacement_candidate_pool_count=1", message)
        self.assertIn("replacement_attempt_count=1", message)

    async def test_one_extraction_failure_keeps_other_page_evidence(self) -> None:
        bundle, plan = _bundle_and_plan(2)
        pages = (
            _page(bundle.items[0], content="<article>EXTRACTION_FAILURE</article>"),
            _page(bundle.items[1], content=_GOOD_HTML),
        )
        health = _RecordingHealth()
        service = PageResearchService(
            _settings(), _PagesFetcher(pages), health_registry=health  # type: ignore[arg-type]
        )
        service._extractor = _FailingHtmlExtractor()  # type: ignore[assignment]

        with self.assertLogs("services.search.page_research_service", level="WARNING") as logs:
            result = await service.research(
                bundle, plan, user_query="Widget X100 version", request_id="request-1"
            )

        self.assertIsNotNone(result.bundle)
        self.assertEqual(1, len(result.extracted_documents))
        self.assertEqual(1, result.failed_page_count)
        self.assertEqual(["extraction_failed", "success"], health.statuses)
        message = "\n".join(logs.output)
        self.assertIn("request_id=request-1", message)
        self.assertIn("stage=image_page_extraction", message)
        self.assertIn("domain=source1.example", message)
        self.assertIn("error_type=TypeError", message)
        self.assertNotIn("EXTRACTION_FAILURE", message)

    async def test_all_extraction_failures_raise_page_research_error(self) -> None:
        bundle, plan = _bundle_and_plan(2)
        pages = tuple(
            _page(item, content="<article>EXTRACTION_FAILURE</article>")
            for item in bundle.items
        )
        service = PageResearchService(_settings(), _PagesFetcher(pages))
        service._extractor = _FailingHtmlExtractor()  # type: ignore[assignment]

        with self.assertRaises(PageResearchExecutionError) as caught:
            await service.research(
                bundle, plan, user_query="Widget X100 version", request_id="request-2"
            )

        self.assertEqual("image_page_extraction", caught.exception.stage)
        self.assertIsInstance(caught.exception.__cause__, TypeError)
