"""Offline regression coverage for RX 9050 official-evidence handling."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone
from pathlib import Path

from services.config_loader import load_bot_settings
from services.search.entity_candidate_generator import EntityCandidateGenerator
from services.search.entity_resolver import EntityResolver
from services.search.entity_models import EntityResolutionStatus
from services.search.final_image_research_bundle import FinalImageResearchBundleBuilder
from services.search.image_research_prompt_formatter import (
    IMAGE_RESEARCH_FINAL_SYSTEM_RULES,
    replace_unsupported_negative_image_conclusion,
)
from services.search.models import (
    EvidenceLevel,
    NormalizedSearchEvidence,
    SearchEvidenceBundle,
    SearchResultItem,
    SourceType,
)
from services.search.page_models import (
    EvidencePassage,
    PageEvidenceBundle,
    PageEvidenceLevel,
    PageEvidenceSource,
    QualityLevel,
    RiskLevel,
)
from services.search.source_classifier import SourceClassifier
from services.search.source_selector import SourceSelector
from services.search.visual_evidence_models import (
    VisualEvidenceReport,
    VisualEvidenceStatus,
    VisualTextItem,
)
from services.search.visual_web_consistency import VisualWebConsistencyEvaluator


ROOT = Path(__file__).resolve().parents[1]


def _settings():
    return load_bot_settings(ROOT / "config" / "bot_config.json")


def _report() -> VisualEvidenceReport:
    return VisualEvidenceReport(
        status=VisualEvidenceStatus.SUFFICIENT,
        visible_text_items=(
            VisualTextItem(
                "AMD Radeon RX 9050", "AMD Radeon RX 9050", 0.99, 0,
                "center", True, True,
            ),
        ),
        object_clues=(),
        distinctive_features=(),
        date_clues=(),
        visible_brand_candidates=("AMD",),
        visible_model_candidates=("Radeon RX 9050",),
        visible_version_candidates=(),
        image_count=1,
        evidence_summary="A directly visible AMD Radeon RX 9050 model label.",
        uncertainty_notes=(),
        generated_at_utc=datetime.now(timezone.utc),
    )


def _item(
    citation_id: int,
    domain: str,
    *,
    title: str,
    snippet: str,
    source_type: SourceType = SourceType.UNKNOWN,
) -> SearchResultItem:
    now = datetime.now(timezone.utc)
    return SearchResultItem(
        result_id=f"result-{citation_id}",
        title=title,
        url=f"https://{domain}/rx-9050/{citation_id}",
        snippet=snippet,
        source_domain=domain,
        published_at=None,
        retrieved_at_utc=now,
        rank=citation_id,
        source_type=source_type,
        provider_name="fake_brave",
    )


def _page_bundle() -> PageEvidenceBundle:
    source_specs = (
        (1, "amd.com", "AMD Radeon RX 9050 product page", "Official product details for AMD Radeon RX 9050."),
        (2, "drivers.amd.com", "AMD Radeon RX 9050 driver support", "AMD driver support includes Radeon RX 9050."),
        (3, "asrock.com", "ASRock Radeon RX 9050 Challenger 8GB", "ASRock Radeon RX 9050 Challenger 8GB official product page."),
    )
    sources = tuple(
        PageEvidenceSource(
            citation_id, f"result-{citation_id}", title, domain,
            f"https://{domain}/rx-9050", f"page-{citation_id}",
            QualityLevel.HIGH, None, "official",
        )
        for citation_id, domain, title, _ in source_specs
    )
    passages = tuple(
        EvidencePassage(
            f"{citation_id}:p1", f"page-{citation_id}", citation_id, 1, (), text,
            1.0, True, RiskLevel.NONE, len(text),
        )
        for citation_id, _, _, text in source_specs
    )
    return PageEvidenceBundle(PageEvidenceLevel.STRONG, sources, passages, ())


class RX9050OfficialEvidenceTests(unittest.TestCase):
    def test_unconfigured_domains_are_not_preclassified_as_official(self) -> None:
        classifier = SourceClassifier(_settings().search.source_preferences)

        self.assertIs(SourceType.UNKNOWN, classifier.classify("www.amd.com", "https://www.amd.com/en/products/rx-9050"))
        self.assertIs(SourceType.UNKNOWN, classifier.classify("www.asrock.com", "https://www.asrock.com/mb/rx-9050"))

    def test_selector_prefers_candidate_relevant_amd_and_asrock_pages(self) -> None:
        bundle = SearchEvidenceBundle(
            "RX 9050 evidence",
            EvidenceLevel.STRONG,
            (
                _search_item(1, "www.asus.com", "ASUS FAQ", "General warranty answers."),
                _search_item(2, "help.sketchup.com", "SketchUp Help", "General graphics help."),
                _search_item(3, "forum.example", "RX 9050 discussion", "AMD Radeon RX 9050 community discussion.", SourceType.COMMUNITY),
                _search_item(4, "www.amd.com", "AMD Radeon RX 9050", "AMD Radeon RX 9050 product specifications.", SourceType.OFFICIAL),
                _search_item(5, "drivers.amd.com", "AMD Radeon RX 9050 drivers", "Radeon RX 9050 driver support.", SourceType.OFFICIAL),
                _search_item(6, "www.asrock.com", "RX 9050 Challenger 8GB", "ASRock Radeon RX 9050 Challenger 8GB.", SourceType.OFFICIAL),
            ),
            datetime.now(timezone.utc),
            (),
            (),
        )

        selected = SourceSelector(max_pages=3).select(
            bundle, candidate_names=("AMD Radeon RX 9050",)
        )

        self.assertEqual(
            ("www.amd.com", "www.asrock.com", "drivers.amd.com"),
            tuple(item.source_domain for item in selected),
        )
        self.assertNotIn("www.asus.com", tuple(item.source_domain for item in selected))
        self.assertNotIn("help.sketchup.com", tuple(item.source_domain for item in selected))

    def test_official_rx_9050_evidence_confirms_and_blocks_false_negative_final_answer(self) -> None:
        settings = _settings()
        research = settings.search.image_research
        assert research is not None
        report = _report()
        candidates = EntityCandidateGenerator(
            research.visual_extraction, research.entity_resolution
        ).generate(report)
        normalized = NormalizedSearchEvidence(
            items=(
                _item(1, "www.amd.com", title="AMD Radeon RX 9050", snippet="AMD Radeon RX 9050 product page.", source_type=SourceType.OFFICIAL),
                _item(2, "drivers.amd.com", title="AMD Radeon RX 9050 drivers", snippet="Official Radeon RX 9050 driver support.", source_type=SourceType.OFFICIAL),
                _item(3, "www.asrock.com", title="ASRock RX 9050 Challenger", snippet="ASRock Radeon RX 9050 Challenger 8GB.", source_type=SourceType.OFFICIAL),
            ),
            original_result_count=3,
            usable_result_count=3,
            duplicate_count=0,
            deduplicated_result_count=3,
            blocked_result_count=0,
            result_limit_rejected_count=0,
            query_count=1,
            source_domain_count=3,
            official_source_count=3,
            newest_published_at=None,
            evidence_character_count=180,
        )
        pages = _page_bundle()
        resolution = EntityResolver(research.entity_resolution).resolve(
            report=report,
            candidates=candidates,
            normalized_evidence=normalized,
            page_bundle=pages,
            recent_entity=True,
        )

        self.assertIs(EntityResolutionStatus.CONFIRMED, resolution.status)
        self.assertNotEqual(EntityResolutionStatus.REJECTED, resolution.status)
        self.assertGreater(resolution.ranked_candidates[0].official_page_score, 0.0)

        consistency = VisualWebConsistencyEvaluator().assess(
            report=report, resolution=resolution, page_bundle=pages
        )
        final_bundle = FinalImageResearchBundleBuilder(research.final_answer).build(
            report=report,
            resolution=resolution,
            consistency=consistency,
            page_bundle=pages,
        )
        safe_answer = replace_unsupported_negative_image_conclusion(
            "這是假產品，AMD Radeon RX 9050 不存在。", final_bundle
        )

        self.assertNotIn("假產品", safe_answer)
        self.assertNotIn("不存在", safe_answer)
        self.assertIn("AMD Radeon RX 9050", safe_answer)
        self.assertIn("[來源:1:p1]", safe_answer)
        self.assertIn("官方產品頁", IMAGE_RESEARCH_FINAL_SYSTEM_RULES)
        self.assertIn("藝術渲染", IMAGE_RESEARCH_FINAL_SYSTEM_RULES)


def _search_item(
    citation_id: int,
    domain: str,
    title: str,
    snippet: str,
    source_type: SourceType = SourceType.UNKNOWN,
):
    from services.search.models import SearchEvidenceItem

    return SearchEvidenceItem(
        citation_id=citation_id,
        title=title,
        source_domain=domain,
        url=f"https://{domain}/result/{citation_id}",
        snippet=snippet,
        published_at=None,
        rank=citation_id,
        source_type=source_type,
        originating_query_index=1,
        result_id=f"result-{citation_id}",
    )
