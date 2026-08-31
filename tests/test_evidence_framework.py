"""Cross-domain regression tests for candidate-scoped research evidence."""

from __future__ import annotations

import unittest
from datetime import datetime
from pathlib import Path

from services.search.entity_models import (
    ConsistencyLevel,
    EntityCandidateType,
    EntityResolutionStatus,
    FinalImageResearchBundle,
)
from services.search.evidence_assessment import (
    OfficialSourceType,
    assess_candidate_page_relevance,
    assess_official_source,
)
from services.search.image_research_prompt_formatter import (
    IMAGE_RESEARCH_FINAL_SYSTEM_RULES,
    replace_unsupported_negative_image_conclusion,
)
from services.search.models import EvidenceLevel, SearchEvidenceBundle, SearchEvidenceItem, SourceType
from services.search.negative_claim_policy import NegativeClaimPolicy
from services.search.page_models import (
    EvidencePassage,
    PageEvidenceSource,
    QualityLevel,
    RiskLevel,
)
from services.search.source_selector import CandidatePageInput, SourceSelector


ROOT = Path(__file__).resolve().parents[1]


def _item(
    source_id: int,
    domain: str,
    title: str,
    snippet: str,
    source_type: SourceType = SourceType.UNKNOWN,
) -> SearchEvidenceItem:
    return SearchEvidenceItem(
        citation_id=source_id,
        title=title,
        source_domain=domain,
        url=f"https://{domain}/evidence/{source_id}",
        snippet=snippet,
        published_at=None,
        rank=source_id,
        source_type=source_type,
        originating_query_index=1,
        result_id=f"result-{source_id}",
    )


def _source(
    source_id: int,
    domain: str,
    title: str,
    *,
    source_type: str = "unknown",
    quality: QualityLevel = QualityLevel.HIGH,
) -> PageEvidenceSource:
    return PageEvidenceSource(
        source_id,
        f"result-{source_id}",
        title,
        domain,
        f"https://{domain}/evidence/{source_id}",
        f"page-{source_id}",
        quality,
        None,
        source_type,
    )


def _passage(source_id: int, text: str) -> EvidencePassage:
    return EvidencePassage(
        f"{source_id}:p1",
        f"page-{source_id}",
        source_id,
        1,
        (),
        text,
        1.0,
        True,
        RiskLevel.NONE,
        len(text),
    )


def _final_bundle(
    candidate: str,
    status: EntityResolutionStatus,
    sources: tuple[PageEvidenceSource, ...] = (),
    passages: tuple[EvidencePassage, ...] = (),
) -> FinalImageResearchBundle:
    return FinalImageResearchBundle(
        visual_evidence_summary="Direct candidate label is visible.",
        directly_visible_facts=(f"Visible candidate: {candidate}",),
        unresolved_visual_items=(),
        resolution_status=status,
        confirmed_entity_name=(candidate if status is EntityResolutionStatus.CONFIRMED else None),
        candidate_summaries=(candidate,),
        consistency_level=ConsistencyLevel.STRONG,
        supporting_passages=passages,
        contradicting_passages=(),
        limitations=(),
        citation_sources=sources,
    )


class EvidenceFrameworkTests(unittest.TestCase):
    def test_work_title_requires_a_full_phrase_or_two_distinct_title_tokens(self) -> None:
        candidate = "Stellar Expedition"
        for title, snippet in (
            ("Asia University admissions", "Regional university information."),
            ("Stellar automotive specifications", "Vehicle catalog coverage."),
        ):
            with self.subTest(title=title):
                assessment = assess_candidate_page_relevance(
                    candidate,
                    title=title,
                    passages=(snippet,),
                    candidate_type=EntityCandidateType.GAME_TITLE,
                )
                self.assertFalse(assessment.work_title_phrase_match)
                self.assertLess(assessment.relevance_score, 0.50)

        official_game_page = assess_candidate_page_relevance(
            candidate,
            title="Stellar Expedition official game website",
            passages=("The Stellar Expedition game is available now.",),
            candidate_type=EntityCandidateType.GAME_TITLE,
        )
        self.assertTrue(official_game_page.work_title_phrase_match)
        self.assertGreaterEqual(official_game_page.relevance_score, 0.80)

    def test_similar_domain_is_not_official_for_a_work_title(self) -> None:
        candidate = "Stellar Expedition"
        relevance = assess_candidate_page_relevance(
            candidate,
            title="Stellar Expedition official game website",
            candidate_type=EntityCandidateType.GAME_TITLE,
        )
        similar_domain = assess_official_source(
            candidate_name=candidate,
            title="Stellar Expedition official game website",
            source_domain="stellar-expedition.edu.tw",
            url="https://stellar-expedition.edu.tw/game",
            declared_source_type=SourceType.UNKNOWN,
            relevance=relevance,
            candidate_type=EntityCandidateType.GAME_TITLE,
        )
        verified_official = assess_official_source(
            candidate_name=candidate,
            title="Stellar Expedition official game website",
            source_domain="publisher.example",
            url="https://publisher.example/games/stellar-expedition",
            declared_source_type=SourceType.OFFICIAL,
            relevance=relevance,
            candidate_type=EntityCandidateType.GAME_TITLE,
        )

        self.assertFalse(similar_domain.is_official)
        self.assertTrue(verified_official.is_official)
        self.assertEqual("verified_declared_work_first_party", verified_official.reason_code)

    def test_work_title_source_selection_rejects_unrelated_academic_and_auto_pages(self) -> None:
        bundle = SearchEvidenceBundle(
            "work evidence",
            EvidenceLevel.MODERATE,
            (
                _item(1, "asia.edu.tw", "Asia University programs", "Campus information."),
                _item(2, "auto-data.example", "Stellar engine specifications", "Vehicle data."),
                _item(
                    3,
                    "game-media.example",
                    "Stellar Expedition preview",
                    "Stellar Expedition game preview and release coverage.",
                    SourceType.NEWS,
                ),
            ),
            datetime.now().astimezone(), (), (),
        )
        selection = SourceSelector(max_pages=3).select_with_diagnostics(
            bundle,
            candidate_inputs=(CandidatePageInput(
                "Stellar Expedition", (), EntityCandidateType.GAME_TITLE.value
            ),),
        )

        self.assertEqual(("game-media.example",), tuple(
            item.source_domain for item in selection.items
        ))
        self.assertEqual(1, selection.diagnostics.work_title_phrase_match_count)
        self.assertEqual(0, selection.diagnostics.official_domain_relationship_verified_count)

    def test_candidate_name_normalization_accepts_trademark_and_brand_prefix_variants(self) -> None:
        candidate = "AMD Radeon RX 9050"

        for page_name in (
            "AMD Radeon™ RX 9050",
            "AMD Radeon RX 9050",
            "Radeon RX 9050",
            "AMD RX 9050",
            "RX 9050",
            "RX9050",
            "RX-9050",
        ):
            with self.subTest(page_name=page_name):
                assessment = assess_candidate_page_relevance(
                    candidate, title=f"{page_name} product page"
                )
                self.assertGreaterEqual(assessment.relevance_score, 0.80)

    def test_nearby_product_family_does_not_match_the_complete_model_tokens(self) -> None:
        assessment = assess_candidate_page_relevance(
            "AMD Radeon RX 9050", title="AMD Radeon RX 9000 series overview"
        )

        self.assertFalse(assessment.model_match)
        self.assertLess(assessment.relevance_score, 0.50)

    def test_brand_or_category_only_is_not_high_relevance(self) -> None:
        candidate = "AMD Radeon RX 9050"

        for page_title in ("AMD company information", "Radeon graphics card overview"):
            with self.subTest(page_title=page_title):
                assessment = assess_candidate_page_relevance(candidate, title=page_title)
                self.assertLess(assessment.relevance_score, 0.60)

    def test_relevant_non_official_page_remains_eligible_for_page_fetch(self) -> None:
        candidate = "HelioNova Prism 12"
        bundle = SearchEvidenceBundle(
            "phone evidence",
            EvidenceLevel.MODERATE,
            (
                _item(
                    1,
                    "independent-mobile.example",
                    "HelioNova Prism 12 hands-on",
                    "Independent launch coverage of the HelioNova Prism 12.",
                    SourceType.NEWS,
                ),
            ),
            datetime.now().astimezone(),
            (),
            (),
        )

        selection = SourceSelector(max_pages=2).select_with_diagnostics(
            bundle, candidate_names=(candidate,)
        )

        self.assertEqual(1, selection.diagnostics.relevance_accepted_count)
        self.assertEqual(0, selection.diagnostics.official_source_count)
        self.assertEqual(1, selection.diagnostics.page_fetch_candidate_count)
        self.assertEqual(("independent-mobile.example",), tuple(
            item.source_domain for item in selection.items
        ))

    def test_image_asset_and_pinboard_sources_are_rejected_before_page_fetch(self) -> None:
        candidate = "Starlight Echo"
        bundle = SearchEvidenceBundle(
            "game evidence",
            EvidenceLevel.MODERATE,
            (
                _item(1, "www.starlight-echo.example", "Starlight Echo official announcement", "Official game announcement.", SourceType.OFFICIAL),
                _item(2, "trusted-game-news.example", "Starlight Echo preview", "Editorial game coverage.", SourceType.NEWS),
                _item(3, "www.pinterest.com", "Starlight Echo artwork", "Pinned game artwork."),
                _item(4, "www.freepik.com", "Starlight Echo image", "Downloadable image asset."),
            ),
            datetime.now().astimezone(), (), (),
        )

        selection = SourceSelector(max_pages=4).select_with_diagnostics(
            bundle, candidate_names=(candidate,)
        )

        self.assertEqual(
            ("www.starlight-echo.example", "trusted-game-news.example"),
            tuple(item.source_domain for item in selection.items),
        )
        self.assertEqual(1, selection.diagnostics.official_source_selected_count)
        self.assertEqual(2, selection.diagnostics.low_quality_source_rejected_count)
        self.assertEqual(2, selection.diagnostics.known_unfetchable_source_rejected_count)

    def test_all_low_relevance_results_are_rejected_before_page_fetch(self) -> None:
        candidate = "HelioNova Prism 12"
        bundle = SearchEvidenceBundle(
            "phone evidence",
            EvidenceLevel.WEAK,
            (
                _item(1, "unrelated.example", "General technology policy", "General news."),
                _item(2, "other.example", "Phone repair guide", "No candidate details."),
            ),
            datetime.now().astimezone(),
            (),
            (),
        )

        selection = SourceSelector(max_pages=2).select_with_diagnostics(
            bundle, candidate_names=(candidate,)
        )

        self.assertEqual((), selection.items)
        self.assertEqual(0, selection.diagnostics.page_fetch_candidate_count)
        self.assertEqual(2, selection.diagnostics.relevance_rejected_count)
        self.assertIn(
            ("candidate_relevance_below_threshold", 2),
            selection.diagnostics.rejection_reason_counts,
        )

    def test_only_brand_or_family_results_are_all_rejected_with_safe_signal_counts(self) -> None:
        candidate = "AMD Radeon RX 9050"
        bundle = SearchEvidenceBundle(
            "graphics evidence",
            EvidenceLevel.WEAK,
            (
                _item(1, "brand.example", "AMD company page", "Company news."),
                _item(2, "family.example", "Radeon overview", "Graphics overview."),
            ),
            datetime.now().astimezone(),
            (),
            (),
        )

        selection = SourceSelector(max_pages=4).select_with_diagnostics(
            bundle, candidate_names=(candidate,)
        )

        self.assertEqual(0.50, selection.diagnostics.relevance_threshold)
        self.assertEqual(0, selection.diagnostics.relevance_accepted_count)
        self.assertEqual(2, selection.diagnostics.relevance_rejected_count)
        self.assertEqual(1, selection.diagnostics.brand_match_count)
        self.assertEqual(1, selection.diagnostics.family_match_count)
        self.assertEqual(0, selection.diagnostics.model_match_count)
        self.assertIn(("0.01-0.49", 2), selection.diagnostics.relevance_score_bucket_counts)

    def test_six_complete_model_matches_are_admitted_and_bounded_for_page_fetch(self) -> None:
        candidate = "AMD Radeon RX 9050"
        variants = (
            "AMD Radeon RX 9050",
            "AMD Radeon™ RX 9050",
            "Radeon RX 9050",
            "AMD RX 9050",
            "RX9050",
            "RX-9050",
        )
        bundle = SearchEvidenceBundle(
            "graphics evidence",
            EvidenceLevel.MODERATE,
            tuple(
                _item(
                    index,
                    f"source-{index}.example",
                    f"{value} technical coverage",
                    f"Independent details for {value}.",
                    SourceType.NEWS,
                )
                for index, value in enumerate(variants, start=1)
            ),
            datetime.now().astimezone(),
            (),
            (),
        )

        selection = SourceSelector(max_pages=4).select_with_diagnostics(
            bundle, candidate_names=(candidate,)
        )

        self.assertEqual(6, selection.diagnostics.relevance_accepted_count)
        self.assertEqual(0, selection.diagnostics.relevance_rejected_count)
        self.assertEqual(6, selection.diagnostics.model_match_count)
        self.assertEqual(0, selection.diagnostics.official_source_count)
        self.assertEqual(4, selection.diagnostics.page_fetch_candidate_count)
        self.assertIn(("0.80-1.00", 6), selection.diagnostics.relevance_score_bucket_counts)

    def test_new_graphics_product_official_page_beats_missing_model_knowledge(self) -> None:
        candidate = "Asteron Vector 990"
        relevance = assess_candidate_page_relevance(
            candidate,
            title="Asteron Vector 990 graphics product",
        )
        official = assess_official_source(
            candidate_name=candidate,
            title="Asteron Vector 990 graphics product",
            source_domain="www.asteron.com",
            url="https://www.asteron.com/products/vector-990",
            declared_source_type=SourceType.UNKNOWN,
            relevance=relevance,
        )

        self.assertTrue(official.is_official)
        self.assertIs(OfficialSourceType.PRODUCT_PAGE, official.official_source_type)
        bundle = _final_bundle(
            candidate,
            EntityResolutionStatus.CONFIRMED,
            (_source(1, "www.asteron.com", "Asteron Vector 990", source_type="unknown"),),
            (_passage(1, "Asteron Vector 990 official product details."),),
        )
        answer = replace_unsupported_negative_image_conclusion(
            "The product is nonexistent because I have not seen it before.", bundle
        )
        self.assertNotIn("nonexistent", answer.casefold())
        self.assertIn(candidate, answer)

    def test_new_phone_official_page_outranks_relevant_media(self) -> None:
        candidate = "HelioNova Prism 12"
        bundle = SearchEvidenceBundle(
            "phone evidence",
            EvidenceLevel.STRONG,
            (
                _item(1, "mobile-review.example", "HelioNova Prism 12 review", "HelioNova Prism 12 launch review.", SourceType.NEWS),
                _item(2, "www.helionova.com", "HelioNova Prism 12", "HelioNova Prism 12 official product specifications."),
            ),
            datetime.now().astimezone(),
            (),
            (),
        )

        selected = SourceSelector(max_pages=2).select(bundle, candidate_names=(candidate,))

        self.assertEqual("www.helionova.com", selected[0].source_domain)
        self.assertEqual("mobile-review.example", selected[1].source_domain)

        media_relevance = assess_candidate_page_relevance(
            candidate,
            title="Mobile Review examines HelioNova Prism 12",
        )
        media = assess_official_source(
            candidate_name=candidate,
            title="Mobile Review examines HelioNova Prism 12",
            source_domain="mobile-review.example",
            url="https://mobile-review.example/reviews/prism-12",
            declared_source_type=SourceType.NEWS,
            relevance=media_relevance,
        )
        self.assertFalse(media.is_official)

    def test_new_game_character_uses_official_announcement_without_old_character_guess(self) -> None:
        candidate = "Starfall Liora"
        relevance = assess_candidate_page_relevance(
            candidate,
            title="Starfall announces Liora",
        )
        official = assess_official_source(
            candidate_name=candidate,
            title="Starfall announces Liora",
            source_domain="news.starfall.games",
            url="https://news.starfall.games/announcements/liora",
            declared_source_type=SourceType.UNKNOWN,
            relevance=relevance,
        )
        bundle = _final_bundle(
            candidate,
            EntityResolutionStatus.PROBABLE,
            (_source(1, "news.starfall.games", "Starfall announces Liora"),),
            (_passage(1, "Starfall announces its new character Liora."),),
        )

        self.assertTrue(official.is_official)
        self.assertIs(OfficialSourceType.OFFICIAL_NEWS, official.official_source_type)
        answer = replace_unsupported_negative_image_conclusion(
            "There is no such character; it is fake.", bundle
        )
        self.assertNotIn("fake", answer.casefold())
        self.assertIn(candidate, answer)

    def test_new_software_release_note_is_dynamic_first_party_evidence(self) -> None:
        candidate = "BuildForge 8.4"
        relevance = assess_candidate_page_relevance(
            candidate,
            title="BuildForge 8.4 release notes",
        )
        official = assess_official_source(
            candidate_name=candidate,
            title="BuildForge 8.4 release notes",
            source_domain="docs.buildforge.dev",
            url="https://docs.buildforge.dev/release-notes/8-4",
            declared_source_type=SourceType.UNKNOWN,
            relevance=relevance,
        )

        self.assertTrue(official.is_official)
        self.assertIs(OfficialSourceType.RELEASE_NOTE, official.official_source_type)

    def test_concept_render_without_official_evidence_is_not_called_fake(self) -> None:
        bundle = _final_bundle("Concept Device", EntityResolutionStatus.AMBIGUOUS)

        assessment = NegativeClaimPolicy().assess(bundle)
        answer = replace_unsupported_negative_image_conclusion(
            "This render proves the product is fake.", bundle
        )

        self.assertFalse(assessment.permits_strong_negative)
        self.assertNotIn("fake", answer.casefold())
        self.assertIn("目前無法確認", answer)

    def test_explicit_official_denial_and_two_independent_sources_permit_strong_negative(self) -> None:
        candidate = "Cobalt Horizon 4"
        sources = (
            _source(1, "www.cobalt.com", "Cobalt Horizon 4 statement"),
            _source(2, "verified-news-one.example", "Cobalt Horizon 4 fact check", source_type="news"),
            _source(3, "verified-news-two.example", "Cobalt Horizon 4 fact check", source_type="news"),
        )
        passages = (
            _passage(1, "Cobalt Horizon 4 does not exist and was not released."),
            _passage(2, "Independent reporting confirms the Cobalt Horizon 4 claim was fabricated."),
            _passage(3, "A second independent report confirms the Cobalt Horizon 4 story is fabricated."),
        )
        bundle = _final_bundle(candidate, EntityResolutionStatus.AMBIGUOUS, sources, passages)

        assessment = NegativeClaimPolicy().assess(bundle)
        answer = replace_unsupported_negative_image_conclusion(
            "The Cobalt Horizon 4 is fabricated.", bundle
        )

        self.assertTrue(assessment.permits_strong_negative)
        self.assertIn("fabricated", answer.casefold())
        self.assertIn("official_explicit_denial", assessment.reason_codes)

    def test_unrelated_high_authority_page_is_rejected_before_final_evidence(self) -> None:
        candidate = "Asteron Vector 990"
        bundle = SearchEvidenceBundle(
            "graphics evidence",
            EvidenceLevel.STRONG,
            (
                _item(1, "www.public-agency.example", "Public agency bulletin", "General technology policy.", SourceType.GOVERNMENT),
                _item(2, "www.asteron.com", "Asteron Vector 990", "Asteron Vector 990 specifications."),
            ),
            datetime.now().astimezone(),
            (),
            (),
        )

        selected = SourceSelector(max_pages=3).select(bundle, candidate_names=(candidate,))

        self.assertEqual(("www.asteron.com",), tuple(item.source_domain for item in selected))

    def test_forum_exact_match_and_official_alias_match_use_both_quality_and_relevance(self) -> None:
        candidate = "HelioNova Prism Twelve Ultra"
        alias = "HelioNova Prism Twelve"
        forum_relevance = assess_candidate_page_relevance(
            candidate,
            title="HelioNova Prism Twelve Ultra forum thread",
        )
        official_relevance = assess_candidate_page_relevance(
            candidate,
            aliases=(alias,),
            title="HelioNova Prism Twelve official specifications",
        )
        official = assess_official_source(
            candidate_name=candidate,
            title="HelioNova Prism Twelve official specifications",
            source_domain="www.helionova.com",
            url="https://www.helionova.com/products/prism-twelve",
            declared_source_type=SourceType.UNKNOWN,
            relevance=official_relevance,
        )

        self.assertGreater(forum_relevance.relevance_score, official_relevance.relevance_score)
        self.assertTrue(official.is_official)
        self.assertIs(OfficialSourceType.PRODUCT_PAGE, official.official_source_type)
        bundle = SearchEvidenceBundle(
            "phone comparison",
            EvidenceLevel.STRONG,
            (
                _item(1, "forum.example", "HelioNova Prism Twelve Ultra forum", "Full candidate discussion.", SourceType.COMMUNITY),
                _item(2, "www.helionova.com", "HelioNova Prism Twelve", "Official specifications for the product line."),
            ),
            datetime.now().astimezone(),
            (),
            (),
        )
        selected = SourceSelector(max_pages=2).select(
            bundle, candidate_names=(candidate, alias)
        )
        self.assertEqual(
            ("www.helionova.com", "forum.example"),
            tuple(item.source_domain for item in selected),
        )

    def test_production_code_has_no_single_case_brand_or_product_conditions(self) -> None:
        production_text = "\n".join(
            path.read_text(encoding="utf-8").casefold()
            for path in (ROOT / "services").rglob("*.py")
        )

        for prohibited in ("rx 9050", "amd.com", "asrock.com"):
            with self.subTest(prohibited=prohibited):
                self.assertNotIn(prohibited, production_text)

        self.assertIn("resolution_status", IMAGE_RESEARCH_FINAL_SYSTEM_RULES)
        self.assertIn("模型知識缺失", IMAGE_RESEARCH_FINAL_SYSTEM_RULES)
        self.assertIn("藝術渲染", IMAGE_RESEARCH_FINAL_SYSTEM_RULES)
        self.assertIn("不可自行升級或降級", IMAGE_RESEARCH_FINAL_SYSTEM_RULES)
        self.assertIn("ambiguous 時不得輸出確定存在", IMAGE_RESEARCH_FINAL_SYSTEM_RULES)
