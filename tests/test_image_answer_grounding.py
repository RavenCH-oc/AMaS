"""Offline tests for final image-answer claim grounding and citation mapping."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from services.search.citation_validator import CitationValidator
from services.search.entity_models import (
    ConsistencyLevel, EntityCandidate, EntityCandidateType,
    EntityResolutionResult, EntityResolutionStatus, RankedEntityCandidate,
    FinalImageResearchBundle,
)
from services.search.image_answer_grounding import (
    ImageAnswerGrounder,
    build_snippet_only_final_bundle,
    eligible_image_citation_source_ids,
)
from services.search.image_research_prompt_formatter import (
    IMAGE_RESEARCH_CLAIM_GROUNDING_RULES,
    format_final_image_research_bundle,
)
from services.search.page_models import (
    EvidencePassage,
    PageEvidenceBundle,
    PageEvidenceLevel,
    PageEvidenceSource,
    QualityLevel,
    RiskLevel,
)
from services.search.models import (
    EvidenceLevel, SearchEvidenceBundle, SearchEvidenceItem, SourceType,
)
from services.search.visual_evidence_models import (
    VisualEvidenceReport, VisualEvidenceStatus, VisualObjectClue, VisualTextItem,
)


def _source(
    source_id: int,
    domain: str,
    quality: QualityLevel,
) -> PageEvidenceSource:
    return PageEvidenceSource(
        source_id,
        f"result-{source_id}",
        f"Source {source_id}",
        domain,
        f"https://{domain}/evidence/{source_id}",
        f"page-{source_id}",
        quality,
        None,
        "official",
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


def _bundle() -> tuple[FinalImageResearchBundle, PageEvidenceBundle]:
    primary = _source(1, "publisher.example", QualityLevel.HIGH)
    low_quality = _source(2, "www.freepik.com", QualityLevel.LOW)
    primary_passage = _passage(
        1, "Stellar Expedition was officially released on the publisher website."
    )
    low_quality_passage = _passage(2, "Stellar Expedition image asset listing.")
    page_bundle = PageEvidenceBundle(
        PageEvidenceLevel.STRONG,
        (primary, low_quality),
        (primary_passage, low_quality_passage),
        (),
    )
    final_bundle = FinalImageResearchBundle(
        visual_evidence_summary="A title screen is visible.",
        directly_visible_facts=("Stellar Expedition",),
        unresolved_visual_items=(),
        resolution_status=EntityResolutionStatus.PROBABLE,
        confirmed_entity_name=None,
        candidate_summaries=("Stellar Expedition",),
        consistency_level=ConsistencyLevel.MODERATE,
        supporting_passages=(primary_passage, low_quality_passage),
        contradicting_passages=(),
        limitations=("page evidence is limited",),
        citation_sources=(primary, low_quality),
    )
    return final_bundle, page_bundle


def _visual_report() -> VisualEvidenceReport:
    return VisualEvidenceReport(
        status=VisualEvidenceStatus.SUFFICIENT,
        visible_text_items=(
            VisualTextItem(
                "Stellar Expedition", "Stellar Expedition", 0.99, 0,
                "center", True, True,
            ),
            VisualTextItem("Asia", "Asia", 0.98, 0, "bottom_right", True, True),
            VisualTextItem("1.2", "1.2", 0.98, 0, "bottom_right", True, True),
        ),
        object_clues=(),
        distinctive_features=(),
        date_clues=(),
        visible_brand_candidates=(),
        visible_model_candidates=(),
        visible_version_candidates=(),
        image_count=1,
        evidence_summary="A title screen has directly visible title text.",
        uncertainty_notes=(),
        generated_at_utc=datetime.now(timezone.utc),
    )


def _probable_resolution() -> EntityResolutionResult:
    candidate = EntityCandidate(
        candidate_id="work-title",
        candidate_type=EntityCandidateType.GAME_TITLE,
        canonical_name="Stellar Expedition",
        aliases=(),
        originating_clue_ids=("visible-1",),
        generation_source="exact_visible_text",
        initial_score=0.95,
        direct_text_support=True,
        visual_feature_support=False,
        date_support=False,
        uncertainty_notes=(),
    )
    return EntityResolutionResult(
        status=EntityResolutionStatus.PROBABLE,
        confirmed_candidate=None,
        ranked_candidates=(RankedEntityCandidate(
            candidate=candidate,
            total_score=0.75,
            direct_text_score=0.95,
            model_number_score=0.0,
            visual_feature_score=0.0,
            date_score=0.0,
            official_page_score=0.0,
            independent_source_score=0.8,
            contradiction_penalty=0.0,
            supporting_source_count=2,
        ),),
        confidence=0.75,
        score_margin=0.4,
        supporting_passage_ids=(),
        contradicting_passage_ids=(),
        unresolved_reasons=("snippet_only",),
        generated_at_utc=datetime.now(timezone.utc),
    )


def _ambiguous_resolution() -> EntityResolutionResult:
    probable = _probable_resolution()
    return EntityResolutionResult(
        status=EntityResolutionStatus.AMBIGUOUS,
        confirmed_candidate=None,
        ranked_candidates=probable.ranked_candidates,
        confidence=0.35,
        score_margin=0.0,
        supporting_passage_ids=(),
        contradicting_passage_ids=(),
        unresolved_reasons=("ambiguous_reverse_image_matches",),
        generated_at_utc=datetime.now(timezone.utc),
    )


def _no_text_visual_report() -> VisualEvidenceReport:
    return VisualEvidenceReport(
        status=VisualEvidenceStatus.PARTIAL,
        visible_text_items=(),
        object_clues=(VisualObjectClue(
            "character", "an illustrated character in a dialogue scene", 0.93,
            0, "center", True,
        ),),
        distinctive_features=(),
        date_clues=(),
        visible_brand_candidates=(),
        visible_model_candidates=(),
        visible_version_candidates=(),
        image_count=1,
        evidence_summary="A character is visible, but no readable text is present.",
        uncertainty_notes=(),
        generated_at_utc=datetime.now(timezone.utc),
    )


def _snippet_bundle() -> SearchEvidenceBundle:
    return SearchEvidenceBundle(
        query_summary="bounded fixture",
        evidence_level=EvidenceLevel.MODERATE,
        items=(
            SearchEvidenceItem(
                1, "Stellar Expedition", "games.example", "https://games.example/work",
                "Stellar Expedition is a game developed by Nebula Studio.",
                None, 1, SourceType.NEWS, 1,
            ),
            SearchEvidenceItem(
                2, "Nebula Studio profile", "studio.example", "https://studio.example/about",
                "Nebula Studio develops Stellar Expedition.",
                None, 2, SourceType.PRIMARY, 2,
            ),
        ),
        generated_at_utc=datetime.now(timezone.utc),
        searched_freshness=(),
        limitations=("no_page_body",),
    )


class ImageAnswerGroundingTests(unittest.TestCase):
    def test_claims_are_classified_and_unsupported_or_low_quality_claims_are_removed(self) -> None:
        final_bundle, page_bundle = _bundle()

        grounded = ImageAnswerGrounder().ground(
            "\n".join((
                "[directly_visible] The title shown is Stellar Expedition.",
                "[page_supported:1:p1] The publisher page says it was officially released.",
                "[page_supported:2:p1] The asset page confirms the official version.",
                "[page_supported:5:p1] A missing source confirms it.",
                "[inferred] The design is futuristic.",
                "[unsupported] It is publicly operating everywhere.",
            )),
            final_bundle,
            page_bundle,
            allow_inferred_claims=True,
        )

        self.assertIn("Stellar Expedition", grounded.text)
        self.assertIn("[1:p1]", grounded.text)
        self.assertNotIn("[2:p1]", grounded.text)
        self.assertNotIn("[5:p1]", grounded.text)
        self.assertNotIn("publicly operating", grounded.text)
        self.assertIn("\u63a8\u6e2c\uff1a", grounded.text)
        self.assertGreaterEqual(grounded.dropped_unsupported_claim_count, 3)
        self.assertEqual(frozenset({1}), grounded.allowed_citation_source_ids)
        self.assertIn(("directly_visible", 1), grounded.claim_kind_counts)
        self.assertIn(("page_supported", 1), grounded.claim_kind_counts)
        self.assertIn(("inferred", 1), grounded.claim_kind_counts)

    def test_release_and_official_state_require_a_supporting_page_passage(self) -> None:
        final_bundle, page_bundle = _bundle()

        grounded = ImageAnswerGrounder().ground(
            "\n".join((
                "[directly_visible] Stellar Expedition was officially released.",
                "[inferred] It is an official interface.",
                "[page_supported:1:p1] Stellar Expedition was officially released.",
                "[page_supported:1:p1] It is confirmed official-final-version.",
            )),
            final_bundle,
            page_bundle,
        )

        self.assertNotIn("official-final-version", grounded.text)
        self.assertNotIn("official interface", grounded.text)
        self.assertIn("officially released. [1:p1]", grounded.text)
        self.assertIn("\u9ad8\u53ef\u80fd\u6027\u8fa8\u8b58", grounded.text)

    def test_invalid_named_citations_are_removed_and_footer_uses_only_allowed_sources(self) -> None:
        final_bundle, page_bundle = _bundle()
        allowed = eligible_image_citation_source_ids(page_bundle, final_bundle)

        validated = CitationValidator().validate(
            "Answer [\u4f86\u6e90:1:p1] [\u4f86\u6e90:2:p1] [\u4f86\u6e90:5:p1]",
            page_bundle,
            allowed_source_ids=allowed,
        )
        footer = CitationValidator.format_sources(
            page_bundle,
            validated,
            maximum=6,
            allowed_source_ids=allowed,
        )

        self.assertEqual((1,), validated.cited_ids)
        self.assertEqual(("1:p1",), validated.cited_passage_ids)
        self.assertIn("[1:p1]", validated.text)
        self.assertNotIn("[2:p1]", validated.text)
        self.assertNotIn("[5:p1]", validated.text)
        self.assertIn("publisher.example", footer)
        self.assertNotIn("freepik.com", footer)

    def test_directly_visible_title_is_the_safe_fallback_when_model_output_is_ungrounded(self) -> None:
        final_bundle, page_bundle = _bundle()

        grounded = ImageAnswerGrounder().ground(
            "This is definitely a final release with an official interface.",
            final_bundle,
            page_bundle,
        )

        self.assertIn("Stellar Expedition", grounded.text)
        self.assertNotIn("final release", grounded.text)
        self.assertNotIn("official interface", grounded.text)
        self.assertIn("\u4e26\u975e\u5b98\u65b9\u78ba\u8a8d", grounded.text)

    def test_final_prompt_requires_claim_tags_and_direct_title_priority(self) -> None:
        self.assertIn("[directly_visible_text]", IMAGE_RESEARCH_CLAIM_GROUNDING_RULES)
        self.assertIn("[directly_visible_object]", IMAGE_RESEARCH_CLAIM_GROUNDING_RULES)
        self.assertIn("[page_supported:<source_id>:p<passage_number>]", IMAGE_RESEARCH_CLAIM_GROUNDING_RULES)
        self.assertIn("version string", IMAGE_RESEARCH_CLAIM_GROUNDING_RULES)
        self.assertIn("primary identification", IMAGE_RESEARCH_CLAIM_GROUNDING_RULES)
        final_bundle, _ = _bundle()
        formatted = format_final_image_research_bundle(final_bundle)
        self.assertIn("direct_work_title > direct_alias", formatted)
        self.assertIn("Only source IDs in the final page-evidence section", formatted)

    def test_probable_snippet_only_identity_uses_direct_title_template(self) -> None:
        snippet_only = build_snippet_only_final_bundle(
            _visual_report(), _probable_resolution()
        )

        grounded = ImageAnswerGrounder().ground(
            "\n".join((
                "[directly_visible] Stellar Expedition is a public live service.",
                "[snippet_supported:1] It has released versions 1.1 and 1.2 [1].",
                "Ambient history says it is an Asia test build.",
            )),
            snippet_only,
            _snippet_bundle(),
            scope="identification_only",
            allow_inferred_claims=False,
        )

        self.assertIn("Stellar Expedition", grounded.text)
        self.assertNotIn("\u672a\u53d6\u5f97\u5b8c\u6574\u9801\u9762\u6b63\u6587", grounded.text)
        self.assertNotIn("live service", grounded.text)
        self.assertNotIn("released versions", grounded.text)
        self.assertNotIn("Asia test", grounded.text)
        self.assertEqual("identification_only", grounded.final_answer_scope)
        self.assertEqual(frozenset(), grounded.allowed_citation_source_ids)

    def test_no_text_ambiguous_identification_uses_neutral_fallback_without_notice(self) -> None:
        no_text_bundle = build_snippet_only_final_bundle(
            _no_text_visual_report(), _ambiguous_resolution()
        )

        grounded = ImageAnswerGrounder().ground(
            "[directly_visible_text] The image has readable text and a title.",
            no_text_bundle,
            _snippet_bundle(),
            scope="identification_only",
        )

        self.assertIn("\u7121\u6cd5\u53ef\u9760\u78ba\u8a8d", grounded.text)
        self.assertNotIn("\u53ef\u8fa8\u8b58\u7684\u6587\u5b57", grounded.text)
        self.assertNotIn("\u6a19\u984c", grounded.text)
        self.assertNotIn("\u672a\u53d6\u5f97\u5b8c\u6574\u9801\u9762\u6b63\u6587", grounded.text)
        self.assertEqual((), grounded.claim_kind_counts)

    def test_object_evidence_without_visible_text_cannot_support_a_text_claim(self) -> None:
        no_text_bundle = build_snippet_only_final_bundle(
            _no_text_visual_report(), _ambiguous_resolution()
        )

        grounded = ImageAnswerGrounder().ground(
            "[directly_visible_object] The image has readable text.",
            no_text_bundle,
            None,
        )

        self.assertNotIn("readable text", grounded.text)
        self.assertNotIn("\u53ef\u8fa8\u8b58\u7684\u6587\u5b57", grounded.text)
        self.assertIn("\u7121\u6cd5\u53ef\u9760\u78ba\u8a8d", grounded.text)

    def test_typed_direct_text_claim_requires_visible_text_item(self) -> None:
        final_bundle, page_bundle = _bundle()

        grounded = ImageAnswerGrounder().ground(
            "[directly_visible_text] The title shown is Stellar Expedition.",
            final_bundle,
            page_bundle,
        )

        self.assertIn("Stellar Expedition", grounded.text)
        self.assertIn(("directly_visible_text", 1), grounded.claim_kind_counts)

    def test_snippet_company_relationship_does_not_entail_release_status(self) -> None:
        snippet_only = build_snippet_only_final_bundle(
            _visual_report(), _probable_resolution()
        )

        grounded = ImageAnswerGrounder().ground(
            "\n".join((
                "[snippet_supported:1] Nebula Studio developed Stellar Expedition [1].",
                "[snippet_supported:2] Stellar Expedition has not officially released [2].",
            )),
            snippet_only,
            _snippet_bundle(),
            allow_inferred_claims=False,
        )

        self.assertIn("Nebula Studio developed Stellar Expedition [1]", grounded.text)
        self.assertNotIn("not officially released", grounded.text)
        self.assertGreaterEqual(grounded.temporal_claim_dropped_count, 1)

    def test_existing_citation_without_entailing_text_is_removed(self) -> None:
        snippet_only = build_snippet_only_final_bundle(
            _visual_report(), _probable_resolution()
        )

        grounded = ImageAnswerGrounder().ground(
            "[snippet_supported:1] Unrelated astronomy research confirmed a space telescope [1].",
            snippet_only,
            _snippet_bundle(),
            allow_inferred_claims=False,
        )

        self.assertNotIn("astronomy", grounded.text)
        self.assertGreaterEqual(grounded.citation_entailment_failure_count, 1)
        self.assertIn("Stellar Expedition", grounded.text)

    def test_inference_is_dropped_without_an_explicit_inference_request(self) -> None:
        final_bundle, page_bundle = _bundle()

        grounded = ImageAnswerGrounder().ground(
            "[inferred] The design is futuristic.",
            final_bundle,
            page_bundle,
        )

        self.assertNotIn("futuristic", grounded.text)
        self.assertGreaterEqual(grounded.inference_claim_dropped_count, 1)

    def test_direct_title_cannot_be_used_to_claim_an_unseen_developer_relation(self) -> None:
        final_bundle, page_bundle = _bundle()

        grounded = ImageAnswerGrounder().ground(
            "[directly_visible] Stellar Expedition was developed by Nebula Studio.",
            final_bundle,
            page_bundle,
        )

        self.assertNotIn("Nebula Studio", grounded.text)
        self.assertGreaterEqual(grounded.citation_entailment_failure_count, 1)

    def test_untagged_ambient_fact_is_never_accepted_as_current_evidence(self) -> None:
        final_bundle, page_bundle = _bundle()

        grounded = ImageAnswerGrounder().ground(
            "Ambient history says Stellar Expedition has not launched yet.",
            final_bundle,
            page_bundle,
            allow_inferred_claims=False,
        )

        self.assertNotIn("has not launched", grounded.text)
        # Ambient text is never supplied to the grounder as evidence, so the
        # request-safe diagnostic remains zero rather than mislabeling model
        # output as an ambient fact.
        self.assertEqual(0, grounded.ambient_fact_claim_rejected_count)
