"""Offline regression tests for the bounded Phase 17D image research primitives."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from services.config_loader import ConfigValidationError, load_bot_settings
from services.image_input import ImageInput
from services.llm.base import LLMProvider, ProviderCapabilities
from services.search.candidate_search_planner import CandidateSearchPlanner
from services.search.entity_candidate_generator import (
    CandidateGenerationDiagnostics,
    EntityCandidateGenerator,
)
from services.search.entity_models import (
    EntityCandidate, EntityCandidateType, EntityResolutionResult,
    EntityResolutionStatus,
)
from services.search.entity_resolver import EntityResolver
from services.search.image_research_policy import ImageResearchPolicy
from services.search.image_research_orchestrator import (
    ImageResearchInsufficientError, ImageResearchOrchestrator,
    ImageResearchOutputTruncatedError,
    ImageResearchSearchError,
)
from services.search.hybrid_image_search_router import HybridImageSearchRouter
from services.search.models import (
    ImageResearchIntent, NormalizedSearchEvidence, ResearchScratchState,
    SearchMode, SearchResultItem, SourceType,
)
from services.search.page_models import (
    EvidencePassage, PageEvidenceBundle, PageEvidenceLevel, PageEvidenceSource, QualityLevel,
    RiskLevel,
)
from services.search.qwen_visual_evidence_extractor import (
    QwenVisualEvidenceExtractor, ULTRA_COMPACT_VISUAL_EVIDENCE_SYSTEM_PROMPT,
    VISUAL_EVIDENCE_SYSTEM_PROMPT,
    VisualEvidenceExtractionError, VisualExtractionDomainValidationError,
    VisualExtractionJSONSyntaxInvalidError, VisualExtractionOutputTruncatedError,
    VisualExtractionReportConstructionError, VisualExtractionSchemaInvalidError,
    parse_visual_evidence_json,
)
from services.search.search_orchestrator import (
    SearchOrchestrationResult, SearchProviderUnavailableError,
)
from services.search.reverse_image_search_provider import (
    ReverseImageEntityHint,
    ReverseImageSearchAvailability,
    ReverseImageSearchProvider,
    ReverseImageSearchResponse,
)
from services.search.visual_evidence_models import (
    VisualEvidenceReport, VisualEvidenceStatus, VisualObjectClue, VisualTextItem,
)
from services.search.visual_web_consistency import VisualWebConsistencyEvaluator
from services.usage.models import LLMResult, ProviderUsage
from services.prompt_builder import PromptBuilder


ROOT = Path(__file__).resolve().parents[1]


def settings():
    loaded = load_bot_settings(ROOT / "config" / "bot_config.json")
    assert loaded.search.image_research is not None
    return loaded


def image() -> ImageInput:
    return ImageInput(
        data=b"jpeg", media_type="image/jpeg", filename="fixture.jpg",
        source_message_id=1, source_author_id=2, source_attachment_id=3,
    )


def report() -> VisualEvidenceReport:
    return VisualEvidenceReport(
        status=VisualEvidenceStatus.SUFFICIENT,
        visible_text_items=(
            VisualTextItem("BrandX", "BrandX", 0.98, 0, "top_left", True, True),
            VisualTextItem("X200 Pro", "X200 Pro", 0.95, 0, "center", True, True),
        ),
        object_clues=(), distinctive_features=(), date_clues=(),
        visible_brand_candidates=("BrandX",), visible_model_candidates=("X200 Pro",),
        visible_version_candidates=(), image_count=1,
        evidence_summary="Two clear direct text labels are visible.", uncertainty_notes=(),
        generated_at_utc=datetime.now(timezone.utc),
    )


def page_bundle(name: str = "BrandX X200 Pro") -> PageEvidenceBundle:
    source = PageEvidenceSource(1, "r1", "Official", "brandx.example", "https://brandx.example/x200", "p1", QualityLevel.HIGH, None, "official")
    passage = EvidencePassage("1:p1", "p1", 1, 1, (), f"{name} official specifications.", 1.0, True, RiskLevel.NONE, len(f"{name} official specifications."))
    return PageEvidenceBundle(PageEvidenceLevel.STRONG, (source,), (passage,), ())


def snippet_evidence(
    values: tuple[tuple[str, str, str], ...],
) -> NormalizedSearchEvidence:
    """Build bounded, independent fake search snippets without any network call."""
    now = datetime.now(timezone.utc)
    items = tuple(
        SearchResultItem(
            result_id=f"result-{index}",
            title=title,
            url=f"https://{domain}/result-{index}",
            snippet=snippet,
            source_domain=domain,
            published_at=None,
            retrieved_at_utc=now,
            rank=index,
            source_type=SourceType.NEWS,
            provider_name="fake_brave",
        )
        for index, (domain, title, snippet) in enumerate(values, start=1)
    )
    return NormalizedSearchEvidence(
        items=items,
        original_result_count=len(items),
        usable_result_count=len(items),
        duplicate_count=0,
        deduplicated_result_count=len(items),
        blocked_result_count=0,
        result_limit_rejected_count=0,
        query_count=1,
        source_domain_count=len({item.source_domain for item in items}),
        official_source_count=0,
        newest_published_at=None,
        evidence_character_count=sum(
            len(item.title) + len(item.snippet) for item in items
        ),
    )


class ImageResearchConfigTests(unittest.TestCase):
    def test_valid_image_research_settings_are_loaded(self) -> None:
        value = settings().search.image_research
        assert value is not None
        self.assertTrue(value.enabled)
        self.assertEqual(value.visual_extraction.max_output_tokens, 1000)
        self.assertEqual(value.visual_extraction.max_visible_text_items, 20)
        self.assertEqual(value.visual_extraction.max_object_clues, 12)
        self.assertEqual(value.visual_extraction.max_distinctive_features, 12)
        self.assertEqual(value.visual_extraction.max_candidate_hints, 5)
        self.assertEqual(value.visual_extraction.max_retries, 0)
        self.assertEqual(value.entity_resolution.max_candidates, 5)

    def test_image_research_bool_and_threshold_validation_is_strict(self) -> None:
        content = json.loads((ROOT / "config" / "bot_config.json").read_text(encoding="utf-8"))
        content["search"]["image_research"]["trigger"]["force_on_verification_language"] = 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaises(ConfigValidationError):
                load_bot_settings(path)
        content = json.loads((ROOT / "config" / "bot_config.json").read_text(encoding="utf-8"))
        content["search"]["image_research"]["entity_resolution"]["minimum_confirmed_score"] = 0.2
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(content), encoding="utf-8")
            with self.assertRaises(ConfigValidationError):
                load_bot_settings(path)


class ImageResearchPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        config = settings().search.image_research
        assert config is not None
        self.policy = ImageResearchPolicy(config)

    def test_deterministic_visible_and_research_intents(self) -> None:
        self.assertEqual(self.policy.decide("這張圖裡有什麼？", image_count=1).intent, ImageResearchIntent.VISIBLE_DESCRIPTION)
        self.assertEqual(self.policy.decide("不要搜尋，只告訴我圖片上寫什麼", image_count=1).intent, ImageResearchIntent.TEXT_READING)
        self.assertEqual(self.policy.decide("接口在什麼位置？", image_count=1).intent, ImageResearchIntent.COMPONENT_INSPECTION)
        self.assertEqual(self.policy.decide("這是剛發布的哪個型號？", image_count=1).intent, ImageResearchIntent.CURRENT_ENTITY_RESEARCH)
        self.assertEqual(self.policy.decide("你剛才辨識錯了，重新查證", image_count=1).intent, ImageResearchIntent.VERIFICATION)

    def test_required_intent_is_not_overridden_by_visible_wording(self) -> None:
        decision = self.policy.decide("不要搜尋，這是剛發布的哪個型號？", image_count=1)
        self.assertEqual(decision.search_mode.value, "required")
        self.assertTrue(decision.requires_visual_extraction)

    def test_comparison_and_ordinary_question_are_stable(self) -> None:
        self.assertEqual(self.policy.decide("這兩張是否同一型號？", image_count=2).intent, ImageResearchIntent.COMPARISON)
        first = self.policy.decide("請辨識這個產品", image_count=1)
        second = self.policy.decide("請辨識這個產品", image_count=1)
        self.assertEqual(first, second)

    def test_explicit_image_verification_and_identity_questions_are_required(self) -> None:
        verification_questions = (
            "這是真的假的？",
            "這是真的嗎？",
            "這是假新聞嗎？",
            "這個型號存在嗎？",
            "真的有推出嗎？",
            "幫我確認",
            "有這個東西嗎？",
        )
        for question in verification_questions:
            with self.subTest(question=question):
                decision = self.policy.decide(question, image_count=1)
                self.assertIs(decision.intent, ImageResearchIntent.VERIFICATION)
                self.assertIs(decision.search_mode, SearchMode.REQUIRED)
                self.assertTrue(decision.requires_visual_extraction)

    def test_traditional_chinese_required_intent_priority(self) -> None:
        cases = (
            (
                "這好像是某個遊戲新出的角色，你可以幫我查查看是哪個遊戲嗎",
                ImageResearchIntent.CURRENT_ENTITY_RESEARCH,
            ),
            ("這是哪個遊戲的角色？", ImageResearchIntent.EXTERNAL_IDENTIFICATION),
            (
                "這是最新推出的什麼顯卡？",
                ImageResearchIntent.CURRENT_ENTITY_RESEARCH,
            ),
        )
        for question, expected_intent in cases:
            with self.subTest(question=question):
                decision = self.policy.decide(question, image_count=1)
                self.assertIs(decision.intent, expected_intent)
                self.assertIs(decision.search_mode, SearchMode.REQUIRED)
                self.assertTrue(decision.requires_visual_extraction)

    def test_traditional_chinese_visible_only_questions_do_not_search(self) -> None:
        text_reading = self.policy.decide("幫我看圖片上寫什麼", image_count=1)
        description = self.policy.decide("描述一下這張圖", image_count=1)

        self.assertIs(text_reading.intent, ImageResearchIntent.TEXT_READING)
        self.assertIs(text_reading.search_mode, SearchMode.NONE)
        self.assertIs(description.intent, ImageResearchIntent.VISIBLE_DESCRIPTION)
        self.assertIs(description.search_mode, SearchMode.NONE)

    def test_no_image_identity_question_is_insufficient(self) -> None:
        decision = self.policy.decide("這是哪個遊戲角色？", image_count=0)

        self.assertIs(decision.intent, ImageResearchIntent.INSUFFICIENT)
        self.assertIs(decision.search_mode, SearchMode.NONE)
        self.assertTrue(self.policy.references_image_entity("這是哪個遊戲角色？"))

        identity_questions = (
            "這是哪個型號？",
            "這是什麼產品？",
            "這是哪個遊戲角色？",
            "來自哪個遊戲？",
            "幫我查查看",
            "這是什麼顯卡？",
        )
        for question in identity_questions:
            with self.subTest(question=question):
                decision = self.policy.decide(question, image_count=1)
                self.assertIs(decision.intent, ImageResearchIntent.EXTERNAL_IDENTIFICATION)
                self.assertIs(decision.search_mode, SearchMode.REQUIRED)
                self.assertTrue(decision.requires_visual_extraction)

    def test_model_knowledge_safety_rule_is_included_for_image_prompts(self) -> None:
        prompt = PromptBuilder().build_system_prompt(includes_images=True)
        self.assertIn("missing model knowledge", prompt)
        self.assertIn("不得因模型內部知識", prompt)

    def test_image_without_a_research_question_never_falls_back_to_insufficient(self) -> None:
        decision = self.policy.decide("please comment on this", image_count=1)
        self.assertIs(decision.intent, ImageResearchIntent.VISIBLE_DESCRIPTION)
        self.assertIs(decision.search_mode, SearchMode.NONE)


class VisualEvidenceTests(unittest.TestCase):
    def test_report_is_immutable_and_rejects_inferred_searchable_text(self) -> None:
        item = VisualTextItem("X200", "X200", 0.8, 0, "center", True, True)
        with self.assertRaises(AttributeError):
            item.text = "other"  # type: ignore[misc]
        with self.assertRaises(ValueError):
            VisualTextItem("guess", "guess", 0.9, 0, "center", False, True)
        with self.assertRaises(ValueError):
            VisualTextItem("bad", "bad", 1.1, 0, "center", True, True)

    def test_parser_rejects_extra_fields_and_computes_searchable(self) -> None:
        config = settings().search.image_research
        assert config is not None
        payload = _json_payload()
        parsed = parse_visual_evidence_json(json.dumps(payload), image_count=1, settings=config.visual_extraction)
        self.assertEqual(parsed.status, VisualEvidenceStatus.SUFFICIENT)
        self.assertTrue(parsed.visible_text_items[0].searchable)
        payload["unexpected"] = True
        with self.assertRaises(VisualEvidenceExtractionError):
            parse_visual_evidence_json(json.dumps(payload), image_count=1, settings=config.visual_extraction)


class CandidateAndResolutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = settings()
        assert self.config.search.image_research is not None
        self.research = self.config.search.image_research

    def test_direct_brand_model_yields_deterministic_bounded_candidates_and_queries(self) -> None:
        candidates = EntityCandidateGenerator(self.research.visual_extraction, self.research.entity_resolution).generate(report())
        self.assertEqual(candidates[0].canonical_name, "BrandX X200 Pro")
        self.assertTrue(candidates[0].direct_text_support)
        plan = CandidateSearchPlanner(self.config.search.policy, self.research.entity_resolution).build(
            user_query="這是哪個型號", candidates=candidates, recent=True
        )
        self.assertEqual(plan.queries[0].source, "user_explicit")
        self.assertIn('"BrandX X200 Pro"', tuple(query.text for query in plan.queries))
        self.assertLessEqual(len(plan.queries), self.config.search.policy.max_query_count)

    def test_low_confidence_model_cannot_make_candidate(self) -> None:
        low = VisualEvidenceReport(
            status=VisualEvidenceStatus.PARTIAL,
            visible_text_items=(VisualTextItem("X999", "X999", 0.2, 0, "center", True, False),),
            object_clues=(), distinctive_features=(), date_clues=(), visible_brand_candidates=(),
            visible_model_candidates=("X999",), visible_version_candidates=(), image_count=1,
            evidence_summary="", uncertainty_notes=("unclear",), generated_at_utc=datetime.now(timezone.utc),
        )
        candidates = EntityCandidateGenerator(self.research.visual_extraction, self.research.entity_resolution).generate(low)
        self.assertEqual(candidates, ())

    def test_speaker_name_and_dialogue_are_not_made_into_a_work_title(self) -> None:
        dialogue_report = VisualEvidenceReport(
            status=VisualEvidenceStatus.SUFFICIENT,
            visible_text_items=(
                VisualTextItem("Mira", "Mira", 0.99, 0, "center", True, True),
                VisualTextItem(
                    "We must leave before dawn.",
                    "We must leave before dawn.",
                    0.99,
                    0,
                    "center",
                    True,
                    True,
                ),
            ),
            object_clues=(), distinctive_features=(), date_clues=(),
            visible_brand_candidates=(), visible_model_candidates=("Mira",),
            visible_version_candidates=(), image_count=1,
            evidence_summary="A character dialogue scene.", uncertainty_notes=(),
            generated_at_utc=datetime.now(timezone.utc),
        )

        candidates, diagnostics = EntityCandidateGenerator(
            self.research.visual_extraction, self.research.entity_resolution
        ).generate_with_diagnostics(dialogue_report)
        plan = CandidateSearchPlanner(
            self.config.search.policy, self.research.entity_resolution
        ).build(
            user_query="Who is this character?", candidates=candidates, recent=False
        )

        self.assertEqual(1, len(candidates))
        self.assertIs(EntityCandidateType.CHARACTER_NAME, candidates[0].candidate_type)
        self.assertEqual("Mira", candidates[0].canonical_name)
        self.assertEqual(1, diagnostics.speaker_name_candidate_count)
        self.assertEqual(1, diagnostics.dialogue_text_rejected_count)
        self.assertEqual(1, diagnostics.title_dialogue_merge_rejected_count)
        self.assertEqual(0, diagnostics.combined_title_candidate_count)
        self.assertEqual(1, diagnostics.title_like_text_count)
        self.assertTrue(plan.queries)
        self.assertTrue(all(
            "leave before dawn" not in query.text.casefold()
            for query in plan.queries
        ))
        self.assertFalse(any(
            candidate.candidate_type in {
                EntityCandidateType.PRODUCT,
                EntityCandidateType.GAME_TITLE,
                EntityCandidateType.WORK_TITLE,
            }
            for candidate in candidates
        ))

    def test_single_cjk_speaker_name_is_not_lost_before_hybrid_routing(self) -> None:
        dialogue_report = VisualEvidenceReport(
            status=VisualEvidenceStatus.SUFFICIENT,
            visible_text_items=(
                VisualTextItem("凜", "凜", 0.99, 0, "center", True, True),
                VisualTextItem(
                    "我們必須在黎明前離開。",
                    "我們必須在黎明前離開。",
                    0.99,
                    0,
                    "center",
                    True,
                    True,
                ),
            ),
            object_clues=(), distinctive_features=(), date_clues=(),
            visible_brand_candidates=(), visible_model_candidates=("凜",),
            visible_version_candidates=(), image_count=1,
            evidence_summary="A dialogue scene.", uncertainty_notes=(),
            generated_at_utc=datetime.now(timezone.utc),
        )

        candidates, diagnostics = EntityCandidateGenerator(
            self.research.visual_extraction, self.research.entity_resolution
        ).generate_with_diagnostics(dialogue_report)

        self.assertEqual(1, len(candidates))
        self.assertIs(EntityCandidateType.CHARACTER_NAME, candidates[0].candidate_type)
        self.assertEqual("凜", candidates[0].canonical_name)
        self.assertEqual(1, diagnostics.speaker_name_candidate_count)
        self.assertEqual(1, diagnostics.dialogue_text_rejected_count)
        self.assertFalse(any(
            candidate.candidate_type is EntityCandidateType.PRODUCT
            for candidate in candidates
        ))

    def test_title_screen_visible_text_becomes_one_aliased_game_candidate_and_queries(self) -> None:
        title_report = VisualEvidenceReport(
            status=VisualEvidenceStatus.SUFFICIENT,
            visible_text_items=(
                VisualTextItem("明日方舟", "明日方舟", 0.99, 0, "center", True, True),
                VisualTextItem("終末地", "終末地", 0.99, 0, "center", True, True),
                VisualTextItem(
                    "ARKNIGHTS ENDFIELD", "ARKNIGHTS ENDFIELD", 0.99, 0,
                    "center", True, True,
                ),
            ),
            object_clues=(), distinctive_features=(), date_clues=(),
            visible_brand_candidates=(), visible_model_candidates=(),
            visible_version_candidates=(), image_count=1,
            evidence_summary="A game title login screen is visible.",
            uncertainty_notes=(), generated_at_utc=datetime.now(timezone.utc),
        )
        generator = EntityCandidateGenerator(
            self.research.visual_extraction, self.research.entity_resolution
        )

        candidates, diagnostics = generator.generate_with_diagnostics(title_report)
        plan = CandidateSearchPlanner(
            self.config.search.policy, self.research.entity_resolution
        ).build(
            user_query="which game is this from?",
            candidates=candidates,
            recent=True,
        )

        self.assertEqual(len(candidates), 1)
        candidate = candidates[0]
        self.assertIs(candidate.candidate_type, EntityCandidateType.GAME_TITLE)
        self.assertEqual(candidate.canonical_name, "明日方舟 終末地")
        self.assertIn("ARKNIGHTS ENDFIELD", candidate.aliases)
        self.assertEqual(diagnostics.visible_text_candidate_input_count, 3)
        self.assertEqual(diagnostics.combined_title_candidate_count, 1)
        self.assertEqual(diagnostics.alias_group_count, 1)
        self.assertEqual(diagnostics.final_candidate_count, 1)
        self.assertGreater(len(plan.queries), 0)

    def test_colocated_multilingual_title_is_one_canonical_candidate_without_a_screen_hint(self) -> None:
        title_report = VisualEvidenceReport(
            status=VisualEvidenceStatus.SUFFICIENT,
            visible_text_items=(
                VisualTextItem(
                    "\u661f\u969b\u9060\u5f81", "\u661f\u969b\u9060\u5f81",
                    0.99, 0, "center", True, True,
                ),
                VisualTextItem(
                    "Stellar Expedition", "Stellar Expedition",
                    0.99, 0, "center", True, True,
                ),
            ),
            object_clues=(), distinctive_features=(), date_clues=(),
            visible_brand_candidates=(), visible_model_candidates=(),
            visible_version_candidates=(), image_count=1,
            evidence_summary="", uncertainty_notes=(),
            generated_at_utc=datetime.now(timezone.utc),
        )

        candidates, diagnostics = EntityCandidateGenerator(
            self.research.visual_extraction, self.research.entity_resolution
        ).generate_with_diagnostics(title_report)

        self.assertEqual(1, len(candidates))
        self.assertEqual("\u661f\u969b\u9060\u5f81", candidates[0].canonical_name)
        self.assertEqual(("Stellar Expedition",), candidates[0].aliases)
        self.assertEqual(1, diagnostics.combined_title_candidate_count)
        self.assertEqual(1, diagnostics.alias_group_count)

    def test_work_title_suppresses_region_and_auxiliary_candidates_and_anchors_queries(self) -> None:
        title_report = VisualEvidenceReport(
            status=VisualEvidenceStatus.SUFFICIENT,
            visible_text_items=(
                VisualTextItem(
                    "\u661f\u969b\u9060\u5f81", "\u661f\u969b\u9060\u5f81",
                    0.99, 0, "center", True, True,
                ),
                VisualTextItem(
                    "Stellar Expedition", "Stellar Expedition",
                    0.99, 0, "center", True, True,
                ),
                VisualTextItem("Asia", "Asia", 0.99, 0, "bottom_right", True, True),
                VisualTextItem("Server 01", "Server 01", 0.99, 0, "bottom_right", True, True),
            ),
            object_clues=(
                VisualObjectClue("server", "regional login selector", 0.95, 0, "bottom_right", True),
            ),
            distinctive_features=(), date_clues=(),
            visible_brand_candidates=("Asia",), visible_model_candidates=("Server 01",),
            visible_version_candidates=(), image_count=1,
            evidence_summary="A game title login screen is visible.",
            uncertainty_notes=(), generated_at_utc=datetime.now(timezone.utc),
        )
        generator = EntityCandidateGenerator(
            self.research.visual_extraction, self.research.entity_resolution
        )

        candidates, diagnostics = generator.generate_with_diagnostics(title_report)
        plan, query_diagnostics = CandidateSearchPlanner(
            self.config.search.policy, self.research.entity_resolution
        ).build_with_diagnostics(
            user_query="Which game is this?", candidates=candidates, recent=True
        )

        self.assertEqual(1, len(candidates))
        self.assertEqual(EntityCandidateType.GAME_TITLE, candidates[0].candidate_type)
        self.assertNotIn("Asia", tuple(candidate.canonical_name for candidate in candidates))
        self.assertEqual(1, diagnostics.combined_title_candidate_count)
        self.assertEqual(1, diagnostics.alias_group_count)
        self.assertGreaterEqual(diagnostics.suppressed_auxiliary_candidate_count, 0)
        self.assertEqual(
            (("combined_title_clues:game_title", 1),),
            diagnostics.candidate_source_type_counts,
        )
        self.assertTrue(all(
            "\u661f\u969b\u9060\u5f81" in query.text
            or "Stellar Expedition" in query.text
            for query in plan.queries
        ))
        self.assertEqual(1, query_diagnostics.unanchored_query_rejected_count)
        self.assertIn(
            ("work_title_canonical", 1),
            query_diagnostics.query_anchor_type_counts,
        )
        self.assertIn(
            ("work_title_alias", 1),
            query_diagnostics.query_anchor_type_counts,
        )
        self.assertIn(
            ("work_title_canonical_alias", 1),
            query_diagnostics.query_anchor_type_counts,
        )

    def test_game_title_and_studio_mark_have_distinct_roles_and_title_anchored_queries(self) -> None:
        title_report = VisualEvidenceReport(
            status=VisualEvidenceStatus.SUFFICIENT,
            visible_text_items=(
                VisualTextItem(
                    "\u661f\u969b\u9060\u5f81", "\u661f\u969b\u9060\u5f81",
                    0.99, 0, "center", True, True,
                ),
                VisualTextItem(
                    "Stellar Expedition", "Stellar Expedition",
                    0.99, 0, "center", True, True,
                ),
                VisualTextItem(
                    "Nebula Studio", "Nebula Studio",
                    0.99, 0, "center", True, True,
                ),
            ),
            object_clues=(), distinctive_features=(), date_clues=(),
            visible_brand_candidates=("Nebula Studio",),
            visible_model_candidates=(), visible_version_candidates=(),
            image_count=1, evidence_summary="A game title login screen is visible.",
            uncertainty_notes=(), generated_at_utc=datetime.now(timezone.utc),
        )
        generator = EntityCandidateGenerator(
            self.research.visual_extraction, self.research.entity_resolution
        )

        candidates, diagnostics = generator.generate_with_diagnostics(title_report)
        plan, query_diagnostics = CandidateSearchPlanner(
            self.config.search.policy, self.research.entity_resolution
        ).build_with_diagnostics(
            user_query="Which game is this?", candidates=candidates, recent=False
        )

        title = next(
            candidate for candidate in candidates
            if candidate.candidate_type is EntityCandidateType.GAME_TITLE
        )
        studio = next(
            candidate for candidate in candidates
            if candidate.candidate_type is EntityCandidateType.ORGANIZATION
        )
        self.assertEqual("\u661f\u969b\u9060\u5f81", title.canonical_name)
        self.assertEqual(("Stellar Expedition",), title.aliases)
        self.assertEqual("Nebula Studio", studio.canonical_name)
        self.assertEqual(1, diagnostics.combined_title_candidate_count)
        self.assertEqual(1, diagnostics.alias_group_count)
        self.assertEqual(1, diagnostics.canonical_title_candidate_count)
        self.assertEqual(1, diagnostics.developer_candidate_count)
        self.assertTrue(all("Nebula Studio" != query.text for query in plan.queries))
        self.assertEqual(1, query_diagnostics.developer_only_query_rejected_count)
        self.assertEqual(0, query_diagnostics.quoted_query_count)
        self.assertIn(
            ("game_or_work_title", len(plan.queries)),
            query_diagnostics.query_primary_anchor_role_counts,
        )

    def test_studio_only_logo_remains_an_organization_search_candidate(self) -> None:
        studio_report = VisualEvidenceReport(
            status=VisualEvidenceStatus.SUFFICIENT,
            visible_text_items=(
                VisualTextItem(
                    "Nebula Studio", "Nebula Studio", 0.99, 0,
                    "center", True, True,
                ),
            ),
            object_clues=(), distinctive_features=(), date_clues=(),
            visible_brand_candidates=("Nebula Studio",),
            visible_model_candidates=(), visible_version_candidates=(),
            image_count=1, evidence_summary="A studio logo is visible.",
            uncertainty_notes=(), generated_at_utc=datetime.now(timezone.utc),
        )
        candidates = EntityCandidateGenerator(
            self.research.visual_extraction, self.research.entity_resolution
        ).generate(studio_report)
        plan, diagnostics = CandidateSearchPlanner(
            self.config.search.policy, self.research.entity_resolution
        ).build_with_diagnostics(
            user_query="Identify this logo", candidates=candidates, recent=False
        )

        self.assertEqual(1, len(candidates))
        self.assertIs(EntityCandidateType.ORGANIZATION, candidates[0].candidate_type)
        self.assertNotIn(candidates[0].candidate_type, {
            EntityCandidateType.GAME_TITLE, EntityCandidateType.WORK_TITLE,
        })
        self.assertTrue(any("Nebula Studio" in query.text for query in plan.queries))
        self.assertTrue(any(
            role == "developer_or_studio" and count > 0
            for role, count in diagnostics.query_primary_anchor_role_counts
        ))
        self.assertTrue(all("game" not in query.text.casefold() for query in plan.queries))

    def test_complete_english_work_title_can_form_a_short_independent_query(self) -> None:
        title_report = VisualEvidenceReport(
            status=VisualEvidenceStatus.SUFFICIENT,
            visible_text_items=(
                VisualTextItem(
                    "Stellar Expedition", "Stellar Expedition", 0.99,
                    0, "center", True, True,
                ),
            ),
            object_clues=(), distinctive_features=(), date_clues=(),
            visible_brand_candidates=(), visible_model_candidates=(),
            visible_version_candidates=(), image_count=1,
            evidence_summary="A game title screen is visible.", uncertainty_notes=(),
            generated_at_utc=datetime.now(timezone.utc),
        )
        candidates = EntityCandidateGenerator(
            self.research.visual_extraction, self.research.entity_resolution
        ).generate(title_report)
        plan = CandidateSearchPlanner(
            self.config.search.policy, self.research.entity_resolution
        ).build(user_query="What is this?", candidates=candidates, recent=False)

        self.assertEqual(EntityCandidateType.GAME_TITLE, candidates[0].candidate_type)
        self.assertIn("Stellar Expedition", tuple(query.text for query in plan.queries))
        self.assertTrue(all("title screen" not in query.text.casefold() for query in plan.queries))

    def test_search_cooccurrence_merges_separately_generated_title_candidates(self) -> None:
        title_report = VisualEvidenceReport(
            status=VisualEvidenceStatus.SUFFICIENT,
            visible_text_items=(
                VisualTextItem("\u661f\u969b\u9060\u5f81", "\u661f\u969b\u9060\u5f81", 0.99, 0, "center", True, True),
                VisualTextItem("Stellar Expedition", "Stellar Expedition", 0.99, 0, "center", True, True),
            ),
            object_clues=(), distinctive_features=(), date_clues=(),
            visible_brand_candidates=(), visible_model_candidates=(),
            visible_version_candidates=(), image_count=1,
            evidence_summary="", uncertainty_notes=(),
            generated_at_utc=datetime.now(timezone.utc),
        )
        separately_generated = (
            EntityCandidate(
                "candidate-cjk", EntityCandidateType.GAME_TITLE,
                "\u661f\u969b\u9060\u5f81", (), ("visual-text-0",),
                "generic_visible_text", 0.60, True, False, False, (),
            ),
            EntityCandidate(
                "candidate-en", EntityCandidateType.GAME_TITLE,
                "Stellar Expedition", (), ("visual-text-1",),
                "generic_visible_text", 0.60, True, False, False, (),
            ),
        )

        merged = EntityCandidateGenerator(
            self.research.visual_extraction, self.research.entity_resolution
        ).merge_search_cooccurring_title_candidates(
            title_report,
            separately_generated,
            snippet_evidence((
                ("publisher-news.example", "\u661f\u969b\u9060\u5f81 / Stellar Expedition", "\u661f\u969b\u9060\u5f81 Stellar Expedition announcement."),
            )),
        )

        self.assertEqual(1, len(merged))
        self.assertEqual("\u661f\u969b\u9060\u5f81", merged[0].canonical_name)
        self.assertEqual(("Stellar Expedition",), merged[0].aliases)

    def test_generic_ui_text_is_not_made_into_named_entity_candidates(self) -> None:
        ui_report = VisualEvidenceReport(
            status=VisualEvidenceStatus.SUFFICIENT,
            visible_text_items=(
                VisualTextItem("開始遊戲", "開始遊戲", 0.99, 0, "center", True, True),
                VisualTextItem("設定", "設定", 0.99, 0, "center", True, True),
                VisualTextItem("Asia", "Asia", 0.99, 0, "center", True, True),
            ),
            object_clues=(), distinctive_features=(), date_clues=(),
            visible_brand_candidates=(), visible_model_candidates=(),
            visible_version_candidates=(), image_count=1,
            evidence_summary="", uncertainty_notes=(),
            generated_at_utc=datetime.now(timezone.utc),
        )
        candidates, diagnostics = EntityCandidateGenerator(
            self.research.visual_extraction, self.research.entity_resolution
        ).generate_with_diagnostics(ui_report)

        self.assertEqual(candidates, ())
        self.assertEqual(diagnostics.generic_ui_text_rejected_count, 3)
        self.assertEqual(
            diagnostics.candidate_generation_reason, "only_generic_ui_text"
        )
        self.assertEqual(diagnostics.final_candidate_count, 0)

    def test_character_and_game_text_create_separate_named_entity_candidates(self) -> None:
        character_report = VisualEvidenceReport(
            status=VisualEvidenceStatus.SUFFICIENT,
            visible_text_items=(
                VisualTextItem("Aster", "Aster", 0.99, 0, "top_left", True, True),
                VisualTextItem(
                    "Skyward Saga", "Skyward Saga", 0.99, 0, "center", True, True
                ),
            ),
            object_clues=(
                VisualObjectClue(
                    "character", "named character portrait", 0.95, 0, "top_left",
                    True,
                ),
            ),
            distinctive_features=(), date_clues=(),
            visible_brand_candidates=(), visible_model_candidates=(),
            visible_version_candidates=(), image_count=1,
            evidence_summary="A game title screen is visible.",
            uncertainty_notes=(), generated_at_utc=datetime.now(timezone.utc),
        )
        candidates = EntityCandidateGenerator(
            self.research.visual_extraction, self.research.entity_resolution
        ).generate(character_report)

        types_by_name = {
            candidate.canonical_name: candidate.candidate_type
            for candidate in candidates
        }
        self.assertIs(types_by_name["Aster"], EntityCandidateType.CHARACTER_NAME)
        self.assertIs(types_by_name["Skyward Saga"], EntityCandidateType.GAME_TITLE)

    def test_high_confidence_named_text_without_product_hint_has_safe_generic_fallback(self) -> None:
        generic_report = VisualEvidenceReport(
            status=VisualEvidenceStatus.SUFFICIENT,
            visible_text_items=(
                VisualTextItem(
                    "Orion Protocol", "Orion Protocol", 0.95, 0, "center", True, True
                ),
            ),
            object_clues=(), distinctive_features=(), date_clues=(),
            visible_brand_candidates=(), visible_model_candidates=(),
            visible_version_candidates=(), image_count=1,
            evidence_summary="", uncertainty_notes=(),
            generated_at_utc=datetime.now(timezone.utc),
        )
        candidates, diagnostics = EntityCandidateGenerator(
            self.research.visual_extraction, self.research.entity_resolution
        ).generate_with_diagnostics(generic_report)

        self.assertEqual(len(candidates), 1)
        self.assertIs(
            candidates[0].candidate_type, EntityCandidateType.UNKNOWN_NAMED_ENTITY
        )
        self.assertEqual(diagnostics.candidate_generation_reason, "direct_visible_entity")

    def test_page_backed_exact_candidate_confirms_but_snippet_only_is_probable(self) -> None:
        candidates = EntityCandidateGenerator(self.research.visual_extraction, self.research.entity_resolution).generate(report())
        resolver = EntityResolver(self.research.entity_resolution)
        confirmed = resolver.resolve(report=report(), candidates=candidates, normalized_evidence=None, page_bundle=page_bundle(), recent_entity=False)
        self.assertEqual(confirmed.status, EntityResolutionStatus.CONFIRMED)
        probable = resolver.resolve(report=report(), candidates=candidates, normalized_evidence=None, page_bundle=None, recent_entity=False)
        self.assertNotEqual(probable.status, EntityResolutionStatus.CONFIRMED)

    def test_two_independent_high_relevance_snippets_are_probable_without_page_evidence(self) -> None:
        title_report = VisualEvidenceReport(
            status=VisualEvidenceStatus.SUFFICIENT,
            visible_text_items=(
                VisualTextItem("\u661f\u969b\u9060\u5f81", "\u661f\u969b\u9060\u5f81", 0.99, 0, "center", True, True),
                VisualTextItem("Stellar Expedition", "Stellar Expedition", 0.99, 0, "center", True, True),
            ),
            object_clues=(), distinctive_features=(), date_clues=(),
            visible_brand_candidates=(), visible_model_candidates=(),
            visible_version_candidates=(), image_count=1,
            evidence_summary="", uncertainty_notes=(),
            generated_at_utc=datetime.now(timezone.utc),
        )
        candidates = EntityCandidateGenerator(
            self.research.visual_extraction, self.research.entity_resolution
        ).generate(title_report)
        evidence = snippet_evidence((
            ("game-news-one.example", "Stellar Expedition announced", "Stellar Expedition game news."),
            ("game-news-two.example", "Stellar Expedition launch", "Coverage of Stellar Expedition."),
        ))

        with self.assertLogs("services.search.entity_resolver", level="INFO") as logs:
            result = EntityResolver(self.research.entity_resolution).resolve(
                report=title_report,
                candidates=candidates,
                normalized_evidence=evidence,
                page_bundle=None,
                request_id="snippet-consensus",
            )

        self.assertIs(result.status, EntityResolutionStatus.PROBABLE)
        self.assertIsNone(result.confirmed_candidate)
        self.assertEqual("brave_evidence", result.final_resolution_basis)
        metadata = "\n".join(logs.output)
        self.assertIn("canonical_candidate_count=1", metadata)
        self.assertIn("alias_group_count=1", metadata)
        self.assertIn("independent_high_relevance_snippet_count=2", metadata)
        self.assertIn("snippet_source_domain_count=2", metadata)
        self.assertIn("snippet_resolution_status=probable", metadata)
        self.assertIn("final_resolution_basis=brave_evidence", metadata)
        self.assertNotIn("Stellar Expedition", metadata)

    def test_unverified_raw_snippets_cannot_form_probable_consensus(self) -> None:
        candidate = EntityCandidate(
            candidate_id="candidate-dialogue",
            candidate_type=EntityCandidateType.CHARACTER_NAME,
            canonical_name="Mira",
            aliases=(),
            originating_clue_ids=("visual-text-0",),
            generation_source="generic_visible_text",
            initial_score=0.58,
            direct_text_support=True,
            visual_feature_support=False,
            date_support=False,
            uncertainty_notes=(),
        )
        dialogue_report = VisualEvidenceReport(
            status=VisualEvidenceStatus.SUFFICIENT,
            visible_text_items=(
                VisualTextItem("Mira", "Mira", 0.99, 0, "center", True, True),
            ),
            object_clues=(), distinctive_features=(), date_clues=(),
            visible_brand_candidates=(), visible_model_candidates=(),
            visible_version_candidates=(), image_count=1,
            evidence_summary="", uncertainty_notes=(),
            generated_at_utc=datetime.now(timezone.utc),
        )
        evidence = snippet_evidence((
            ("one.example", "Mira character", "Mira appears in a game."),
            ("two.example", "Mira profile", "Mira is listed by this site."),
        ))

        result = EntityResolver(self.research.entity_resolution).resolve(
            report=dialogue_report,
            candidates=(candidate,),
            normalized_evidence=evidence,
            page_bundle=None,
            verified_candidate_evidence_pair_count=0,
        )

        self.assertIs(result.status, EntityResolutionStatus.INSUFFICIENT)
        self.assertIn("no_verified_candidate_evidence", result.unresolved_reasons)

    def test_one_or_conflicting_snippet_is_ambiguous_not_probable(self) -> None:
        candidate = EntityCandidate(
            candidate_id="candidate-stellar",
            candidate_type=EntityCandidateType.GAME_TITLE,
            canonical_name="Stellar Expedition",
            aliases=("\u661f\u969b\u9060\u5f81",),
            originating_clue_ids=("visual-text-0",),
            generation_source="combined_title_clues",
            initial_score=0.72,
            direct_text_support=True,
            visual_feature_support=False,
            date_support=False,
            uncertainty_notes=(),
        )
        title_report = VisualEvidenceReport(
            status=VisualEvidenceStatus.SUFFICIENT,
            visible_text_items=(
                VisualTextItem("Stellar Expedition", "Stellar Expedition", 0.99, 0, "center", True, True),
            ),
            object_clues=(), distinctive_features=(), date_clues=(),
            visible_brand_candidates=(), visible_model_candidates=(),
            visible_version_candidates=(), image_count=1,
            evidence_summary="", uncertainty_notes=(),
            generated_at_utc=datetime.now(timezone.utc),
        )
        resolver = EntityResolver(self.research.entity_resolution)
        single = resolver.resolve(
            report=title_report,
            candidates=(candidate,),
            normalized_evidence=snippet_evidence((
                ("news-one.example", "Stellar Expedition", "Stellar Expedition game."),
            )),
            page_bundle=None,
        )
        conflicting = resolver.resolve(
            report=title_report,
            candidates=(candidate,),
            normalized_evidence=snippet_evidence((
                ("news-one.example", "Stellar Expedition", "Stellar Expedition game."),
                ("news-two.example", "Stellar Expedition report", "Stellar Expedition is not an official release."),
            )),
            page_bundle=None,
        )

        self.assertIs(single.status, EntityResolutionStatus.AMBIGUOUS)
        self.assertIn("single_high_relevance_snippet", single.unresolved_reasons)
        self.assertIs(conflicting.status, EntityResolutionStatus.AMBIGUOUS)
        self.assertIn("snippet_evidence_conflicts", conflicting.unresolved_reasons)

    def test_low_utility_snippets_cannot_form_probable_consensus(self) -> None:
        candidate = EntityCandidate(
            candidate_id="candidate-stellar",
            candidate_type=EntityCandidateType.GAME_TITLE,
            canonical_name="Stellar Expedition",
            aliases=(),
            originating_clue_ids=("visual-text-0",),
            generation_source="generic_visible_text",
            initial_score=0.60,
            direct_text_support=True,
            visual_feature_support=False,
            date_support=False,
            uncertainty_notes=(),
        )
        direct_report = VisualEvidenceReport(
            status=VisualEvidenceStatus.SUFFICIENT,
            visible_text_items=(
                VisualTextItem("Stellar Expedition", "Stellar Expedition", 0.99, 0, "center", True, True),
            ),
            object_clues=(), distinctive_features=(), date_clues=(),
            visible_brand_candidates=(), visible_model_candidates=(),
            visible_version_candidates=(), image_count=1,
            evidence_summary="", uncertainty_notes=(),
            generated_at_utc=datetime.now(timezone.utc),
        )
        result = EntityResolver(self.research.entity_resolution).resolve(
            report=direct_report,
            candidates=(candidate,),
            normalized_evidence=snippet_evidence((
                ("pinterest.com", "Stellar Expedition", "Stellar Expedition art."),
                ("freepik.com", "Stellar Expedition", "Stellar Expedition image."),
            )),
            page_bundle=None,
        )

        self.assertIs(result.status, EntityResolutionStatus.INSUFFICIENT)

    def test_consistency_marks_match_and_missing_is_not_conflict(self) -> None:
        candidates = EntityCandidateGenerator(self.research.visual_extraction, self.research.entity_resolution).generate(report())
        result = EntityResolver(self.research.entity_resolution).resolve(report=report(), candidates=candidates, normalized_evidence=None, page_bundle=page_bundle())
        assessment = VisualWebConsistencyEvaluator().assess(report=report(), resolution=result, page_bundle=page_bundle())
        self.assertTrue(assessment.consistent)
        absent = page_bundle("Unrelated official information")
        missing = VisualWebConsistencyEvaluator().assess(report=report(), resolution=result, page_bundle=absent)
        self.assertNotEqual(missing.consistency_level.value, "conflicting")


class _FakeProvider(LLMProvider):
    def __init__(
        self,
        output: str,
        *,
        finish_reason: str | None = "stop",
        output_tokens: int | None = 1,
    ) -> None:
        self.output = output
        self.finish_reason = finish_reason
        self.output_tokens = output_tokens
        self.requests = []

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(True, True, 4, frozenset({"image/jpeg"}))

    async def generate_request(self, request):
        self.requests.append(request)
        total_tokens = (
            1 + self.output_tokens
            if self.output_tokens is not None
            else None
        )
        return LLMResult(
            self.output,
            "qwen_vision",
            "qwen3.7-plus",
            ProviderUsage(
                "qwen_vision",
                "qwen3.7-plus",
                1 if self.output_tokens is not None else None,
                self.output_tokens,
                total_tokens,
                0 if self.output_tokens is not None else None,
                len(request.images),
                self.output_tokens is not None,
            ),
            self.finish_reason,
            1,
        )


class _SequencedFakeProvider(_FakeProvider):
    """Return a bounded sequence of synthetic provider responses."""

    def __init__(
        self, responses: tuple[tuple[str, str | None, int | None], ...]
    ) -> None:
        if not responses:
            raise ValueError("responses must not be empty.")
        first_output, first_finish_reason, first_output_tokens = responses[0]
        super().__init__(
            first_output,
            finish_reason=first_finish_reason,
            output_tokens=first_output_tokens,
        )
        self._responses = responses

    async def generate_request(self, request):
        response_index = min(len(self.requests), len(self._responses) - 1)
        self.output, self.finish_reason, self.output_tokens = self._responses[
            response_index
        ]
        return await super().generate_request(request)


class ExtractorTests(unittest.IsolatedAsyncioTestCase):
    async def test_length_finish_reason_skips_json_parser_and_raises_truncated(self) -> None:
        config = settings().search.image_research
        assert config is not None
        fake = _FakeProvider(
            '{"status":"sufficient"',
            finish_reason="length",
            output_tokens=1000,
        )
        extractor = QwenVisualEvidenceExtractor(fake, config.visual_extraction)

        with patch(
            "services.search.qwen_visual_evidence_extractor.parse_visual_evidence_json"
        ) as parser:
            with self.assertLogs(
                "services.search.qwen_visual_evidence_extractor", level="INFO"
            ) as logs:
                with self.assertRaises(VisualExtractionOutputTruncatedError):
                    await extractor.extract(images=(image(),), request_id="length-output")

        parser.assert_not_called()
        self.assertEqual(len(fake.requests), 2)
        self.assertEqual(
            fake.requests[1].system_prompt,
            ULTRA_COMPACT_VISUAL_EVIDENCE_SYSTEM_PROMPT,
        )
        metadata = "\n".join(logs.output)
        self.assertIn("finish_reason=length", metadata)
        self.assertIn("configured_max_output_tokens=1000", metadata)
        self.assertIn("output_tokens=1000", metadata)
        self.assertIn("parse_attempted=False", metadata)
        self.assertIn("error_category=output_truncated", metadata)
        self.assertIn("extraction_mode=retry_ultra_compact", metadata)
        self.assertIn("retry_invoked=True", metadata)
        self.assertIn("retry_reason=output_truncated", metadata)
        self.assertNotIn(fake.output, metadata)

    async def test_title_screen_uses_minimal_mode_and_retry_returns_searchable_evidence(
        self,
    ) -> None:
        config = settings().search.image_research
        assert config is not None
        payload = _json_payload()
        payload["visible_text_items"] = [
            {
                "text": "明日方舟",
                "confidence": 0.99,
                "source_image_index": 0,
                "region_hint": "center",
                "directly_visible": True,
            },
            {
                "text": "終末地",
                "confidence": 0.99,
                "source_image_index": 0,
                "region_hint": "center",
                "directly_visible": True,
            },
            {
                "text": "ARKNIGHTS ENDFIELD",
                "confidence": 0.99,
                "source_image_index": 0,
                "region_hint": "center",
                "directly_visible": True,
            },
        ]
        payload["visible_brand_candidates"] = []
        payload["visible_model_candidates"] = []
        payload["evidence_summary"] = "A game title screen is visible."
        fake = _SequencedFakeProvider(
            (
                ('{"status":"sufficient"', "length", 1000),
                (json.dumps(payload), "stop", 42),
            )
        )
        extractor = QwenVisualEvidenceExtractor(fake, config.visual_extraction)

        with self.assertLogs(
            "services.search.qwen_visual_evidence_extractor", level="INFO"
        ) as logs:
            extracted, result = await extractor.extract(
                images=(image(),), request_id="endfield-title-screen"
            )

        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(len(fake.requests), 2)
        self.assertEqual(fake.requests[0].system_prompt, VISUAL_EVIDENCE_SYSTEM_PROMPT)
        self.assertEqual(
            fake.requests[1].system_prompt,
            ULTRA_COMPACT_VISUAL_EVIDENCE_SYSTEM_PROMPT,
        )
        self.assertIn(
            "minimal extraction",
            fake.requests[0].user_message.parts[0].text,
        )
        self.assertEqual(
            {item.text for item in extracted.searchable_text_items},
            {"明日方舟", "終末地", "ARKNIGHTS ENDFIELD"},
        )
        metadata = "\n".join(logs.output)
        self.assertIn("extraction_mode=minimal", metadata)
        self.assertIn("extraction_mode=retry_ultra_compact", metadata)
        self.assertIn("retry_invoked=True", metadata)
        self.assertIn("retry_reason=output_truncated", metadata)
        self.assertIn("prioritized_visible_text_count=3", metadata)

    async def test_extractor_uses_one_multimodal_call_and_never_free_text_fallback(self) -> None:
        config = settings().search.image_research
        assert config is not None
        fake = _FakeProvider(json.dumps(_json_payload()))
        extractor = QwenVisualEvidenceExtractor(fake, config.visual_extraction)
        output, _ = await extractor.extract(images=(image(),), request_id="r1")
        self.assertEqual(output.image_count, 1)
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(len(fake.requests[0].images), 1)
        fake.output = "not-json"
        with self.assertRaises(VisualExtractionSchemaInvalidError):
            await extractor.extract(images=(image(),), request_id="r2")
        self.assertEqual(len(fake.requests), 2)

    async def test_stop_with_valid_json_builds_visual_evidence_report(self) -> None:
        config = settings().search.image_research
        assert config is not None
        fake = _FakeProvider(json.dumps(_json_payload()), finish_reason="stop")
        extractor = QwenVisualEvidenceExtractor(fake, config.visual_extraction)

        report, result = await extractor.extract(images=(image(),), request_id="valid-stop")

        self.assertIs(result.finish_reason, "stop")
        self.assertIs(report.status, VisualEvidenceStatus.SUFFICIENT)

    async def test_uncertainty_note_scalar_normalization_is_logged_without_content(self) -> None:
        config = settings().search.image_research
        assert config is not None
        payload = _json_payload()
        payload["uncertainty_notes"] = "private uncertainty text"
        extractor = QwenVisualEvidenceExtractor(
            _FakeProvider(json.dumps(payload), finish_reason="stop"),
            config.visual_extraction,
        )

        with self.assertLogs(
            "services.search.qwen_visual_evidence_extractor", level="INFO"
        ) as logs:
            report, _ = await extractor.extract(
                images=(image(),), request_id="notes-normalization"
            )

        self.assertEqual(("private uncertainty text",), report.uncertainty_notes)
        metadata = "\n".join(logs.output)
        self.assertIn("normalization_applied=True", metadata)
        self.assertIn("uncertainty_notes_normalization_count=1", metadata)
        self.assertNotIn("private uncertainty text", metadata)

    async def test_schema_failure_logs_safe_diagnostics_without_model_content(self) -> None:
        config = settings().search.image_research
        assert config is not None
        payload = _json_payload()
        payload["status"] = "Sufficient"
        payload["visible_text_items"][0]["confidence"] = 1.1
        fake = _FakeProvider(json.dumps(payload), finish_reason="stop", output_tokens=17)
        extractor = QwenVisualEvidenceExtractor(fake, config.visual_extraction)

        with self.assertLogs(
            "services.search.qwen_visual_evidence_extractor", level="INFO"
        ) as logs:
            with self.assertRaises(VisualExtractionSchemaInvalidError):
                await extractor.extract(images=(image(),), request_id="safe-schema-log")

        output = "\n".join(logs.output)
        self.assertIn("finish_reason=stop", output)
        self.assertIn("json_parse_success=True", output)
        self.assertIn("schema_validation_success=False", output)
        self.assertIn("schema_error_path=visible_text_items.0.confidence", output)
        self.assertIn("schema_error_validator=range", output)
        self.assertIn("schema_error_message_safe=confidence_out_of_range", output)
        self.assertIn("normalization_applied=True", output)
        self.assertIn("raw_status_value=Sufficient", output)
        self.assertIn("normalized_status_value=sufficient", output)
        self.assertIn("error_category=schema_invalid", output)
        self.assertNotIn("BrandX", output)
        self.assertNotIn("upper_right", output)

    async def test_non_object_visible_text_item_logs_types_without_content(self) -> None:
        config = settings().search.image_research
        assert config is not None
        payload = _json_payload()
        payload["visible_text_items"] = ["AMD Radeon RX 9050"]
        fake = _FakeProvider(json.dumps(payload), finish_reason="stop", output_tokens=17)
        extractor = QwenVisualEvidenceExtractor(fake, config.visual_extraction)

        with self.assertLogs(
            "services.search.qwen_visual_evidence_extractor", level="INFO"
        ) as logs:
            with self.assertRaises(VisualExtractionSchemaInvalidError):
                await extractor.extract(images=(image(),), request_id="type-schema-log")

        output = "\n".join(logs.output)
        self.assertIn("visible_text_items_container_type=array", output)
        self.assertIn("visible_text_items_first_item_type=string", output)
        self.assertIn("object_clues_first_item_type=empty", output)
        self.assertIn("distinctive_features_first_item_type=empty", output)
        self.assertIn("date_clues_first_item_type=empty", output)
        self.assertNotIn("AMD Radeon RX 9050", output)

    async def test_region_hint_alias_logs_safe_category_and_normalized_value(self) -> None:
        config = settings().search.image_research
        assert config is not None
        payload = _json_payload()
        payload["visible_text_items"][0]["region_hint"] = "upper_right"
        fake = _FakeProvider(json.dumps(payload), finish_reason="stop", output_tokens=17)
        extractor = QwenVisualEvidenceExtractor(fake, config.visual_extraction)

        with self.assertLogs(
            "services.search.qwen_visual_evidence_extractor", level="INFO"
        ) as logs:
            report, _ = await extractor.extract(images=(image(),), request_id="region-log")

        self.assertEqual(report.visible_text_items[0].region_hint, "top_right")
        output = "\n".join(logs.output)
        self.assertIn("raw_region_hint_category=alias", output)
        self.assertIn("normalized_region_hint=top_right", output)
        self.assertIn("region_hint_normalization_count=1", output)
        self.assertNotIn("BrandX", output)

    async def test_rejected_auxiliary_item_logs_only_safe_validation_metadata(self) -> None:
        config = settings().search.image_research
        assert config is not None
        payload = _json_payload()
        payload["object_clues"] = [{
            "category": "graphics_card",
            "visible_description": "dual-fan desktop graphics card",
            "confidence": 0.96,
            "source_image_index": 0,
            "region_hint": "center",
        }]
        fake = _FakeProvider(json.dumps(payload), finish_reason="stop", output_tokens=17)
        extractor = QwenVisualEvidenceExtractor(fake, config.visual_extraction)

        with self.assertLogs(
            "services.search.qwen_visual_evidence_extractor", level="INFO"
        ) as logs:
            report, _ = await extractor.extract(images=(image(),), request_id="auxiliary-log")

        self.assertEqual(report.object_clues, ())
        output = "\n".join(logs.output)
        self.assertIn("schema_validation_success=True", output)
        self.assertIn("schema_error_path=object_clues.0", output)
        self.assertIn("schema_error_validator=required", output)
        self.assertIn("schema_missing_property=directly_visible", output)
        self.assertIn("rejected_collection_name=object_clues", output)
        self.assertIn("rejected_item_index=0", output)
        self.assertIn("object_clues_input_count=1", output)
        self.assertIn("object_clues_accepted_count=0", output)
        self.assertIn("object_clues_rejected_count=1", output)
        self.assertIn("searchable_text_count=1", output)
        self.assertNotIn("dual-fan desktop graphics card", output)

    def test_complex_evidence_arrays_are_bounded_and_prompt_prioritizes_json(self) -> None:
        config = settings().search.image_research
        assert config is not None
        payload = _json_payload()
        payload["visible_text_items"] = [
            {
                "text": f"Visible label {index}",
                "confidence": 0.90,
                "source_image_index": 0,
                "region_hint": "center",
                "directly_visible": True,
            }
            for index in range(6)
        ]
        payload["visible_brand_candidates"] = []
        payload["visible_model_candidates"] = [
            f"Visible label {index}"
            for index in range(3)
        ]
        payload["object_clues"] = [
            {
                "category": "character",
                "visible_description": f"short clue {index}",
                "confidence": 0.80,
                "source_image_index": 0,
                "region_hint": "center",
                "directly_visible": True,
            }
            for index in range(2)
        ]
        payload["distinctive_features"] = [
            {
                "feature_type": "costume",
                "description": f"short feature {index}",
                "confidence": 0.80,
                "source_image_index": 0,
                "region_hint": "center",
            }
            for index in range(2)
        ]
        payload["uncertainty_notes"] = ["short note"]

        report = parse_visual_evidence_json(
            json.dumps(payload), image_count=1, settings=config.visual_extraction
        )

        self.assertEqual(
            len(report.visible_text_items), 6
        )
        self.assertEqual(
            len(report.object_clues), 2
        )
        self.assertEqual(
            len(report.distinctive_features), 2
        )
        self.assertEqual(
            len(report.visible_model_candidates),
            3,
        )
        self.assertEqual(len(report.uncertainty_notes), 1)
        self.assertIn("Prefer a valid, complete JSON object", VISUAL_EVIDENCE_SYSTEM_PROMPT)
        self.assertIn("unrelated background", VISUAL_EVIDENCE_SYSTEM_PROMPT)
        self.assertIn('"sufficient", "partial", or', VISUAL_EVIDENCE_SYSTEM_PROMPT)
        self.assertIn("uncertainty_notes MUST always be a JSON array", VISUAL_EVIDENCE_SYSTEM_PROMPT)
        self.assertIn('"uncertainty_notes": null', VISUAL_EVIDENCE_SYSTEM_PROMPT)
        self.assertIn("a single string.", VISUAL_EVIDENCE_SYSTEM_PROMPT)

        payload["uncertainty_notes"].append("one too many")
        with self.assertRaises(VisualExtractionSchemaInvalidError):
            parse_visual_evidence_json(
                json.dumps(payload), image_count=1, settings=config.visual_extraction
            )

    async def test_reply_images_remain_before_current_images_in_extraction_request(self) -> None:
        config = settings().search.image_research
        assert config is not None
        fake = _FakeProvider(json.dumps(_json_payload()))
        extractor = QwenVisualEvidenceExtractor(fake, config.visual_extraction)
        second = ImageInput("second.jpg", "image/jpeg", b"jpeg2", 4, 5, 6)
        await extractor.extract(images=(image(), second), request_id="r3", reply_image_count=1)
        image_parts = fake.requests[0].image_parts
        self.assertEqual(image_parts[0].source.value, "replied_message")
        self.assertEqual(image_parts[1].source.value, "current_message")


class VisualEvidenceDiagnosticTests(unittest.TestCase):
    def setUp(self) -> None:
        config = settings().search.image_research
        assert config is not None
        self.visual_settings = config.visual_extraction

    def _parse(self, payload: object):
        return parse_visual_evidence_json(
            json.dumps(payload), image_count=1, settings=self.visual_settings
        )

    @staticmethod
    def _object_clue() -> dict[str, object]:
        return {
            "category": "graphics_card",
            "visible_description": "dual-fan desktop graphics card",
            "confidence": 0.96,
            "source_image_index": 0,
            "region_hint": "center",
            "directly_visible": True,
        }

    def _assert_error(
        self,
        payload: object,
        error_type: type[VisualEvidenceExtractionError],
        *,
        path: str,
        validator: str,
        safe_message: str,
    ) -> None:
        with self.assertRaises(error_type) as caught:
            self._parse(payload)
        diagnostics = caught.exception.diagnostics
        self.assertTrue(diagnostics.parse_attempted)
        self.assertTrue(diagnostics.json_parse_success)
        self.assertEqual(diagnostics.schema_error_path, path)
        self.assertEqual(diagnostics.schema_error_validator, validator)
        self.assertEqual(diagnostics.schema_error_message_safe, safe_message)

    def test_complete_fenced_json_and_permitted_status_forms_are_normalized_only(self) -> None:
        cases = (
            ("SUFFICIENT", VisualEvidenceStatus.SUFFICIENT),
            ("Partial", VisualEvidenceStatus.PARTIAL),
            ("INSUFFICIENT", VisualEvidenceStatus.INSUFFICIENT),
        )
        for raw_status, expected_status in cases:
            payload = _json_payload()
            payload["status"] = raw_status
            with self.subTest(raw_status=raw_status):
                report = parse_visual_evidence_json(
                    "```json\n" + json.dumps(payload) + "\n```",
                    image_count=1,
                    settings=self.visual_settings,
                )
                self.assertIs(report.status, expected_status)

    def test_visible_text_items_accepts_objects_and_rejects_strings_or_tuple_like_arrays(self) -> None:
        valid = _json_payload()
        valid["visible_text_items"][0]["normalized_text"] = "BrandX"
        self.assertIs(self._parse(valid).status, VisualEvidenceStatus.SUFFICIENT)

        for item in ("AMD Radeon RX 9050", ["AMD Radeon RX 9050", 0.99]):
            payload = _json_payload()
            payload["visible_text_items"] = [item]
            with self.subTest(item_type=type(item).__name__):
                self._assert_error(
                    payload, VisualExtractionSchemaInvalidError,
                    path="visible_text_items.0", validator="type",
                    safe_message="object_required",
                )

    def test_empty_object_arrays_are_valid_when_status_is_not_sufficient(self) -> None:
        payload = _json_payload()
        payload["status"] = "partial"
        payload["visible_text_items"] = []
        payload["visible_brand_candidates"] = []
        payload["visible_model_candidates"] = []
        payload["visible_version_candidates"] = []

        report = self._parse(payload)

        self.assertIs(report.status, VisualEvidenceStatus.PARTIAL)
        self.assertEqual(report.visible_text_items, ())

    def test_uncertainty_notes_normalize_only_documented_scalar_or_null_forms(self) -> None:
        cases = (
            ([], ()),
            (["note"], ("note",)),
            ("note", ("note",)),
            ("", ()),
            (None, ()),
        )
        for raw_notes, expected_notes in cases:
            payload = _json_payload()
            payload["uncertainty_notes"] = raw_notes
            with self.subTest(raw_type=type(raw_notes).__name__):
                self.assertEqual(self._parse(payload).uncertainty_notes, expected_notes)

        invalid = _json_payload()
        invalid["uncertainty_notes"] = {"note": "not an array"}
        self._assert_error(
            invalid, VisualExtractionSchemaInvalidError,
            path="uncertainty_notes", validator="type", safe_message="array_required",
        )

    def test_normalized_uncertainty_notes_preserve_candidate_and_query_generation(self) -> None:
        config = settings()
        image_settings = config.search.image_research
        assert image_settings is not None
        payload = _json_payload()
        payload["uncertainty_notes"] = "one short note"

        report = self._parse(payload)
        candidates = EntityCandidateGenerator(
            image_settings.visual_extraction, image_settings.entity_resolution
        ).generate(report)
        plan = CandidateSearchPlanner(
            config.search.policy, image_settings.entity_resolution
        ).build(user_query="identify this visible entity", candidates=candidates, recent=True)

        self.assertGreaterEqual(len(report.visible_text_items), 1)
        self.assertGreaterEqual(len(candidates), 1)
        self.assertGreaterEqual(len(plan.queries), 1)

    def test_auxiliary_object_clues_are_kept_or_dropped_item_by_item(self) -> None:
        valid_payload = _json_payload()
        valid_payload["object_clues"] = [self._object_clue()]
        self.assertEqual(len(self._parse(valid_payload).object_clues), 1)

        for missing_key in ("directly_visible", "source_image_index"):
            payload = _json_payload()
            invalid = self._object_clue()
            del invalid[missing_key]
            payload["object_clues"] = [invalid]
            with self.subTest(missing_key=missing_key):
                self.assertEqual(self._parse(payload).object_clues, ())

        payload = _json_payload()
        invalid = self._object_clue()
        del invalid["directly_visible"]
        payload["object_clues"] = [self._object_clue(), invalid]
        report = self._parse(payload)
        self.assertEqual(len(report.object_clues), 1)
        self.assertEqual(report.object_clues[0].category, "graphics_card")

    def test_all_invalid_auxiliary_clues_do_not_block_core_candidate_and_query(self) -> None:
        config = settings()
        image_settings = config.search.image_research
        assert image_settings is not None
        payload = _json_payload()
        payload["visible_text_items"] = [{
            "text": "AMD Radeon RX 9050", "confidence": 0.99,
            "source_image_index": 0, "region_hint": "top_right",
            "directly_visible": True,
        }]
        payload["visible_brand_candidates"] = ["AMD"]
        payload["visible_model_candidates"] = ["Radeon RX 9050"]
        payload["object_clues"] = [{"category": "graphics_card"}]
        payload["distinctive_features"] = [["dual-fan"]]
        payload["date_clues"] = [{"raw_text": "2026"}]

        report = self._parse(payload)
        candidates = EntityCandidateGenerator(
            image_settings.visual_extraction, image_settings.entity_resolution
        ).generate(report)
        plan = CandidateSearchPlanner(
            config.search.policy, image_settings.entity_resolution
        ).build(user_query="identify this graphics card", candidates=candidates, recent=True)

        self.assertEqual(report.object_clues, ())
        self.assertEqual(report.distinctive_features, ())
        self.assertEqual(report.date_clues, ())
        self.assertGreaterEqual(len(report.searchable_text_items), 1)
        self.assertGreaterEqual(len(candidates), 1)
        self.assertGreaterEqual(len(plan.queries), 1)

    def test_region_hints_are_normalized_or_safely_degraded_before_schema_validation(self) -> None:
        cases = (
            ("top_right", "top_right"),
            ("upper_right", "top_right"),
            ("middle", "center"),
            ("top_center", "unknown"),
            ("unexpected_position", "unknown"),
        )
        for raw_hint, expected_hint in cases:
            payload = _json_payload()
            payload["visible_text_items"][0]["region_hint"] = raw_hint
            with self.subTest(raw_hint=raw_hint):
                report = self._parse(payload)
                self.assertEqual(report.visible_text_items[0].region_hint, expected_hint)

    def test_normalized_region_hint_keeps_direct_text_candidate_and_query(self) -> None:
        config = settings()
        image_settings = config.search.image_research
        assert image_settings is not None
        payload = _json_payload()
        payload["visible_text_items"] = [{
            "text": "AMD Radeon RX 9050", "confidence": 0.99,
            "source_image_index": 0, "region_hint": "upper_right",
            "directly_visible": True,
        }]
        payload["visible_brand_candidates"] = ["AMD"]
        payload["visible_model_candidates"] = ["Radeon RX 9050"]

        report = self._parse(payload)
        candidates = EntityCandidateGenerator(
            image_settings.visual_extraction, image_settings.entity_resolution
        ).generate(report)
        plan = CandidateSearchPlanner(
            config.search.policy, image_settings.entity_resolution
        ).build(user_query="identify this graphics card", candidates=candidates, recent=True)

        self.assertEqual(report.visible_text_items[0].region_hint, "top_right")
        self.assertGreaterEqual(len(candidates), 1)
        self.assertGreaterEqual(len(plan.queries), 1)

    def test_object_items_require_all_fields_and_other_nested_array_types_are_strict(self) -> None:
        missing_field = _json_payload()
        del missing_field["visible_text_items"][0]["confidence"]
        self._assert_error(
            missing_field, VisualExtractionSchemaInvalidError,
            path="visible_text_items.0", validator="required",
            safe_message="required_property_missing",
        )

        cases = (
            ("visible_brand_candidates", [{"brand": "AMD"}], "visible_brand_candidates.0", "string_required"),
            ("visible_model_candidates", [0], "visible_model_candidates.0", "string_required"),
            ("visible_version_candidates", [False], "visible_version_candidates.0", "string_required"),
            ("uncertainty_notes", [["note"]], "uncertainty_notes.0", "string_required"),
        )
        for key, invalid_value, path, safe_message in cases:
            payload = _json_payload()
            payload[key] = invalid_value
            with self.subTest(key=key):
                self._assert_error(
                    payload, VisualExtractionSchemaInvalidError,
                    path=path, validator="type", safe_message=safe_message,
                )

    def test_json_syntax_invalid_is_distinct_from_schema_invalid(self) -> None:
        with self.assertRaises(VisualExtractionJSONSyntaxInvalidError) as caught:
            parse_visual_evidence_json(
                "explanation before {not-json} explanation after",
                image_count=1,
                settings=self.visual_settings,
            )
        diagnostics = caught.exception.diagnostics
        self.assertTrue(diagnostics.parse_attempted)
        self.assertFalse(diagnostics.json_parse_success)
        self.assertEqual(diagnostics.schema_error_path, "<root>")
        self.assertEqual(diagnostics.schema_error_validator, "json_parse")
        self.assertEqual(diagnostics.schema_error_message_safe, "invalid_json_syntax")

    def test_schema_diagnostics_identify_missing_extra_and_invalid_values(self) -> None:
        missing = _json_payload()
        del missing["object_clues"]
        self._assert_error(
            missing, VisualExtractionSchemaInvalidError,
            path="<root>", validator="required", safe_message="required_property_missing",
        )

        extra = _json_payload()
        extra["reasoning"] = "not logged"
        self._assert_error(
            extra, VisualExtractionSchemaInvalidError,
            path="<root>", validator="additionalProperties",
            safe_message="additional_properties_not_allowed",
        )

        for status in ("success", "ok", "done"):
            invalid_status = _json_payload()
            invalid_status["status"] = status
            with self.subTest(status=status):
                self._assert_error(
                    invalid_status, VisualExtractionSchemaInvalidError,
                    path="status", validator="enum", safe_message="value_not_allowed",
                )

        missing_status = _json_payload()
        del missing_status["status"]
        self._assert_error(
            missing_status, VisualExtractionSchemaInvalidError,
            path="<root>", validator="required", safe_message="required_property_missing",
        )

        string_confidence = _json_payload()
        string_confidence["visible_text_items"][0]["confidence"] = "0.98"
        self._assert_error(
            string_confidence, VisualExtractionSchemaInvalidError,
            path="visible_text_items.0.confidence", validator="type",
            safe_message="number_required",
        )

        out_of_range_confidence = _json_payload()
        out_of_range_confidence["visible_text_items"][0]["confidence"] = 1.1
        self._assert_error(
            out_of_range_confidence, VisualExtractionSchemaInvalidError,
            path="visible_text_items.0.confidence", validator="range",
            safe_message="confidence_out_of_range",
        )

        notes_object = _json_payload()
        notes_object["uncertainty_notes"] = {"note": "unknown"}
        self._assert_error(
            notes_object, VisualExtractionSchemaInvalidError,
            path="uncertainty_notes", validator="type", safe_message="array_required",
        )

    def test_invalid_date_auxiliary_items_are_dropped_and_core_null_is_rejected(self) -> None:
        for parsed_date in ("", "unknown"):
            payload = _json_payload()
            payload["date_clues"] = [{
                "raw_text": "date", "parsed_date": parsed_date, "confidence": 0.9,
                "source_image_index": 0, "directly_visible": True,
            }]
            with self.subTest(parsed_date=parsed_date):
                self.assertEqual(self._parse(payload).date_clues, ())

        null_value = _json_payload()
        null_value["visible_text_items"][0]["text"] = None
        self._assert_error(
            null_value, VisualExtractionSchemaInvalidError,
            path="visible_text_items.0.text", validator="type", safe_message="string_required",
        )

    def test_domain_diagnostics_identify_image_index_and_searchable_contract(self) -> None:
        out_of_range_index = _json_payload()
        out_of_range_index["visible_text_items"][0]["source_image_index"] = 1
        self._assert_error(
            out_of_range_index, VisualExtractionDomainValidationError,
            path="visible_text_items.0.source_image_index", validator="domain_range",
            safe_message="source_image_index_out_of_range",
        )

        false_direct = _json_payload()
        false_direct["visible_text_items"][0]["directly_visible"] = False
        false_direct["visible_text_items"][0]["searchable"] = True
        self._assert_error(
            false_direct, VisualExtractionDomainValidationError,
            path="visible_text_items.0.searchable", validator="domain_rule",
            safe_message="searchable_requires_direct_high_confidence",
        )

    def test_report_construction_failure_has_its_own_category(self) -> None:
        payload = _json_payload()
        with patch(
            "services.search.qwen_visual_evidence_extractor.VisualEvidenceReport",
            side_effect=RuntimeError("construction failure"),
        ):
            with self.assertRaises(VisualExtractionReportConstructionError) as caught:
                self._parse(payload)
        diagnostics = caught.exception.diagnostics
        self.assertTrue(diagnostics.schema_validation_success)
        self.assertTrue(diagnostics.domain_validation_success)
        self.assertEqual(diagnostics.schema_error_path, "<report>")
        self.assertEqual(diagnostics.schema_error_validator, "construction")
        self.assertEqual(diagnostics.schema_error_message_safe, "report_construction_failed")


class _FakePreparedSearch:
    def __init__(
        self, config, *, result_bundle=None, normalized_evidence=None,
        evidence_bundle=None,
        verified_candidate_evidence_pair_count: int | None = None,
        error: Exception | None = None,
    ) -> None:
        self._settings = SimpleNamespace(policy=config.search.policy)
        self.calls = []
        self._result_bundle = result_bundle or page_bundle()
        self._normalized_evidence = normalized_evidence
        self._evidence_bundle = evidence_bundle
        self._verified_candidate_evidence_pair_count = (
            verified_candidate_evidence_pair_count
        )
        self._error = error

    async def run_prepared(
        self, *, decision, plan, context, user_query, scratch_seed,
        reserve_quota=True,
    ):
        self.calls.append((decision, plan, context, scratch_seed, reserve_quota))
        if self._error is not None:
            raise self._error
        return SearchOrchestrationResult(
            scratch_seed, "brave", True, self._normalized_evidence, None,
            self._evidence_bundle, self._result_bundle, None,
            self._verified_candidate_evidence_pair_count,
        )


class _AlwaysInsufficientResolver:
    def resolve(self, **_kwargs: object) -> EntityResolutionResult:
        return EntityResolutionResult(
            status=EntityResolutionStatus.INSUFFICIENT,
            confirmed_candidate=None,
            ranked_candidates=(),
            confidence=0.0,
            score_margin=0.0,
            supporting_passage_ids=(),
            contradicting_passage_ids=(),
            unresolved_reasons=("no_reliable_resolution",),
            generated_at_utc=datetime.now(timezone.utc),
        )


class _FallbackThenProbableResolver:
    """Return a better resolution only after the bounded fallback search."""

    def __init__(self) -> None:
        self.calls = 0

    def resolve(self, **_kwargs: object) -> EntityResolutionResult:
        self.calls += 1
        status = (
            EntityResolutionStatus.INSUFFICIENT
            if self.calls == 1
            else EntityResolutionStatus.PROBABLE
        )
        return EntityResolutionResult(
            status=status,
            confirmed_candidate=None,
            ranked_candidates=(),
            confidence=0.70 if status is EntityResolutionStatus.PROBABLE else 0.0,
            score_margin=0.20 if status is EntityResolutionStatus.PROBABLE else 0.0,
            supporting_passage_ids=(),
            contradicting_passage_ids=(),
            unresolved_reasons=("fixture",),
            generated_at_utc=datetime.now(timezone.utc),
        )


class _NoCandidateGenerator:
    """Test seam that proves reverse routing happens after generation, not before it."""

    def generate_with_diagnostics(
        self, _report: VisualEvidenceReport
    ) -> tuple[tuple[EntityCandidate, ...], CandidateGenerationDiagnostics]:
        return (), CandidateGenerationDiagnostics(
            visible_text_candidate_input_count=2,
            title_like_text_count=0,
            generic_ui_text_rejected_count=0,
            combined_title_candidate_count=0,
            alias_group_count=0,
            candidate_source_type_counts=(),
            candidate_role_counts=(),
            canonical_title_candidate_count=0,
            developer_candidate_count=0,
            suppressed_auxiliary_candidate_count=0,
            candidate_generation_reason="no_eligible_searchable_text",
            candidate_rejection_reason_counts=(),
            final_candidate_count=0,
            speaker_name_candidate_count=0,
            dialogue_text_rejected_count=1,
            title_dialogue_merge_rejected_count=1,
        )


class _RecordingReverseHintProvider(ReverseImageSearchProvider):
    provider_name = "fake_reverse"

    def __init__(self) -> None:
        self.calls = 0

    @property
    def available(self) -> bool:
        return True

    async def search(
        self, image_bytes: bytes, media_type: str, max_results: int
    ) -> ReverseImageSearchResponse:
        del image_bytes, media_type, max_results
        self.calls += 1
        return ReverseImageSearchResponse(
            availability=ReverseImageSearchAvailability.AVAILABLE,
            provider_name=self.provider_name,
            entity_hints=(
                ReverseImageEntityHint(
                    "Fixture Reverse Entity", 0.80, "web_entity"
                ),
            ),
        )


class ImageResearchOrchestratorTests(unittest.IsolatedAsyncioTestCase):
    async def test_prepare_with_no_images_is_not_applicable_before_policy_or_extraction(self) -> None:
        config = settings()
        research_settings = config.search.image_research
        assert research_settings is not None
        fake_provider = _FakeProvider("{}")
        fake_search = _FakePreparedSearch(config)
        orchestrator = ImageResearchOrchestrator(
            settings=research_settings,
            visual_extractor=QwenVisualEvidenceExtractor(
                fake_provider, research_settings.visual_extraction
            ),
            search_orchestrator=fake_search,  # type: ignore[arg-type]
        )
        from services.search.models import SearchExecutionContext

        prepared = await orchestrator.prepare(
            user_text="RX9050 expected release date",
            images=(),
            context=SearchExecutionContext(
                "no-images", 1, 2, 3, datetime.now(timezone.utc)
            ),
        )

        self.assertIsNone(prepared)
        self.assertEqual(fake_provider.requests, [])
        self.assertEqual(fake_search.calls, [])

    async def test_research_runs_extract_then_prepared_search_and_stays_request_local(self) -> None:
        config = settings()
        research_settings = config.search.image_research
        assert research_settings is not None
        payload = _json_payload()
        payload["visible_text_items"].append({
            "text": "X200 Pro", "confidence": 0.95, "source_image_index": 0,
            "region_hint": "center", "directly_visible": True,
        })
        payload["visible_model_candidates"] = ["X200 Pro"]
        payload["object_clues"] = [{"category": "partial_clue"}]
        fake_provider = _FakeProvider(json.dumps(payload))
        fake_search = _FakePreparedSearch(config)
        orchestrator = ImageResearchOrchestrator(
            settings=research_settings,
            visual_extractor=QwenVisualEvidenceExtractor(fake_provider, research_settings.visual_extraction),
            search_orchestrator=fake_search,  # type: ignore[arg-type]
        )
        from services.search.models import SearchExecutionContext
        prepared = await orchestrator.prepare(
            user_text="這是剛發布的哪個型號？", images=(image(),),
            context=SearchExecutionContext("request-1", 1, 2, 3, datetime.now(timezone.utc)),
        )
        assert prepared is not None
        self.assertTrue(prepared.requires_final_qwen)
        self.assertEqual(len(fake_provider.requests), 1)
        self.assertEqual(len(fake_search.calls), 1)
        assert prepared.scratch is not None
        self.assertIsNotNone(prepared.scratch.visual_evidence_report)
        assert prepared.visual_report is not None
        self.assertEqual(prepared.visual_report.object_clues, ())
        self.assertIsNotNone(prepared.scratch.final_image_research_bundle)
        self.assertFalse(hasattr(prepared.scratch, "persist"))

    async def test_truncated_title_screen_retry_continues_to_candidates_and_queries(self) -> None:
        config = settings()
        research_settings = config.search.image_research
        assert research_settings is not None
        payload = _json_payload()
        payload["visible_text_items"] = [
            {
                "text": "明日方舟",
                "confidence": 0.99,
                "source_image_index": 0,
                "region_hint": "center",
                "directly_visible": True,
            },
            {
                "text": "終末地",
                "confidence": 0.99,
                "source_image_index": 0,
                "region_hint": "center",
                "directly_visible": True,
            },
            {
                "text": "ARKNIGHTS ENDFIELD",
                "confidence": 0.99,
                "source_image_index": 0,
                "region_hint": "center",
                "directly_visible": True,
            },
        ]
        payload["visible_brand_candidates"] = []
        payload["visible_model_candidates"] = []
        payload["evidence_summary"] = "A game title screen is visible."
        fake_provider = _SequencedFakeProvider(
            (
                ('{"status":"sufficient"', "length", 1000),
                (json.dumps(payload), "stop", 42),
            )
        )
        fake_search = _FakePreparedSearch(
            config, result_bundle=page_bundle("ARKNIGHTS ENDFIELD")
        )
        orchestrator = ImageResearchOrchestrator(
            settings=research_settings,
            visual_extractor=QwenVisualEvidenceExtractor(
                fake_provider, research_settings.visual_extraction
            ),
            search_orchestrator=fake_search,  # type: ignore[arg-type]
        )
        from services.search.models import SearchExecutionContext

        with self.assertLogs(
            "services.search.image_research_orchestrator", level="INFO"
        ) as logs:
            prepared = await orchestrator.prepare(
                user_text="which game is this from?",
                images=(image(),),
                context=SearchExecutionContext(
                    "endfield-title-retry", 1, 2, 3, datetime.now(timezone.utc)
                ),
            )

        assert prepared is not None
        assert prepared.scratch is not None
        assert prepared.scratch.entity_candidates is not None
        assert prepared.scratch.candidate_search_plan is not None
        self.assertTrue(prepared.requires_final_qwen)
        self.assertEqual(len(fake_provider.requests), 2)
        self.assertEqual(len(fake_search.calls), 1)
        self.assertGreater(len(prepared.scratch.entity_candidates), 0)
        self.assertGreater(len(prepared.scratch.candidate_search_plan.queries), 0)
        self.assertIs(
            prepared.scratch.entity_candidates[0].candidate_type,
            EntityCandidateType.GAME_TITLE,
        )
        metadata = "\n".join(logs.output)
        self.assertIn("visible_text_candidate_input_count=3", metadata)
        self.assertIn("combined_title_candidate_count=1", metadata)
        self.assertIn("alias_group_count=1", metadata)
        self.assertIn("candidate_generation_reason=combined_title_clues", metadata)
        self.assertIn("final_candidate_count=1", metadata)
        self.assertIn("final_query_count=", metadata)

    async def test_rx_9050_verification_searches_before_any_normal_qwen_answer(self) -> None:
        config = settings()
        research_settings = config.search.image_research
        assert research_settings is not None
        payload = _json_payload()
        payload["visible_text_items"] = [{
            "text": "AMD Radeon RX 9050", "confidence": 0.99,
            "source_image_index": 0, "region_hint": "center",
            "directly_visible": True,
        }]
        payload["visible_brand_candidates"] = ["AMD"]
        payload["visible_model_candidates"] = ["Radeon RX 9050"]
        fake_provider = _FakeProvider(json.dumps(payload))
        fake_search = _FakePreparedSearch(
            config, result_bundle=page_bundle("AMD Radeon RX 9050")
        )
        orchestrator = ImageResearchOrchestrator(
            settings=research_settings,
            visual_extractor=QwenVisualEvidenceExtractor(
                fake_provider, research_settings.visual_extraction
            ),
            search_orchestrator=fake_search,  # type: ignore[arg-type]
        )
        from services.search.models import SearchExecutionContext

        prepared = await orchestrator.prepare(
            user_text="這是真的假的？真的有RX 9050嗎？",
            images=(image(),),
            context=SearchExecutionContext(
                "rx-9050", 1, 2, 3, datetime.now(timezone.utc)
            ),
        )

        assert prepared is not None
        self.assertIs(prepared.decision.intent, ImageResearchIntent.VERIFICATION)
        self.assertIs(prepared.decision.search_mode, SearchMode.REQUIRED)
        self.assertTrue(prepared.requires_final_qwen)
        self.assertEqual(len(fake_search.calls), 1)
        assert prepared.visual_report is not None
        self.assertIs(prepared.visual_report.status, VisualEvidenceStatus.SUFFICIENT)
        self.assertIn("Radeon RX 9050", prepared.visual_report.visible_model_candidates)
        assert prepared.scratch is not None
        assert prepared.scratch.entity_candidates is not None
        assert prepared.scratch.candidate_search_plan is not None
        self.assertGreaterEqual(len(prepared.scratch.entity_candidates), 1)
        self.assertGreaterEqual(len(prepared.scratch.candidate_search_plan.queries), 1)
        # The only Qwen call before search is the strict visual-evidence JSON
        # extraction; no ordinary direct-answer request is made at this stage.
        self.assertEqual(len(fake_provider.requests), 1)
        self.assertEqual(
            fake_provider.requests[0].system_prompt, VISUAL_EVIDENCE_SYSTEM_PROMPT
        )
        self.assertEqual(
            fake_provider.requests[0].model_config["output_token_limit"], 1000
        )

    async def test_current_game_entity_extracts_and_searches_before_final_answer(self) -> None:
        config = settings()
        research_settings = config.search.image_research
        assert research_settings is not None
        payload = _json_payload()
        payload["visible_text_items"] = [{
            "text": "Example Game", "confidence": 0.99,
            "source_image_index": 0, "region_hint": "center",
            "directly_visible": True,
        }]
        payload["visible_brand_candidates"] = []
        payload["visible_model_candidates"] = ["Example Game"]
        fake_provider = _FakeProvider(json.dumps(payload))
        fake_search = _FakePreparedSearch(
            config, result_bundle=page_bundle("Example Game")
        )
        orchestrator = ImageResearchOrchestrator(
            settings=research_settings,
            visual_extractor=QwenVisualEvidenceExtractor(
                fake_provider, research_settings.visual_extraction
            ),
            search_orchestrator=fake_search,  # type: ignore[arg-type]
        )
        from services.search.models import SearchExecutionContext

        prepared = await orchestrator.prepare(
            user_text="這好像是某個遊戲新出的角色，你可以幫我查查看是哪個遊戲嗎",
            images=(image(),),
            context=SearchExecutionContext(
                "game-current", 1, 2, 3, datetime.now(timezone.utc)
            ),
        )

        assert prepared is not None
        self.assertIs(
            prepared.decision.intent, ImageResearchIntent.CURRENT_ENTITY_RESEARCH
        )
        self.assertIs(prepared.decision.search_mode, SearchMode.REQUIRED)
        self.assertEqual(len(fake_search.calls), 1)
        self.assertEqual(len(fake_provider.requests), 1)
        self.assertEqual(
            fake_provider.requests[0].system_prompt, VISUAL_EVIDENCE_SYSTEM_PROMPT
        )

    async def test_truncated_visual_output_stops_before_search_or_final_qwen(self) -> None:
        config = settings()
        research_settings = config.search.image_research
        assert research_settings is not None
        fake_provider = _FakeProvider(
            '{"status":"sufficient"',
            finish_reason="length",
            output_tokens=1000,
        )
        fake_search = _FakePreparedSearch(config)
        orchestrator = ImageResearchOrchestrator(
            settings=research_settings,
            visual_extractor=QwenVisualEvidenceExtractor(
                fake_provider, research_settings.visual_extraction
            ),
            search_orchestrator=fake_search,  # type: ignore[arg-type]
        )
        from services.search.models import SearchExecutionContext

        with self.assertRaises(ImageResearchOutputTruncatedError):
            await orchestrator.prepare(
                user_text="這是真的假的？",
                images=(image(),),
                context=SearchExecutionContext(
                    "truncated-output", 1, 2, 3, datetime.now(timezone.utc)
                ),
            )

        self.assertEqual(fake_search.calls, [])
        # The bounded retry is also strict JSON extraction; no ordinary Qwen
        # answer can run after both attempts were truncated.
        self.assertEqual(len(fake_provider.requests), 2)

    async def test_invalid_visual_schema_stops_before_search_or_normal_qwen(self) -> None:
        config = settings()
        research_settings = config.search.image_research
        assert research_settings is not None
        payload = _json_payload()
        payload["visible_text_items"] = ["not an object"]
        fake_provider = _FakeProvider(json.dumps(payload), finish_reason="stop")
        fake_search = _FakePreparedSearch(config)
        orchestrator = ImageResearchOrchestrator(
            settings=research_settings,
            visual_extractor=QwenVisualEvidenceExtractor(
                fake_provider, research_settings.visual_extraction
            ),
            search_orchestrator=fake_search,  # type: ignore[arg-type]
        )
        from services.search.image_research_orchestrator import ImageResearchSchemaInvalidError
        from services.search.models import SearchExecutionContext

        with self.assertRaises(ImageResearchSchemaInvalidError):
            await orchestrator.prepare(
                user_text="identify this image",
                images=(image(),),
                context=SearchExecutionContext(
                    "invalid-schema", 1, 2, 3, datetime.now(timezone.utc)
                ),
            )

        self.assertEqual(fake_search.calls, [])
        self.assertEqual(len(fake_provider.requests), 1)

    async def test_rx_9050_search_failure_stops_before_a_normal_qwen_answer(self) -> None:
        config = settings()
        research_settings = config.search.image_research
        assert research_settings is not None
        payload = _json_payload()
        payload["visible_text_items"] = [{
            "text": "AMD Radeon RX 9050", "confidence": 0.99,
            "source_image_index": 0, "region_hint": "center",
            "directly_visible": True,
        }]
        payload["visible_brand_candidates"] = ["AMD"]
        payload["visible_model_candidates"] = ["Radeon RX 9050"]
        fake_provider = _FakeProvider(json.dumps(payload))
        fake_search = _FakePreparedSearch(
            config, error=SearchProviderUnavailableError("unavailable")
        )
        orchestrator = ImageResearchOrchestrator(
            settings=research_settings,
            visual_extractor=QwenVisualEvidenceExtractor(
                fake_provider, research_settings.visual_extraction
            ),
            search_orchestrator=fake_search,  # type: ignore[arg-type]
        )
        from services.search.models import SearchExecutionContext

        with self.assertRaises(ImageResearchSearchError):
            await orchestrator.prepare(
                user_text="這是真的假的？真的有RX 9050嗎？",
                images=(image(),),
                context=SearchExecutionContext(
                    "rx-9050-failure", 1, 2, 3, datetime.now(timezone.utc)
                ),
            )

        self.assertEqual(len(fake_search.calls), 1)
        self.assertEqual(len(fake_provider.requests), 1)

    async def test_rx_9050_without_page_evidence_stops_before_a_normal_qwen_answer(self) -> None:
        config = settings()
        research_settings = config.search.image_research
        assert research_settings is not None
        payload = _json_payload()
        payload["visible_text_items"] = [{
            "text": "AMD Radeon RX 9050", "confidence": 0.99,
            "source_image_index": 0, "region_hint": "center",
            "directly_visible": True,
        }]
        payload["visible_brand_candidates"] = ["AMD"]
        payload["visible_model_candidates"] = ["Radeon RX 9050"]
        fake_provider = _FakeProvider(json.dumps(payload))
        fake_search = _FakePreparedSearch(
            config,
            result_bundle=PageEvidenceBundle(
                PageEvidenceLevel.NONE, (), (), ()
            ),
        )
        orchestrator = ImageResearchOrchestrator(
            settings=research_settings,
            visual_extractor=QwenVisualEvidenceExtractor(
                fake_provider, research_settings.visual_extraction
            ),
            search_orchestrator=fake_search,  # type: ignore[arg-type]
        )
        from services.search.models import SearchExecutionContext

        with self.assertRaises(ImageResearchSearchError):
            await orchestrator.prepare(
                user_text="這是真的假的？真的有RX 9050嗎？",
                images=(image(),),
                context=SearchExecutionContext(
                    "rx-9050-no-pages", 1, 2, 3, datetime.now(timezone.utc)
                ),
            )

        self.assertEqual(len(fake_search.calls), 1)
        self.assertEqual(len(fake_provider.requests), 1)

    async def test_insufficient_entity_resolution_stops_before_final_qwen_answer(self) -> None:
        config = settings()
        research_settings = config.search.image_research
        assert research_settings is not None
        payload = _json_payload()
        payload["visible_text_items"] = [{
            "text": "AMD Radeon RX 9050", "confidence": 0.99,
            "source_image_index": 0, "region_hint": "center",
            "directly_visible": True,
        }]
        payload["visible_brand_candidates"] = ["AMD"]
        payload["visible_model_candidates"] = ["Radeon RX 9050"]
        fake_provider = _FakeProvider(json.dumps(payload))
        fake_search = _FakePreparedSearch(config)
        orchestrator = ImageResearchOrchestrator(
            settings=research_settings,
            visual_extractor=QwenVisualEvidenceExtractor(
                fake_provider, research_settings.visual_extraction
            ),
            search_orchestrator=fake_search,  # type: ignore[arg-type]
            entity_resolver=_AlwaysInsufficientResolver(),  # type: ignore[arg-type]
        )
        from services.search.models import SearchExecutionContext

        with self.assertRaises(ImageResearchInsufficientError):
            await orchestrator.prepare(
                user_text="這是什麼產品？",
                images=(image(),),
                context=SearchExecutionContext(
                    "resolution-insufficient", 1, 2, 3, datetime.now(timezone.utc)
                ),
            )

        self.assertEqual(len(fake_search.calls), 1)
        # The strict extraction is the only Qwen call; ordinary Qwen must not
        # receive an entity question after an insufficient resolution.
        self.assertEqual(len(fake_provider.requests), 1)

    async def test_insufficient_weak_character_search_runs_google_hint_then_revalidates_with_brave(self) -> None:
        config = settings()
        research_settings = config.search.image_research
        assert research_settings is not None
        payload = _json_payload()
        payload["visible_text_items"] = [{
            "text": "Mira", "confidence": 0.99,
            "source_image_index": 0, "region_hint": "center",
            "directly_visible": True,
        }, {
            "text": "We must leave before dawn.", "confidence": 0.99,
            "source_image_index": 0, "region_hint": "center",
            "directly_visible": True,
        }]
        payload["visible_brand_candidates"] = []
        payload["visible_model_candidates"] = []
        fake_provider = _FakeProvider(json.dumps(payload))
        fake_search = _FakePreparedSearch(
            config,
            normalized_evidence=snippet_evidence((
                ("fixture.example", "Fixture Reverse Entity", "Fixture Reverse Entity"),
            )),
            evidence_bundle=SimpleNamespace(items=(object(),)),
        )
        reverse_provider = _RecordingReverseHintProvider()
        router = HybridImageSearchRouter(
            research_settings.reverse_image_search,
            provider=reverse_provider,
        )
        resolver = _FallbackThenProbableResolver()
        orchestrator = ImageResearchOrchestrator(
            settings=research_settings,
            visual_extractor=QwenVisualEvidenceExtractor(
                fake_provider, research_settings.visual_extraction
            ),
            search_orchestrator=fake_search,  # type: ignore[arg-type]
            entity_resolver=resolver,  # type: ignore[arg-type]
            hybrid_image_search_router=router,
        )
        from services.search.models import SearchExecutionContext

        with self.assertLogs(
            "services.search.image_research_orchestrator", level="INFO"
        ) as logs:
            prepared = await orchestrator.prepare(
                user_text="identify this image",
                images=(image(),),
                context=SearchExecutionContext(
                    "reverse-fallback", 1, 2, 3, datetime.now(timezone.utc)
                ),
            )

        assert prepared is not None
        self.assertTrue(prepared.requires_final_qwen)
        self.assertEqual(reverse_provider.calls, 1)
        self.assertEqual(len(fake_search.calls), 2)
        self.assertTrue(fake_search.calls[0][-1])
        self.assertFalse(fake_search.calls[1][-1])
        self.assertEqual(resolver.calls, 2)
        metadata = "\n".join(logs.output)
        self.assertIn("speaker_name_candidate_count=1", metadata)
        self.assertIn("dialogue_text_rejected_count=1", metadata)
        self.assertIn("title_dialogue_merge_rejected_count=1", metadata)
        self.assertIn("post_text_search_fallback_evaluated=true", metadata)
        self.assertIn("post_text_search_resolution_status=insufficient", metadata)
        self.assertIn("reverse_search_route_reason=text_search_insufficient", metadata)

    async def test_no_verified_text_evidence_calls_google_once_after_unrelated_results(self) -> None:
        config = settings()
        research_settings = config.search.image_research
        assert research_settings is not None
        payload = _json_payload()
        payload["visible_text_items"] = [{
            "text": "Mira", "confidence": 0.99,
            "source_image_index": 0, "region_hint": "center",
            "directly_visible": True,
        }, {
            "text": "We must leave before dawn.", "confidence": 0.99,
            "source_image_index": 0, "region_hint": "center",
            "directly_visible": True,
        }]
        payload["visible_brand_candidates"] = []
        # The candidate generator must still prefer the dialogue UI role.
        payload["visible_model_candidates"] = ["Mira"]
        fake_provider = _FakeProvider(json.dumps(payload))
        fake_search = _FakePreparedSearch(
            config,
            result_bundle=PageEvidenceBundle(PageEvidenceLevel.NONE, (), (), ()),
            normalized_evidence=snippet_evidence(tuple(
                (f"unrelated-{index}.example", "Unrelated", "No matching entity.")
                for index in range(6)
            )),
            evidence_bundle=SimpleNamespace(items=tuple(object() for _ in range(6))),
            verified_candidate_evidence_pair_count=0,
        )
        reverse_provider = _RecordingReverseHintProvider()
        router = HybridImageSearchRouter(
            research_settings.reverse_image_search,
            provider=reverse_provider,
        )
        orchestrator = ImageResearchOrchestrator(
            settings=research_settings,
            visual_extractor=QwenVisualEvidenceExtractor(
                fake_provider, research_settings.visual_extraction
            ),
            search_orchestrator=fake_search,  # type: ignore[arg-type]
            hybrid_image_search_router=router,
        )
        from services.search.models import SearchExecutionContext

        with self.assertLogs(
            "services.search.image_research_orchestrator", level="INFO"
        ) as logs:
            with self.assertRaises(ImageResearchInsufficientError):
                await orchestrator.prepare(
                    user_text="identify this character",
                    images=(image(),),
                    context=SearchExecutionContext(
                        "reverse-unverified", 1, 2, 3, datetime.now(timezone.utc)
                    ),
                )

        first_candidates = fake_search.calls[0][3].entity_candidates
        self.assertEqual(1, len(first_candidates))
        self.assertIs(
            first_candidates[0].candidate_type,
            EntityCandidateType.CHARACTER_NAME,
        )
        self.assertEqual(reverse_provider.calls, 1)
        self.assertEqual(len(fake_search.calls), 2)
        self.assertIn(
            "reverse_search_route_reason=text_search_no_verified_evidence",
            "\n".join(logs.output),
        )
        metadata = "\n".join(logs.output)
        self.assertIn("post_visual_candidate_generation_started=true", metadata)
        self.assertIn("hybrid_router_reached=true", metadata)
        self.assertIn("reverse_provider_reached=true", metadata)

    async def test_empty_candidate_generation_reaches_hybrid_router_before_safe_failure(self) -> None:
        config = settings()
        research_settings = config.search.image_research
        assert research_settings is not None
        payload = _json_payload()
        payload["visible_text_items"] = [
            {
                "text": "凜",
                "confidence": 0.99,
                "source_image_index": 0,
                "region_hint": "center",
                "directly_visible": True,
            },
            {
                "text": "我們必須在黎明前離開。",
                "confidence": 0.99,
                "source_image_index": 0,
                "region_hint": "center",
                "directly_visible": True,
            },
        ]
        payload["visible_brand_candidates"] = []
        payload["visible_model_candidates"] = []
        fake_provider = _FakeProvider(json.dumps(payload))
        fake_search = _FakePreparedSearch(config)
        reverse_provider = _RecordingReverseHintProvider()
        orchestrator = ImageResearchOrchestrator(
            settings=research_settings,
            visual_extractor=QwenVisualEvidenceExtractor(
                fake_provider, research_settings.visual_extraction
            ),
            search_orchestrator=fake_search,  # type: ignore[arg-type]
            candidate_generator=_NoCandidateGenerator(),  # type: ignore[arg-type]
            hybrid_image_search_router=HybridImageSearchRouter(
                research_settings.reverse_image_search,
                provider=reverse_provider,
            ),
        )
        from services.search.models import SearchExecutionContext

        with self.assertLogs(
            "services.search.image_research_orchestrator", level="INFO"
        ) as logs:
            with self.assertRaises(ImageResearchInsufficientError):
                await orchestrator.prepare(
                    user_text="這是誰？",
                    images=(image(),),
                    context=SearchExecutionContext(
                        "empty-candidates", 1, 2, 3, datetime.now(timezone.utc)
                    ),
                )

        self.assertEqual(1, reverse_provider.calls)
        self.assertEqual(1, len(fake_search.calls))
        metadata = "\n".join(logs.output)
        self.assertIn("post_visual_candidate_generation_started=true", metadata)
        self.assertIn("hybrid_router_reached=true", metadata)
        self.assertIn("reverse_provider_reached=true", metadata)


def _json_payload() -> dict[str, object]:
    return {
        "status": "sufficient",
        "visible_text_items": [{"text": "BrandX", "confidence": 0.98, "source_image_index": 0, "region_hint": "top_left", "directly_visible": True}],
        "object_clues": [], "distinctive_features": [], "date_clues": [],
        "visible_brand_candidates": ["BrandX"], "visible_model_candidates": [],
        "visible_version_candidates": [], "evidence_summary": "Clear text.", "uncertainty_notes": [],
    }
