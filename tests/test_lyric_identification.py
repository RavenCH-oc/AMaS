"""Regression tests for literal, fail-closed lyric source lookup."""

from datetime import datetime, timezone
import unittest

from services.config_loader import SearchPolicySettings
from services.search.lyric_evidence import format_lyric_answer, resolve_lyric_evidence
from services.search.lyric_identification import (
    build_exact_queries,
    build_relaxed_query,
    diagnose_lyric_query_serialization,
    detect_lyric_identification,
    match_lyric_phrase,
)
from services.search.models import (
    EvidenceLevel, SearchEvidenceBundle, SearchEvidenceItem, SearchMode,
    SearchPolicyInput, SourceType,
)
from services.search.search_plan_builder import SearchPlanBuilder
from services.search.search_policy_engine import SearchPolicyEngine


def _settings() -> SearchPolicySettings:
    return SearchPolicySettings(True, True, True, True, True, True, True, True, True, True, True, 4, 240, 2000)


def _bundle(*items: SearchEvidenceItem) -> SearchEvidenceBundle:
    return SearchEvidenceBundle(
        query_summary="bounded", evidence_level=EvidenceLevel.MODERATE,
        items=items, generated_at_utc=datetime.now(timezone.utc),
        searched_freshness=(), limitations=(),
    )


def _item(*, title: str, snippet: str, rank: int = 1) -> SearchEvidenceItem:
    return SearchEvidenceItem(
        citation_id=rank, result_id=f"r{rank}", title=title,
        source_domain="example.test", url=f"https://example.test/{rank}",
        snippet=snippet, published_at=None, rank=rank, source_type=SourceType.NEWS,
        originating_query_index=1,
    )


class LyricPolicyTests(unittest.TestCase):
    def test_chinese_mixed_question_forms_are_lyrics_identification(self) -> None:
        phrase = "are the words spoken on their last breaths"
        for text in (
            f'"{phrase}" 是哪首歌的歌詞',
            f'"{phrase}" 出自哪一首歌',
            f'幫我找"{phrase}"這個歌詞出自哪一首歌',
            f'what song is "{phrase}" from',
            f'lyrics "{phrase}"',
        ):
            with self.subTest(text=text):
                identification = detect_lyric_identification(text)
                self.assertIsNotNone(identification)
                assert identification is not None
                self.assertEqual(phrase, identification.original_phrase)
                decision = SearchPolicyEngine(_settings()).decide(SearchPolicyInput(text))
                self.assertEqual(SearchMode.REQUIRED, decision.mode)
                self.assertEqual(
                    ("lyric_identification", "exact_phrase_lookup"),
                    decision.reason_codes,
                )

    def test_query_preserves_original_words_and_uses_distinctive_relaxed_fragment(self) -> None:
        phrase = "are the words spoken on their last breaths"
        identification = detect_lyric_identification(
            f'幫我找"{phrase}"這個歌詞出自哪一首歌'
        )
        assert identification is not None
        self.assertEqual((f'"{phrase}"', f'"{phrase}" lyrics'), build_exact_queries(identification))
        self.assertEqual('"words spoken on their last breaths" lyrics', build_relaxed_query(identification))
        plan = SearchPlanBuilder(_settings()).build(
            SearchPolicyEngine(_settings()).decide(
                SearchPolicyInput(f'"{phrase}" 是哪首歌的歌詞')
            ),
            f'"{phrase}" 是哪首歌的歌詞',
        )
        self.assertEqual(
            ["lyric_exact", "lyric_exact_with_keyword", "lyric_relaxed"],
            [query.source for query in plan.queries],
        )

    def test_planned_lyric_queries_are_literal_and_not_pre_encoded(self) -> None:
        phrase = "are the words spoken on their last breaths"
        identification = detect_lyric_identification(
            f'lyrics "{phrase}"'
        )
        assert identification is not None
        for query in (*build_exact_queries(identification), build_relaxed_query(identification)):
            with self.subTest(query=query):
                diagnostic = diagnose_lyric_query_serialization(query)
                self.assertTrue(diagnostic.valid)
                self.assertEqual(1, diagnostic.quote_pair_count)
                self.assertFalse(diagnostic.contains_instruction_text)
                self.assertFalse(diagnostic.double_escape_detected)
                self.assertFalse(diagnostic.url_encoded_before_provider)


class LyricEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.identification = detect_lyric_identification(
            '"you will get to say hello to my jaws" 是哪首歌的歌詞'
        )
        assert self.identification is not None

    def test_exact_phrase_can_confirm_clean_song_title(self) -> None:
        resolution = resolve_lyric_evidence(
            self.identification,
            _bundle(_item(title="Example Song Lyrics | Genius", snippet="you will get to say hello to my jaws")),
        )
        self.assertTrue(resolution.confirmed)
        self.assertEqual("exact_phrase", resolution.lyric_match_type)
        self.assertEqual("Example Song", resolution.canonical_title)
        self.assertEqual("這句歌詞出自《Example Song》。", format_lyric_answer(resolution))
        self.assertEqual(
            "This lyric is from “Example Song”.",
            format_lyric_answer(resolution, language="en"),
        )

    def test_localized_site_chrome_and_artist_are_not_part_of_song_title(self) -> None:
        resolution = resolve_lyric_evidence(
            self.identification,
            _bundle(_item(
                title="BITE! - Sān-Z & HOYO-MiX : paroles de chansons, vidéoclips et concerts",
                snippet="you will get to say hello to my jaws",
            )),
        )
        self.assertTrue(resolution.confirmed)
        self.assertEqual("BITE!", resolution.canonical_title)
        self.assertEqual("document_title_cleaned", resolution.canonical_song_title_source)
        self.assertEqual(1, resolution.localized_page_chrome_removed_count)

    def test_exact_phrase_can_include_explicit_work_metadata(self) -> None:
        phrase = "are the words spoken on their last breaths"
        identification = detect_lyric_identification(f'"{phrase}" 出自哪一首歌')
        assert identification is not None
        resolution = resolve_lyric_evidence(
            identification,
            _bundle(_item(
                title="Guided by Echoes | Arknights: Endfield OST",
                snippet=f"《明日方舟：終末地》 {phrase}",
            )),
        )
        self.assertTrue(resolution.confirmed)
        self.assertEqual("Guided by Echoes", resolution.canonical_title)
        self.assertEqual("Arknights: Endfield", resolution.work_name)
        answer = format_lyric_answer(resolution)
        self.assertIn("Guided by Echoes", answer)
        self.assertIn("Arknights: Endfield", answer)

    def test_keyword_only_results_cannot_confirm_a_song(self) -> None:
        phrase = "are the words spoken on their last breaths"
        identification = detect_lyric_identification(f'"{phrase}" 是哪首歌的歌詞')
        assert identification is not None
        resolution = resolve_lyric_evidence(
            identification,
            _bundle(
                _item(title="My Last Breath Lyrics", snippet="last breath and words"),
                _item(title="Best for Last", snippet="words for the last time", rank=2),
            ),
        )
        self.assertFalse(resolution.confirmed)
        self.assertIn(resolution.lyric_match_type, {"keyword_only", "no_match"})
        self.assertEqual("這句歌詞目前查不到可靠的出處。", format_lyric_answer(resolution))

    def test_ordered_near_match_is_allowed_but_changed_lyric_is_not(self) -> None:
        changed = match_lyric_phrase(
            self.identification, "You'll never get to say hello to my jaws"
        )
        self.assertFalse(changed.matched)
        self.assertIn(changed.match_type, {"distinctive_fragment", "keyword_only", "no_match"})


if __name__ == "__main__":
    unittest.main()
