"""Role-separated metadata regression tests for lyric identification."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import unittest

from services.config_loader import (
    LyricsSecondaryProviderSettings,
    SearchExecutionSettings,
    SearchPolicySettings,
    SearchSettings,
    SearchSourcePreferences,
)
from services.search.evidence_bundle_builder import EvidenceBundleBuilder
from services.search.lyric_evidence import (
    LocalizedTitleCandidate,
    _select_display_title,
    format_lyric_answer,
    resolve_lyric_evidence,
)
from services.search.lyric_identification import detect_lyric_identification
from services.search.models import (
    EvidenceLevel,
    SearchEvidenceBundle,
    SearchEvidenceItem,
    SearchExecutionContext,
    SearchResultItem,
    SourceType,
)
from services.search.search_orchestrator import (
    SearchOrchestrator,
    _localized_alias_for_canonical,
)
from services.search.search_plan_builder import SearchPlanBuilder
from services.search.search_policy_engine import SearchPolicyEngine
from services.search.search_provider import FakeSearchProvider
from services.search.search_result_normalizer import SearchResultNormalizer


_PHRASE = "are the words spoken on their last breaths"
_SONG = "Guided by Echoes"
_WORK = "Arknights: Endfield"
_LOCALIZED_WORK = "\u660e\u65e5\u65b9\u821f\uff1a\u7d42\u672b\u5730"


def _identification() -> object:
    value = detect_lyric_identification(f'lyrics "{_PHRASE}"')
    assert value is not None
    return value


def _evidence_item(
    *, title: str, snippet: str, rank: int = 1,
) -> SearchEvidenceItem:
    return SearchEvidenceItem(
        citation_id=rank,
        result_id=f"result-{rank}",
        title=title,
        source_domain="example.test",
        url=f"https://example.test/{rank}",
        snippet=snippet,
        published_at=None,
        rank=rank,
        source_type=SourceType.NEWS,
        originating_query_index=1,
    )


def _bundle(*items: SearchEvidenceItem) -> SearchEvidenceBundle:
    return SearchEvidenceBundle(
        query_summary="lyric-fixture",
        evidence_level=EvidenceLevel.MODERATE,
        items=items,
        generated_at_utc=datetime.now(timezone.utc),
        searched_freshness=(),
        limitations=(),
    )


def _settings() -> SearchSettings:
    policy = SearchPolicySettings(
        True, True, True, True, True, True, True, True, True, True, True,
        4, 240, 2_000,
    )
    execution = SearchExecutionSettings(2, 5, 4, True, 1, 4_000, 400, 6)
    return SearchSettings(
        True,
        policy,
        False,
        execution=execution,
        source_preferences=SearchSourcePreferences(),
    )


class LyricMetadataResolutionTests(unittest.TestCase):
    def test_ep_collection_before_track_is_normalized_to_track_then_collection(self) -> None:
        resolution = resolve_lyric_evidence(
            _identification(),
            _bundle(_evidence_item(
                title="訣 EP - Guided by Echoes OST",
                snippet=_PHRASE,
            )),
        )

        self.assertEqual("Guided by Echoes", resolution.canonical_song_title)
        self.assertEqual("訣 EP", resolution.work_name)
        self.assertEqual("soundtrack_track", resolution.metadata_relation_type)
        self.assertTrue(resolution.lyric_role_consistency_check_applied)
        self.assertTrue(resolution.lyric_role_swap_applied)
        self.assertEqual(
            "first_title_segment_has_container_marker",
            resolution.lyric_role_swap_reason,
        )
        self.assertFalse(resolution.lyric_song_candidate_container_marker)
        self.assertTrue(resolution.lyric_work_candidate_container_marker)

    def test_hangul_ep_collection_does_not_change_track_and_collection_roles(self) -> None:
        resolution = resolve_lyric_evidence(
            _identification(),
            _bundle(_evidence_item(
                title="결 EP - Guided by Echoes OST",
                snippet=_PHRASE,
            )),
        )

        self.assertEqual("Guided by Echoes", resolution.canonical_song_title)
        self.assertEqual("결 EP", resolution.work_name)
        self.assertTrue(resolution.canonical_song_title_verified)
        self.assertTrue(resolution.work_name_verified)
        self.assertEqual(
            "這句歌詞應該出自《Guided by Echoes》，收錄於《결 EP》。",
            format_lyric_answer(replace(resolution, status="probable")),
        )

    def test_song_work_title_order_variants_keep_the_same_roles(self) -> None:
        for title in (
            "訣 EP - Guided by Echoes OST",
            "Guided by Echoes - 訣 EP OST",
        ):
            with self.subTest(title=title):
                resolution = resolve_lyric_evidence(
                    _identification(),
                    _bundle(_evidence_item(title=title, snippet=_PHRASE)),
                )
                self.assertEqual("Guided by Echoes", resolution.canonical_song_title)
                self.assertEqual("訣 EP", resolution.work_name)

    def test_explicit_song_field_beats_ep_suffix_heuristic(self) -> None:
        resolution = resolve_lyric_evidence(
            _identification(),
            _bundle(_evidence_item(
                title='Song: "Example EP" | Album: "Example Collection"',
                snippet=_PHRASE,
            )),
        )

        self.assertEqual("Example EP", resolution.canonical_song_title)
        self.assertEqual("Example Collection", resolution.work_name)
        self.assertFalse(resolution.lyric_role_swap_applied)
        self.assertGreater(resolution.lyric_song_candidate_role_score, 0)
        self.assertEqual(
            "track_to_collection_explicit",
            resolution.lyric_relation_direction,
        )

    def test_song_work_and_localized_work_remain_role_separated(self) -> None:
        resolution = resolve_lyric_evidence(
            _identification(),
            _bundle(_evidence_item(
                title=f"{_SONG} | {_WORK} OST",
                snippet=_PHRASE,
            )),
        )

        self.assertTrue(resolution.canonical_song_title_verified)
        self.assertEqual(_SONG, resolution.canonical_song_title)
        self.assertEqual(_WORK, resolution.work_name)
        self.assertTrue(resolution.metadata_relation_verified)
        self.assertEqual("soundtrack_track", resolution.metadata_relation_type)
        self.assertNotEqual(resolution.work_name, resolution.canonical_song_title)

        localized = replace(
            resolution,
            localized_song_title=None,
            localized_work_name=_LOCALIZED_WORK,
        )
        self.assertEqual(
            f"\u9019\u53e5\u6b4c\u8a5e\u51fa\u81ea\u300a{_SONG}\u300b\uff0c"
            f"\u6536\u9304\u65bc\u300a{_LOCALIZED_WORK}\u300b\u3002",
            format_lyric_answer(localized),
        )

    def test_zh_hant_work_alias_beats_hangul_canonical_for_chinese_answer(self) -> None:
        resolution = replace(
            resolve_lyric_evidence(
                _identification(),
                _bundle(_evidence_item(
                    title=f"{_SONG} | {_WORK} OST",
                    snippet=_PHRASE,
                )),
            ),
            status="probable",
            canonical_song_title=_SONG,
            work_name="결 EP",
            localized_work_name="訣 EP",
            canonical_song_title_verified=True,
            work_name_verified=True,
            metadata_relation_verified=True,
        )

        self.assertEqual(
            "這句歌詞應該出自《Guided by Echoes》，收錄於《訣 EP》。",
            format_lyric_answer(resolution, language="zh-TW"),
        )

    def test_only_reliable_hangul_work_title_is_retained_when_no_better_title_exists(self) -> None:
        self.assertEqual(
            "결 EP",
            _select_display_title(
                None,
                (LocalizedTitleCandidate("결 EP", locale="ko", source="primary"),),
                preferred_locale="zh-TW",
            ),
        )

    def test_canonical_english_title_beats_an_unreliable_hangul_alias(self) -> None:
        self.assertEqual(
            _SONG,
            _select_display_title(
                _SONG,
                (
                    LocalizedTitleCandidate(
                        "안내된 메아리",
                        locale="ko",
                        source="untrusted_page_language",
                        reliable=False,
                    ),
                ),
                preferred_locale="zh-Hant",
            ),
        )

    def test_answer_never_reverses_song_and_work_roles(self) -> None:
        resolution = replace(
            resolve_lyric_evidence(
                _identification(),
                _bundle(_evidence_item(
                    title=f"{_SONG} | {_WORK} OST",
                    snippet=_PHRASE,
                )),
            ),
            status="probable",
            work_name="訣 EP",
            localized_work_name=None,
        )

        answer = format_lyric_answer(resolution)

        self.assertEqual(
            "這句歌詞應該出自《Guided by Echoes》，收錄於《訣 EP》。",
            answer,
        )
        self.assertNotIn("《訣 EP》是《Guided by Echoes》的歌曲", answer)

    def test_song_only_answer_keeps_the_song_role(self) -> None:
        resolution = replace(
            resolve_lyric_evidence(
                _identification(),
                _bundle(_evidence_item(
                    title="Example Song Lyrics | Genius",
                    snippet=_PHRASE,
                )),
            ),
            status="probable",
        )

        self.assertEqual(
            "這句歌詞應該出自《Example Song》。",
            format_lyric_answer(resolution),
        )

    def test_ep_suffix_is_not_duplicated_in_the_collection_phrase(self) -> None:
        resolution = replace(
            resolve_lyric_evidence(
                _identification(),
                _bundle(_evidence_item(
                    title=f"{_SONG} | {_WORK} OST",
                    snippet=_PHRASE,
                )),
            ),
            status="probable",
            work_name="訣 EP",
            localized_work_name="訣 EP",
        )

        answer = format_lyric_answer(resolution)

        self.assertEqual(1, answer.count("EP"))
        self.assertNotIn("EP EP", answer)

    def test_exact_lyric_without_work_relation_answers_song_only(self) -> None:
        resolution = resolve_lyric_evidence(
            _identification(),
            _bundle(_evidence_item(
                title="Example Song Lyrics | Genius",
                snippet=_PHRASE,
            )),
        )

        self.assertTrue(resolution.canonical_song_title_verified)
        self.assertFalse(resolution.metadata_relation_verified)
        self.assertEqual(
            "\u9019\u53e5\u6b4c\u8a5e\u51fa\u81ea\u300aExample Song\u300b\u3002",
            format_lyric_answer(resolution),
        )

    def test_work_ep_document_title_classifies_song_and_work_separately(self) -> None:
        resolution = resolve_lyric_evidence(
            _identification(),
            _bundle(_evidence_item(
                title=f"{_WORK} EP: {_SONG}",
                snippet=_PHRASE,
            )),
        )

        self.assertEqual(_SONG, resolution.canonical_song_title)
        self.assertEqual(_WORK, resolution.work_name)
        self.assertEqual("character_ep", resolution.metadata_relation_type)

    def test_mixed_song_work_wiki_fixture_never_promotes_the_work_to_song(self) -> None:
        resolution = resolve_lyric_evidence(
            _identification(),
            _bundle(
                _evidence_item(
                    title=f"{_WORK} - Official Website",
                    snippet=_PHRASE,
                    rank=1,
                ),
                _evidence_item(
                    title=f"{_WORK} Wiki",
                    snippet=_PHRASE,
                    rank=2,
                ),
                _evidence_item(
                    title=f"{_SONG} | {_WORK} Wiki",
                    snippet=_PHRASE,
                    rank=3,
                ),
            ),
        )

        self.assertTrue(resolution.canonical_song_title_verified)
        self.assertEqual(_SONG, resolution.canonical_song_title)
        self.assertEqual(_WORK, resolution.work_name)
        self.assertTrue(resolution.work_name_verified)
        self.assertTrue(resolution.metadata_relation_verified)
        self.assertGreaterEqual(resolution.song_role_evidence_candidate_count, 1)
        self.assertGreaterEqual(resolution.work_role_evidence_candidate_count, 2)
        self.assertNotEqual(_WORK, resolution.canonical_song_title)

    def test_bare_document_title_without_song_cue_is_not_a_song(self) -> None:
        resolution = resolve_lyric_evidence(
            _identification(),
            _bundle(_evidence_item(title=_WORK, snippet=_PHRASE)),
        )

        self.assertFalse(resolution.canonical_song_title_verified)
        self.assertIsNone(resolution.canonical_song_title)
        self.assertEqual(
            "\u9019\u53e5\u6b4c\u8a5e\u76ee\u524d\u67e5\u4e0d\u5230\u53ef\u9760\u7684\u51fa\u8655\u3002",
            format_lyric_answer(resolution),
        )

    def test_cross_field_collision_rejects_a_work_name_as_a_song(self) -> None:
        work_name = "Example Game"
        resolution = resolve_lyric_evidence(
            _identification(),
            _bundle(
                _evidence_item(
                    title=f"{work_name} - Official Website",
                    snippet=_PHRASE,
                    rank=1,
                ),
                _evidence_item(
                    title=f"{work_name} Lyrics",
                    snippet=_PHRASE,
                    rank=2,
                ),
            ),
        )

        self.assertFalse(resolution.canonical_song_title_verified)
        self.assertEqual(1, resolution.song_work_field_collision_count)
        self.assertIn(
            ("song_work_field_collision", 1),
            resolution.song_candidate_rejection_reason_counts,
        )

    def test_song_and_game_wiki_title_are_role_separated(self) -> None:
        resolution = resolve_lyric_evidence(
            _identification(),
            _bundle(_evidence_item(
                title="Song Name | Game Wiki",
                snippet=_PHRASE,
            )),
        )

        self.assertTrue(resolution.canonical_song_title_verified)
        self.assertEqual("Song Name", resolution.canonical_song_title)
        self.assertEqual("Game", resolution.work_name)
        self.assertTrue(resolution.metadata_relation_verified)

    def test_official_game_page_is_not_a_song_title(self) -> None:
        resolution = resolve_lyric_evidence(
            _identification(),
            _bundle(_evidence_item(
                title="Game Name - Official Website",
                snippet=_PHRASE,
            )),
        )

        self.assertFalse(resolution.canonical_song_title_verified)
        self.assertIsNone(resolution.canonical_song_title)

    def test_unverified_work_page_is_retained_only_as_youtube_search_hint(self) -> None:
        resolution = resolve_lyric_evidence(
            _identification(),
            _bundle(_evidence_item(
                title="Example Work - Official Website",
                snippet=_PHRASE,
            )),
        )

        self.assertFalse(resolution.work_name_verified)
        self.assertIsNone(resolution.work_name)
        self.assertEqual(1, len(resolution.youtube_search_hints))
        hint = resolution.youtube_search_hints[0]
        self.assertEqual("Example Work", hint.name)
        self.assertEqual("title_work_page_relation", hint.source)
        self.assertEqual("game_name", hint.candidate_type)
        self.assertGreater(hint.confidence, 0)

    def test_unknown_exact_lyric_evidence_creates_search_only_provisional_work_hint(self) -> None:
        work_name = "Example Quest"
        resolution = resolve_lyric_evidence(
            _identification(),
            _bundle(
                _evidence_item(
                    title=f"Game: {work_name}",
                    snippet=_PHRASE,
                    rank=1,
                ),
                _evidence_item(
                    title=f"Featured in: {work_name}",
                    snippet=_PHRASE,
                    rank=2,
                ),
            ),
        )

        self.assertFalse(resolution.work_name_verified)
        self.assertIsNone(resolution.work_name)
        hints = tuple(
            hint for hint in resolution.youtube_search_hints
            if hint.candidate_type == "provisional_work_name"
        )
        self.assertEqual(1, len(hints))
        self.assertEqual(work_name, hints[0].name)
        self.assertEqual("provisional_exact_lyric_context", hints[0].source)
        self.assertLess(hints[0].confidence, 0.5)

    def test_repeated_unknown_exact_title_becomes_a_search_only_work_hint(self) -> None:
        work_name = "Example Quest"
        resolution = resolve_lyric_evidence(
            _identification(),
            _bundle(
                _evidence_item(title=work_name, snippet=_PHRASE, rank=1),
                _evidence_item(title=f"{work_name} | Community page", snippet=_PHRASE, rank=2),
            ),
        )

        self.assertFalse(resolution.work_name_verified)
        self.assertIsNone(resolution.work_name)
        self.assertIn(
            (work_name, "provisional_repeated_exact_lyric_title"),
            tuple((hint.name, hint.source) for hint in resolution.youtube_search_hints),
        )

    def test_no_verified_song_fails_closed(self) -> None:
        resolution = resolve_lyric_evidence(
            _identification(),
            _bundle(_evidence_item(
                title="Last Breath Collection",
                snippet="last words and breath",
            )),
        )

        self.assertFalse(resolution.canonical_song_title_verified)
        self.assertEqual(
            "\u9019\u53e5\u6b4c\u8a5e\u76ee\u524d\u67e5\u4e0d\u5230\u53ef\u9760\u7684\u51fa\u8655\u3002",
            format_lyric_answer(resolution),
        )

    def test_unverified_relation_cannot_add_a_work_sentence(self) -> None:
        resolved = resolve_lyric_evidence(
            _identification(),
            _bundle(_evidence_item(
                title="Example Song Lyrics | Genius",
                snippet=_PHRASE,
            )),
        )
        unverified = replace(
            resolved,
            work_name="Unverified Work",
            work_name_verified=False,
            metadata_relation_verified=False,
            metadata_relation_type=None,
        )

        answer = format_lyric_answer(unverified)
        self.assertIn("Example Song", answer)
        self.assertNotIn("Unverified Work", answer)


class LocalizedLyricMetadataLookupTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _result(
        *,
        result_id: str,
        title: str,
        snippet: str,
        rank: int,
        provider_name: str,
    ) -> SearchResultItem:
        return SearchResultItem(
            result_id,
            title,
            f"https://example.test/{result_id}",
            snippet,
            "example.test",
            None,
            datetime.now(timezone.utc),
            rank,
            "unknown",
            provider_name,
        )

    async def _lookup_with_primary_results(
        self,
        *,
        canonical_song: str,
        canonical_work: str,
        results: tuple[SearchResultItem, ...],
    ) -> tuple[str | None, str]:
        provider = FakeSearchProvider({
            f'"{canonical_song}" "{canonical_work}"': results,
        })
        settings = _settings()
        orchestrator = SearchOrchestrator(
            settings,
            SearchPolicyEngine(settings.policy),
            SearchPlanBuilder(settings.policy),
            provider=provider,
            is_fake_provider=True,
        )
        return await orchestrator.lookup_localized_lyric_work_name(
            canonical_work_name=canonical_work,
            canonical_song_title=canonical_song,
            preferred_locale="zh-TW",
            context=SearchExecutionContext(
                "request", 1, 2, 3, datetime.now(timezone.utc),
            ),
        )

    async def test_search_result_boilerplate_is_never_selected_as_localized_work(self) -> None:
        canonical_song = "Example Track"
        canonical_work = "Example EP"
        placeholders = (
            "\u6211\u5011\u76ee\u524d\u7121\u6cd5\u63d0\u4f9b\u6b64\u9801\u9762\u7684\u63cf\u8ff0",
            "No information is available for this page.",
        )

        for index, placeholder in enumerate(placeholders, start=1):
            with self.subTest(placeholder=index):
                localized, status = await self._lookup_with_primary_results(
                    canonical_song=canonical_song,
                    canonical_work=canonical_work,
                    results=(self._result(
                        result_id=f"placeholder-{index}",
                        title="\u67d0\u641c\u5c0b\u7d50\u679c",
                        snippet=placeholder,
                        rank=1,
                        provider_name="fake_search",
                    ),),
                )

                self.assertIsNone(localized)
                self.assertEqual("no_reliable_localized_work_name", status)

    async def test_verified_title_entity_is_selected_before_locale_ranking(self) -> None:
        canonical_song = "Example Track"
        canonical_work = "Example EP"
        localized_work = "\u7bc4\u4f8b EP"

        localized, status = await self._lookup_with_primary_results(
            canonical_song=canonical_song,
            canonical_work=canonical_work,
            results=(self._result(
                result_id="localized-title",
                title=f"{canonical_song} | {localized_work}",
                snippet=f"{canonical_song} is included on {canonical_work}.",
                rank=1,
                provider_name="fake_search",
            ),),
        )

        self.assertEqual(localized_work, localized)
        self.assertEqual("resolved", status)

    async def test_title_entity_outranks_a_snippet_metadata_candidate(self) -> None:
        canonical_song = "Example Track"
        canonical_work = "Example EP"
        title_entity = "\u512a\u5148 EP"
        snippet_entity = "\u5099\u7528 EP"

        localized, status = await self._lookup_with_primary_results(
            canonical_song=canonical_song,
            canonical_work=canonical_work,
            results=(
                self._result(
                    result_id="snippet-metadata",
                    title=canonical_song,
                    snippet=f"{canonical_song} Album: {snippet_entity}",
                    rank=1,
                    provider_name="fake_search",
                ),
                self._result(
                    result_id="title-entity",
                    title=f"{canonical_song} | {title_entity}",
                    snippet=f"{canonical_song} track listing",
                    rank=2,
                    provider_name="fake_search",
                ),
            ),
        )

        self.assertEqual(title_entity, localized)
        self.assertEqual("resolved", status)

    async def test_snippet_is_not_used_wholesale_when_only_a_bounded_relation_is_allowed(self) -> None:
        canonical_song = "Example Track"
        canonical_work = "Example EP"
        localized_work = "\u7bc4\u4f8b EP"
        snippet = (
            f"{canonical_song} \u6536\u9304\u65bc {localized_work} \u4e2d\uff0c"
            "\u6b61\u8fce\u67e5\u770b\u5b8c\u6574\u5f71\u7247\u8207\u66f4\u591a\u8aaa\u660e\u3002"
        )

        localized, status = await self._lookup_with_primary_results(
            canonical_song=canonical_song,
            canonical_work=canonical_work,
            results=(self._result(
                result_id="bounded-snippet",
                title=canonical_song,
                snippet=snippet,
                rank=1,
                provider_name="fake_search",
            ),),
        )

        self.assertEqual(localized_work, localized)
        self.assertNotEqual(snippet, localized)
        self.assertEqual("resolved", status)

    async def test_empty_brave_lookup_falls_back_to_serpapi_with_song_work_query(self) -> None:
        canonical_song = "Example Track"
        canonical_work = "앨범 EP"
        zh_hant_work = "範例 EP"
        zh_hans_work = "范例 EP"
        first_query = f'"{canonical_song}" "{canonical_work}"'
        secondary = FakeSearchProvider({
            first_query: (
                self._result(
                    result_id="hant-work",
                    title=f"{canonical_song} — {zh_hant_work}",
                    snippet=f"{canonical_song} track from {zh_hant_work}",
                    rank=1,
                    provider_name="serpapi_google",
                ),
                self._result(
                    result_id="hans-work",
                    title=f"{canonical_song} — {zh_hans_work}",
                    snippet=f"{canonical_song} track from {zh_hans_work}",
                    rank=2,
                    provider_name="serpapi_google",
                ),
            ),
        })
        secondary.provider_name = "serpapi_google"
        settings = replace(
            _settings(),
            lyrics_secondary_provider=LyricsSecondaryProviderSettings(
                enabled=True,
                provider="serpapi_google",
                max_queries=3,
                daily_user_limit=20,
                daily_global_limit=200,
            ),
        )
        primary = FakeSearchProvider()
        orchestrator = SearchOrchestrator(
            settings,
            SearchPolicyEngine(settings.policy),
            SearchPlanBuilder(settings.policy),
            provider=primary,
            lyrics_secondary_provider=secondary,
            is_fake_provider=True,
        )

        localized, status = await orchestrator.lookup_localized_lyric_work_name(
            canonical_work_name=canonical_work,
            canonical_song_title=canonical_song,
            preferred_locale="zh-TW",
            context=SearchExecutionContext(
                "request", 1, 2, 3, datetime.now(timezone.utc),
            ),
        )

        self.assertEqual(zh_hant_work, localized)
        self.assertEqual("resolved", status)
        self.assertEqual(3, len(primary.calls))
        self.assertGreaterEqual(len(secondary.calls), 1)
        self.assertTrue(any(
            canonical_song in query.text and canonical_work in query.text
            for query in primary.calls
        ))
        self.assertTrue(any(query.language == "zh-TW" for query in primary.calls))
        resolution = resolve_lyric_evidence(
            _identification(),
            _bundle(_evidence_item(
                title=f"{canonical_work} - {canonical_song} OST",
                snippet=_PHRASE,
            )),
        )
        localized_resolution = replace(
            resolution,
            status="probable",
            localized_work_name=localized,
        )
        self.assertEqual(canonical_song, localized_resolution.canonical_song_title)
        self.assertEqual(canonical_work, localized_resolution.work_name)
        self.assertEqual(
            f"這句歌詞應該出自《{canonical_song}》，收錄於《{zh_hant_work}》。",
            format_lyric_answer(localized_resolution),
        )

    async def test_cross_language_work_alias_requires_shared_song_and_release_evidence(self) -> None:
        canonical_song = "Example Track"
        canonical_work = "앨범 EP"
        provider = FakeSearchProvider({
            f'"{canonical_song}" "{canonical_work}"': (
                self._result(
                    result_id="unrelated-name",
                    title="範例 EP",
                    snippet="A release listing without a verified track relation.",
                    rank=1,
                    provider_name="fake_search",
                ),
            ),
        })
        settings = _settings()
        orchestrator = SearchOrchestrator(
            settings,
            SearchPolicyEngine(settings.policy),
            SearchPlanBuilder(settings.policy),
            provider=provider,
            is_fake_provider=True,
        )

        localized, status = await orchestrator.lookup_localized_lyric_work_name(
            canonical_work_name=canonical_work,
            canonical_song_title=canonical_song,
            context=SearchExecutionContext(
                "request", 1, 2, 3, datetime.now(timezone.utc),
            ),
        )

        self.assertIsNone(localized)
        self.assertEqual("no_reliable_localized_work_name", status)

    async def test_verified_primary_localized_work_candidate_skips_secondary_provider(self) -> None:
        canonical_song = "Example Track"
        canonical_work = "앨범 EP"
        primary = FakeSearchProvider({
            f'"{canonical_song}" "{canonical_work}"': (
                self._result(
                    result_id="primary-work",
                    title=f"{canonical_song} — 範例 EP",
                    snippet=f"{canonical_song} track from 範例 EP",
                    rank=1,
                    provider_name="fake_search",
                ),
            ),
        })
        secondary = FakeSearchProvider()
        secondary.provider_name = "serpapi_google"
        settings = replace(
            _settings(),
            lyrics_secondary_provider=LyricsSecondaryProviderSettings(enabled=True),
        )
        orchestrator = SearchOrchestrator(
            settings,
            SearchPolicyEngine(settings.policy),
            SearchPlanBuilder(settings.policy),
            provider=primary,
            lyrics_secondary_provider=secondary,
            is_fake_provider=True,
        )

        localized, status = await orchestrator.lookup_localized_lyric_work_name(
            canonical_work_name=canonical_work,
            canonical_song_title=canonical_song,
            context=SearchExecutionContext(
                "request", 1, 2, 3, datetime.now(timezone.utc),
            ),
        )

        self.assertEqual("範例 EP", localized)
        self.assertEqual("resolved", status)
        self.assertEqual([], secondary.calls)

    async def test_song_and_work_use_independent_localized_alias_lookups(self) -> None:
        settings = _settings()
        wrong_song_result = SearchResultItem(
            "wrong-song-localization",
            f"{_SONG} | \u300a{_LOCALIZED_WORK}\u300b Wiki",
            "https://example.test/song-work-wiki",
            "",
            "example.test",
            None,
            datetime.now(timezone.utc),
            1,
            "news",
            "fake_search",
        )
        localized_work_result = SearchResultItem(
            "work-localization",
            f"{_WORK}\uff08{_LOCALIZED_WORK}\uff09",
            "https://example.test/work-name",
            "",
            "example.test",
            None,
            datetime.now(timezone.utc),
            1,
            "news",
            "fake_search",
        )
        provider = FakeSearchProvider({
            f'"{_SONG}" \u4e2d\u6587\u6b4c\u540d': (wrong_song_result,),
            f'"{_WORK}" \u4e2d\u6587\u540d\u7a31': (localized_work_result,),
        })
        orchestrator = SearchOrchestrator(
            settings,
            SearchPolicyEngine(settings.policy),
            SearchPlanBuilder(settings.policy),
            provider=provider,
            is_fake_provider=True,
            result_normalizer=SearchResultNormalizer(
                settings.execution,
                settings.source_preferences,
                max_total_results=20,
            ),
            bundle_builder=EvidenceBundleBuilder(settings.execution),
        )
        context = SearchExecutionContext(
            "request", 1, 2, 3, datetime.now(timezone.utc),
        )

        localized_song, song_status = await orchestrator.lookup_localized_lyric_title(
            canonical_title=_SONG,
            context=context,
        )
        localized_work, work_status = await orchestrator.lookup_localized_lyric_work_name(
            canonical_work_name=_WORK,
            context=context,
        )

        self.assertIsNone(localized_song)
        self.assertEqual("no_reliable_localized_title", song_status)
        self.assertEqual(_LOCALIZED_WORK, localized_work)
        self.assertEqual("resolved", work_status)
        self.assertIsNone(_localized_alias_for_canonical(
            wrong_song_result.title,
            wrong_song_result.snippet,
            _SONG,
            entity_kind="song",
        ))
        self.assertEqual(_LOCALIZED_WORK, _localized_alias_for_canonical(
            localized_work_result.title,
            localized_work_result.snippet,
            _WORK,
            entity_kind="work",
        ))


if __name__ == "__main__":
    unittest.main()
