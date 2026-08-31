"""Offline regression tests for the bounded YouTube lyric metadata fallback."""

from __future__ import annotations

import unittest
from dataclasses import replace
from datetime import datetime, timezone

from services.config_loader import LyricsYouTubeDescriptionFallbackSettings
from services.search.lyric_evidence import (
    LyricMetadataHint,
    format_lyric_answer,
    resolve_lyric_evidence,
)
from services.search.lyric_identification import detect_lyric_identification
from services.search.lyrics_youtube_fallback import (
    LyricsYouTubeDescriptionFallback,
    _extract_video_metadata,
)
from services.search.models import (
    EvidenceLevel, SearchExecutionContext,
    SearchEvidenceBundle,
    SearchEvidenceItem,
    SourceType,
)
from services.search.youtube_lyrics_provider import (
    YouTubeLyricsProviderError,
    YouTubeVideoCandidate,
    YouTubeVideoMetadata,
)
from services.usage.models import SearchQuotaReservation


_PHRASE = "are the words spoken on their last breaths"
_SONG = "Guided by Echoes"
_WORK = "Arknights: Endfield"


class _Provider:
    available = True

    def __init__(
        self,
        videos: tuple[YouTubeVideoMetadata, ...],
        *,
        candidates: tuple[YouTubeVideoCandidate, ...] = (),
        candidates_by_query: dict[str, tuple[YouTubeVideoCandidate, ...]] | None = None,
    ) -> None:
        self._videos = videos
        self._candidates = candidates
        self._candidates_by_query = candidates_by_query or {}
        self.search_calls: list[str] = []
        self.metadata_calls: list[tuple[str, ...]] = []

    async def search_videos(self, query: str, **kwargs: object) -> tuple[YouTubeVideoCandidate, ...]:
        del kwargs
        self.search_calls.append(query)
        return self._candidates_by_query.get(query, self._candidates)

    async def get_video_metadata(self, video_ids: tuple[str, ...] | list[str]) -> tuple[YouTubeVideoMetadata, ...]:
        self.metadata_calls.append(tuple(video_ids))
        requested = set(video_ids)
        return tuple(video for video in self._videos if video.video_id in requested)


class _QuotaProvider:
    available = True

    async def search_videos(self, query: str, **kwargs: object):
        del query, kwargs
        raise YouTubeLyricsProviderError("quota_exceeded")

    async def get_video_metadata(self, video_ids: tuple[str, ...] | list[str]):
        del video_ids
        raise YouTubeLyricsProviderError("quota_exceeded")


class _UsageAccountingSpy:
    def __init__(self) -> None:
        self.successes: list[dict[str, object]] = []
        self.failures: list[dict[str, object]] = []

    async def record_external_result(self, **kwargs: object) -> bool:
        self.successes.append(kwargs)
        return True

    async def record_external_failure(self, **kwargs: object) -> bool:
        self.failures.append(kwargs)
        return True


def _settings(*, max_total_search_queries: int = 8) -> LyricsYouTubeDescriptionFallbackSettings:
    return LyricsYouTubeDescriptionFallbackSettings(
        enabled=True,
        max_search_queries=5,
        max_candidate_videos=20,
        max_official_channel_videos=50,
        timeout_seconds=10.0,
        cache_ttl_minutes=1_440,
        max_total_search_queries=max_total_search_queries,
    )


def _identification():
    value = detect_lyric_identification(f'lyrics "{_PHRASE}"')
    assert value is not None
    return value


def _reservation(context: SearchExecutionContext) -> SearchQuotaReservation:
    return SearchQuotaReservation(
        reservation_id=f"hold-{context.request_id}",
        parent_request_id=context.request_id,
        created_at_utc=context.started_at_utc,
        expires_at_utc=context.started_at_utc.replace(year=context.started_at_utc.year + 1),
        local_usage_date=context.started_at_utc.date(),
        guild_id=context.guild_id,
        user_id=context.user_id,
    )


def _bundle(*, youtube_url: str | None = None) -> SearchEvidenceBundle:
    url = youtube_url or "https://official.example.test/endfield"
    return SearchEvidenceBundle(
        query_summary="bounded-lyric-fixture",
        evidence_level=EvidenceLevel.MODERATE,
        items=(SearchEvidenceItem(
            citation_id=1,
            title=f"{_WORK} - Official Website",
            source_domain="official.example.test",
            url=url,
            snippet=_PHRASE,
            published_at=None,
            rank=1,
            source_type=SourceType.OFFICIAL,
            originating_query_index=1,
        ),),
        generated_at_utc=datetime.now(timezone.utc),
        searched_freshness=(),
        limitations=(),
    )


def _bundle_with_external_song_support() -> SearchEvidenceBundle:
    return SearchEvidenceBundle(
        query_summary="bounded-lyric-external-support-fixture",
        evidence_level=EvidenceLevel.MODERATE,
        items=(
            SearchEvidenceItem(
                citation_id=1,
                title=f"{_SONG} | {_WORK} OST",
                source_domain="metadata.example.test",
                url="https://metadata.example.test/track",
                snippet=_PHRASE,
                published_at=None,
                rank=1,
                source_type=SourceType.PRIMARY,
                originating_query_index=1,
            ),
        ),
        generated_at_utc=datetime.now(timezone.utc),
        searched_freshness=(),
        limitations=(),
    )


def _video(
    *,
    title: str = f"{_SONG} | {_WORK} OST",
    description: str = _PHRASE,
    video_id: str = "video-identifier-01",
    channel_id: str = "official-channel",
    official: bool = True,
) -> YouTubeVideoMetadata:
    return YouTubeVideoMetadata(
        video_id=video_id,
        title=title,
        description=description,
        channel_id=channel_id,
        channel_title="Channel",
        published_at="2026-01-01T00:00:00Z",
        tags=(),
        default_language="en",
        official_channel=official,
    )


class LyricsYouTubeDescriptionFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_external_youtube_operations_are_accounted_without_video_identifiers(self) -> None:
        provider = _Provider(
            (_video(),),
            candidates=(YouTubeVideoCandidate(
                "video-identifier-01", "official-channel", "Channel", _SONG, True,
            ),),
        )
        accounting = _UsageAccountingSpy()
        fallback = LyricsYouTubeDescriptionFallback(
            _settings(), provider, accounting,  # type: ignore[arg-type]
        )
        context = SearchExecutionContext(
            "youtube-accounting-parent", 10, 20, 30, datetime.now(timezone.utc)
        )
        outcome = await fallback.resolve(
            identification=_identification(), resolution=resolve_lyric_evidence(
                _identification(), _bundle(),
            ), bundle=_bundle(), context=context,
            search_quota_reservation=_reservation(context),
        )

        self.assertEqual(
            ["youtube_search", "youtube_video_metadata"],
            [item["operation_type"] for item in accounting.successes],
        )
        self.assertTrue(all(
            item["provider_name"] == "youtube_data_api"
            and item["context"] is context
            and "video_id" not in item
            for item in accounting.successes
        ))
        self.assertTrue(outcome.external_call_attempted)

    async def test_youtube_provider_failure_writes_a_content_free_failure_event(self) -> None:
        accounting = _UsageAccountingSpy()
        fallback = LyricsYouTubeDescriptionFallback(
            _settings(), _QuotaProvider(), accounting,  # type: ignore[arg-type]
        )
        context = SearchExecutionContext(
            "youtube-failure-parent", 10, 20, 30, datetime.now(timezone.utc)
        )
        outcome = await fallback.resolve(
            identification=_identification(), resolution=resolve_lyric_evidence(
                _identification(), _bundle(),
            ), bundle=_bundle(), context=context,
            search_quota_reservation=_reservation(context),
        )
        self.assertEqual("quota_exceeded", outcome.error_category)
        self.assertEqual(1, len(accounting.failures))
        event = accounting.failures[0]
        self.assertEqual("youtube_data_api", event["provider_name"])
        self.assertEqual("youtube_search", event["operation_type"])
        self.assertNotIn("query", event)
        self.assertNotIn("video_id", event)

    async def test_injected_youtube_accounting_requires_context_and_parent_hold_together(self) -> None:
        context = SearchExecutionContext(
            "youtube-contract-parent", 10, 20, 30, datetime.now(timezone.utc)
        )
        fallback = LyricsYouTubeDescriptionFallback(
            _settings(), _Provider((_video(),)), _UsageAccountingSpy(),  # type: ignore[arg-type]
        )
        base = resolve_lyric_evidence(_identification(), _bundle())
        with self.assertRaisesRegex(ValueError, "context and search reservation together"):
            await fallback.resolve(
                identification=_identification(), resolution=base, bundle=_bundle(),
                context=context,
            )
        with self.assertRaisesRegex(ValueError, "context and search reservation together"):
            await fallback.resolve(
                identification=_identification(), resolution=base, bundle=_bundle(),
                search_quota_reservation=_reservation(context),
            )
        other = SearchExecutionContext(
            "youtube-other-parent", 10, 20, 30, context.started_at_utc,
        )
        with self.assertRaisesRegex(ValueError, "parent search reservation"):
            await fallback.resolve(
                identification=_identification(), resolution=base, bundle=_bundle(),
                context=other, search_quota_reservation=_reservation(context),
            )

    async def test_unavailable_fallback_still_rejects_partial_accounting_wiring(self) -> None:
        context = SearchExecutionContext(
            "youtube-unavailable-contract", 10, 20, 30, datetime.now(timezone.utc)
        )
        fallback = LyricsYouTubeDescriptionFallback(
            _settings(), None, _UsageAccountingSpy(),  # type: ignore[arg-type]
        )

        with self.assertRaisesRegex(ValueError, "context and search reservation together"):
            await fallback.resolve(
                identification=_identification(),
                resolution=resolve_lyric_evidence(_identification(), _bundle()),
                bundle=_bundle(),
                context=context,
            )

    async def test_exact_description_and_explicit_title_resolve_song_and_work(self) -> None:
        provider = _Provider(
            (_video(),),
            candidates=(YouTubeVideoCandidate("video-identifier-01", "official-channel", "Channel", _SONG, True),),
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]
        base = resolve_lyric_evidence(_identification(), _bundle())

        outcome = await fallback.resolve(
            identification=_identification(), resolution=base, bundle=_bundle(),
        )

        self.assertTrue(outcome.invoked)
        self.assertEqual(1, outcome.exact_description_match_count)
        self.assertTrue(outcome.resolution.canonical_song_title_verified)
        self.assertEqual(_SONG, outcome.resolution.canonical_song_title)
        self.assertEqual(_WORK, outcome.resolution.work_name)
        self.assertTrue(outcome.resolution.metadata_relation_verified)
        self.assertEqual(1, outcome.search_pass_count)
        self.assertFalse(outcome.second_pass_triggered)
        self.assertEqual(
            f"這句歌詞出自《{_SONG}》，收錄於《{_WORK}》。",
            format_lyric_answer(outcome.resolution),
        )

    async def test_ep_collection_label_is_not_presented_as_the_song_title(self) -> None:
        work_title = "Example Collection EP"
        song_title = "Hidden Signal"
        video = _video(
            title=f"{work_title} - {song_title} OST",
            description=_PHRASE,
            video_id="ep-role-normalization",
        )
        provider = _Provider(
            (video,),
            candidates=(
                YouTubeVideoCandidate(video.video_id, video.channel_id, None, video.title),
            ),
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]
        base = resolve_lyric_evidence(_identification(), _bundle())

        outcome = await fallback.resolve(
            identification=_identification(), resolution=base, bundle=_bundle(),
        )

        self.assertEqual(song_title, outcome.resolution.canonical_song_title)
        self.assertEqual(work_title, outcome.resolution.work_name)
        self.assertEqual(
            f"這句歌詞出自《{song_title}》，收錄於《{work_title}》。",
            format_lyric_answer(outcome.resolution),
        )

    async def test_description_without_song_metadata_does_not_guess_title(self) -> None:
        provider = _Provider(
            (_video(title="Official Audio", description=_PHRASE),),
            candidates=(YouTubeVideoCandidate("video-identifier-01", None, None, None),),
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]
        base = resolve_lyric_evidence(_identification(), _bundle())

        outcome = await fallback.resolve(
            identification=_identification(), resolution=base, bundle=_bundle(),
        )

        self.assertFalse(outcome.resolution.canonical_song_title_verified)
        self.assertEqual("這句歌詞目前查不到可靠的出處。", format_lyric_answer(outcome.resolution))

    async def test_title_without_lyric_description_is_rejected(self) -> None:
        provider = _Provider(
            (_video(description="Official music information only"),),
            candidates=(YouTubeVideoCandidate("video-identifier-01", None, None, _SONG),),
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]
        base = resolve_lyric_evidence(_identification(), _bundle())

        outcome = await fallback.resolve(
            identification=_identification(), resolution=base, bundle=_bundle(),
        )

        self.assertFalse(outcome.resolution.canonical_song_title_verified)

    async def test_existing_youtube_result_uses_videos_list_without_search_list(self) -> None:
        video_id = "existing-video-123"
        provider = _Provider((_video(video_id=video_id),))
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]
        bundle = _bundle(youtube_url=f"https://www.youtube.com/watch?v={video_id}")
        base = resolve_lyric_evidence(_identification(), bundle)

        outcome = await fallback.resolve(
            identification=_identification(), resolution=base, bundle=bundle,
        )

        self.assertEqual(1, outcome.candidate_from_existing_results_count)
        self.assertEqual([], provider.search_calls)
        self.assertEqual([(video_id,)], provider.metadata_calls)

    async def test_non_official_exact_requires_independent_channel_confirmation(self) -> None:
        first = _video(video_id="unofficial-video-1", channel_id="one", official=False)
        second = _video(video_id="unofficial-video-2", channel_id="two", official=False)
        provider = _Provider(
            (first, second),
            candidates=(
                YouTubeVideoCandidate(first.video_id, first.channel_id, None, _SONG),
                YouTubeVideoCandidate(second.video_id, second.channel_id, None, _SONG),
            ),
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]
        base = resolve_lyric_evidence(_identification(), _bundle())

        outcome = await fallback.resolve(
            identification=_identification(), resolution=base, bundle=_bundle(),
        )

        self.assertEqual("probable", outcome.resolution.status)
        self.assertTrue(outcome.resolution.canonical_song_title_verified)

    async def test_non_official_exact_video_and_external_metadata_can_verify_song(self) -> None:
        video = _video(channel_id="unofficial-channel", official=False)
        provider = _Provider(
            (video,),
            candidates=(
                YouTubeVideoCandidate(
                    video.video_id,
                    video.channel_id,
                    None,
                    _SONG,
                ),
            ),
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]
        bundle = _bundle_with_external_song_support()

        outcome = await fallback.resolve(
            identification=_identification(),
            resolution=resolve_lyric_evidence(_identification(), bundle),
            bundle=bundle,
        )

        self.assertEqual("probable", outcome.resolution.status)
        self.assertTrue(outcome.resolution.canonical_song_title_verified)
        self.assertTrue(outcome.resolution.metadata_relation_verified)
        self.assertEqual(_SONG, outcome.resolution.canonical_song_title)

    async def test_exact_lyric_with_work_only_title_does_not_use_work_as_song(self) -> None:
        video = _video(
            title=f"{_WORK} OST",
            description=_PHRASE,
            official=False,
        )
        provider = _Provider(
            (video,),
            candidates=(YouTubeVideoCandidate(video.video_id, video.channel_id, None, video.title),),
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]

        outcome = await fallback.resolve(
            identification=_identification(), resolution=resolve_lyric_evidence(_identification(), _bundle()), bundle=_bundle(),
        )

        self.assertFalse(outcome.resolution.canonical_song_title_verified)
        self.assertGreaterEqual(
            outcome.metadata_diagnostics.song_title_missing_from_video_title,
            1,
        )

    async def test_title_without_description_lyric_is_not_accepted(self) -> None:
        video = _video(description="Official soundtrack metadata only")
        provider = _Provider(
            (video,),
            candidates=(YouTubeVideoCandidate(video.video_id, video.channel_id, None, _SONG),),
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]

        outcome = await fallback.resolve(
            identification=_identification(), resolution=resolve_lyric_evidence(_identification(), _bundle()), bundle=_bundle(),
        )

        self.assertFalse(outcome.resolution.canonical_song_title_verified)
        self.assertEqual(0, outcome.exact_description_match_count)

    async def test_conflicting_non_official_song_titles_remain_unverified(self) -> None:
        first = _video(
            title=f"{_SONG} | {_WORK} OST",
            video_id="unofficial-conflict-one",
            channel_id="one",
            official=False,
        )
        second = _video(
            title=f"Another Track | {_WORK} OST",
            video_id="unofficial-conflict-two",
            channel_id="two",
            official=False,
        )
        provider = _Provider(
            (first, second),
            candidates=(
                YouTubeVideoCandidate(first.video_id, first.channel_id, None, _SONG),
                YouTubeVideoCandidate(second.video_id, second.channel_id, None, "Another Track"),
            ),
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]

        outcome = await fallback.resolve(
            identification=_identification(), resolution=resolve_lyric_evidence(_identification(), _bundle()), bundle=_bundle(),
        )

        self.assertFalse(outcome.resolution.canonical_song_title_verified)

    async def test_owner_trace_diagnostics_are_bounded_and_contain_no_full_description(self) -> None:
        first = _video(video_id="trace-one", channel_id="one", official=False)
        second = _video(video_id="trace-two", channel_id="two", official=False)
        provider = _Provider(
            (first, second),
            candidates=(
                YouTubeVideoCandidate(first.video_id, first.channel_id, None, _SONG),
                YouTubeVideoCandidate(second.video_id, second.channel_id, None, _SONG),
            ),
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]

        outcome = await fallback.resolve(
            identification=_identification(), resolution=resolve_lyric_evidence(_identification(), _bundle()), bundle=_bundle(),
        )

        diagnostics = outcome.metadata_diagnostics
        self.assertLessEqual(len(diagnostics.trace_exact_match_candidates), 2)
        self.assertGreater(diagnostics.video_title_segment_count, 0)
        self.assertIn("parsed_title_segments", diagnostics.trace_exact_match_candidates[0])
        self.assertLessEqual(
            len(str(diagnostics.trace_exact_match_candidates[0]["matched_description_excerpt"])),
            320,
        )

    async def test_successful_normal_song_resolution_never_needs_youtube(self) -> None:
        provider = _Provider(())
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]
        base = resolve_lyric_evidence(
            _identification(),
            SearchEvidenceBundle(
                query_summary="resolved",
                evidence_level=EvidenceLevel.MODERATE,
                items=(SearchEvidenceItem(
                    citation_id=1,
                    title=f"{_SONG} | {_WORK} OST",
                    source_domain="music.example.test",
                    url="https://music.example.test/song",
                    snippet=_PHRASE,
                    published_at=None,
                    rank=1,
                    source_type=SourceType.PRIMARY,
                    originating_query_index=1,
                ),),
                generated_at_utc=datetime.now(timezone.utc),
                searched_freshness=(), limitations=(),
            ),
        )
        self.assertFalse(
            fallback.should_run(resolution=base)
        )

    async def test_exact_unresolved_song_title_triggers_without_secondary_provider_completion(
        self,
    ) -> None:
        provider = _Provider(())
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]
        base = resolve_lyric_evidence(_identification(), _bundle())

        self.assertEqual("exact_phrase", base.lyric_match_type)
        self.assertFalse(base.canonical_song_title_verified)
        self.assertTrue(fallback.should_run(resolution=base))

    async def test_ordered_near_exact_unresolved_song_title_triggers(self) -> None:
        provider = _Provider(())
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]
        base = resolve_lyric_evidence(_identification(), _bundle())
        near_resolution = replace(base, lyric_match_type="ordered_near_exact")

        self.assertTrue(fallback.should_run(resolution=near_resolution))

    async def test_youtube_quota_error_keeps_the_safe_primary_resolution(self) -> None:
        fallback = LyricsYouTubeDescriptionFallback(_settings(), _QuotaProvider())  # type: ignore[arg-type]
        base = resolve_lyric_evidence(_identification(), _bundle())

        outcome = await fallback.resolve(
            identification=_identification(), resolution=base, bundle=_bundle(),
        )

        self.assertTrue(outcome.invoked)
        self.assertEqual("quota_exceeded", outcome.error_category)
        self.assertIs(outcome.resolution, base)

    async def test_work_hint_query_finds_exact_lyric_video_after_plain_queries_fail(self) -> None:
        first_pass_video = _video(
            title="Official Audio",
            description=f"Game: {_WORK}\n{_PHRASE}",
            video_id="first-pass-incomplete-video",
            channel_id="first-pass-channel",
            official=False,
        )
        video = _video(
            title=f"{_WORK} - {_SONG}",
            video_id="contextual-video-01",
            channel_id="community-channel",
            official=False,
        )
        contextual_query = f'{_WORK} "{_PHRASE}"'
        provider = _Provider(
            (first_pass_video, video),
            candidates_by_query={
                f'"{_PHRASE}"': (
                    YouTubeVideoCandidate(
                        first_pass_video.video_id,
                        first_pass_video.channel_id,
                        None,
                        first_pass_video.title,
                    ),
                ),
                contextual_query: (
                    YouTubeVideoCandidate(
                        video.video_id,
                        video.channel_id,
                        None,
                        video.title,
                    ),
                ),
            },
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]
        base = resolve_lyric_evidence(_identification(), _bundle())

        outcome = await fallback.resolve(
            identification=_identification(), resolution=base, bundle=_bundle(),
        )

        self.assertEqual(
            [
                f'"{_PHRASE}"',
                f'"{_PHRASE}" lyrics',
                contextual_query,
            ],
            provider.search_calls,
        )
        self.assertIn("work_hint_exact_phrase", outcome.search_query_strategy)
        self.assertEqual(1, outcome.work_hint_used_count)
        self.assertTrue(outcome.second_pass_triggered)
        self.assertEqual("second_pass", outcome.selected_search_stage)
        self.assertTrue(outcome.resolution.canonical_song_title_verified)
        self.assertTrue(outcome.resolution.metadata_relation_verified)
        self.assertEqual(_SONG, outcome.resolution.canonical_song_title)
        self.assertEqual(_WORK, outcome.resolution.work_name)
        self.assertEqual("high", outcome.identity_confidence)
        self.assertEqual("low", outcome.source_authority_confidence)

    async def test_first_pass_metadata_work_hint_drives_second_pass_and_deduplicates_ids(
        self,
    ) -> None:
        """A first-pass work clue is search-only, then enables one context pass."""
        work_name = "Example Quest"
        song_title = "Hidden Signal"
        first = _video(
            title="Official Audio",
            description=f"Game: {work_name}\n{_PHRASE}",
            video_id="first-pass-search-only",
            channel_id="first-pass-channel",
            official=False,
        )
        second = _video(
            title=f"{work_name} - {song_title} (Official Audio)",
            description=f"Game: {work_name}\n{_PHRASE}",
            video_id="second-pass-complete",
            channel_id="small-community-channel",
            official=False,
        )
        exact_query = f'"{_PHRASE}"'
        contextual_query = f'{work_name} "{_PHRASE}"'
        provider = _Provider(
            (first, second),
            candidates_by_query={
                exact_query: (
                    YouTubeVideoCandidate(first.video_id, first.channel_id, None, first.title),
                ),
                # The old video intentionally reappears in the contextual
                # result.  Only the newly discovered ID may be fetched.
                contextual_query: (
                    YouTubeVideoCandidate(first.video_id, first.channel_id, None, first.title),
                    YouTubeVideoCandidate(second.video_id, second.channel_id, None, second.title),
                ),
            },
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]
        base = replace(
            resolve_lyric_evidence(_identification(), _bundle()),
            work_name=None,
            work_name_verified=False,
            youtube_search_hints=(),
        )

        outcome = await fallback.resolve(
            identification=_identification(), resolution=base, bundle=None,
        )

        self.assertTrue(outcome.second_pass_triggered)
        self.assertEqual("first_pass_unresolved_with_work_hint", outcome.second_pass_trigger_reason)
        self.assertEqual(1, outcome.first_pass_work_candidate_count)
        self.assertEqual(1, outcome.second_pass_work_hint_used_count)
        self.assertEqual("second_pass", outcome.selected_search_stage)
        self.assertTrue(outcome.resolution.canonical_song_title_verified)
        self.assertTrue(outcome.resolution.metadata_relation_verified)
        self.assertEqual(song_title, outcome.resolution.canonical_song_title)
        self.assertEqual(work_name, outcome.resolution.work_name)
        self.assertEqual(
            [(first.video_id,), (second.video_id,)],
            provider.metadata_calls,
        )
        self.assertEqual(2, outcome.candidate_video_count)

    async def test_second_pass_query_hint_alone_does_not_verify_relation(self) -> None:
        work_name = "Example Quest"
        first = _video(
            title="Official Audio",
            description=f"Game: {work_name}\n{_PHRASE}",
            video_id="first-pass-wrong-context",
            channel_id="first-pass-channel",
            official=False,
        )
        second = _video(
            title="Hidden Theme (Official Audio)",
            description=_PHRASE,
            video_id="second-pass-query-only",
            channel_id="second-pass-channel",
            official=False,
        )
        provider = _Provider(
            (first, second),
            candidates_by_query={
                f'"{_PHRASE}"': (
                    YouTubeVideoCandidate(first.video_id, first.channel_id, None, first.title),
                ),
                f'{work_name} "{_PHRASE}"': (
                    YouTubeVideoCandidate(second.video_id, second.channel_id, None, second.title),
                ),
            },
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]
        base = replace(
            resolve_lyric_evidence(_identification(), _bundle()),
            work_name=None,
            work_name_verified=False,
            youtube_search_hints=(),
        )

        outcome = await fallback.resolve(
            identification=_identification(), resolution=base, bundle=None,
        )

        self.assertTrue(outcome.second_pass_triggered)
        self.assertFalse(outcome.resolution.metadata_relation_verified)
        self.assertFalse(outcome.resolution.canonical_song_title_verified)
        self.assertIsNone(outcome.selected_search_stage)

    async def test_second_pass_is_bounded_by_total_query_limit(self) -> None:
        work_name = "Example Quest"
        first = _video(
            title="Official Audio",
            description=f"Game: {work_name}\n{_PHRASE}",
            video_id="bounded-first-pass",
            channel_id="first-pass-channel",
            official=False,
        )
        provider = _Provider(
            (first,),
            candidates_by_query={
                f'"{_PHRASE}"': (
                    YouTubeVideoCandidate(first.video_id, first.channel_id, None, first.title),
                ),
            },
        )
        fallback = LyricsYouTubeDescriptionFallback(
            _settings(max_total_search_queries=3),
            provider,  # type: ignore[arg-type]
        )
        base = replace(
            resolve_lyric_evidence(_identification(), _bundle()),
            work_name=None,
            work_name_verified=False,
            youtube_search_hints=(),
        )

        outcome = await fallback.resolve(
            identification=_identification(), resolution=base, bundle=None,
        )

        self.assertTrue(outcome.second_pass_triggered)
        self.assertLessEqual(len(provider.search_calls), 3)
        self.assertEqual(1, outcome.second_pass_query_count)
        self.assertEqual(1, outcome.second_pass_work_hint_used_count)

    async def test_provisional_work_hint_from_unknown_exact_evidence_reaches_youtube_query(self) -> None:
        work_name = "Example Quest"
        song_title = "Hidden Signal"
        bundle = SearchEvidenceBundle(
            query_summary="unknown-role-work-hint",
            evidence_level=EvidenceLevel.MODERATE,
            items=(
                SearchEvidenceItem(
                    citation_id=1,
                    title=f"Game: {work_name}",
                    source_domain="one.example.test",
                    url="https://one.example.test/lyrics",
                    snippet=_PHRASE,
                    published_at=None,
                    rank=1,
                    source_type=SourceType.NEWS,
                    originating_query_index=1,
                ),
                SearchEvidenceItem(
                    citation_id=2,
                    title=f"Featured in: {work_name}",
                    source_domain="two.example.test",
                    url="https://two.example.test/lyrics",
                    snippet=_PHRASE,
                    published_at=None,
                    rank=2,
                    source_type=SourceType.NEWS,
                    originating_query_index=1,
                ),
            ),
            generated_at_utc=datetime.now(timezone.utc),
            searched_freshness=(),
            limitations=(),
        )
        video = _video(
            title=f"{work_name} - {song_title} (Official Audio)",
            description=f"Game: {work_name}\n{_PHRASE}",
            video_id="provisional-work-video",
            channel_id="community-channel",
            official=False,
        )
        contextual_query = f'{work_name} "{_PHRASE}"'
        first_pass_video = _video(
            title="Official Audio",
            description=f"Game: {work_name}\n{_PHRASE}",
            video_id="provisional-first-pass-video",
            channel_id="first-pass-channel",
            official=False,
        )
        provider = _Provider(
            (first_pass_video, video),
            candidates_by_query={
                f'"{_PHRASE}"': (
                    YouTubeVideoCandidate(
                        first_pass_video.video_id,
                        first_pass_video.channel_id,
                        None,
                        first_pass_video.title,
                    ),
                ),
                contextual_query: (
                    YouTubeVideoCandidate(
                        video.video_id,
                        video.channel_id,
                        None,
                        video.title,
                    ),
                ),
            },
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]
        base = resolve_lyric_evidence(_identification(), bundle)

        self.assertFalse(base.work_name_verified)
        self.assertIsNone(base.work_name)
        self.assertTrue(base.youtube_search_hints)
        outcome = await fallback.resolve(
            identification=_identification(), resolution=base, bundle=bundle,
        )

        self.assertIn(contextual_query, provider.search_calls)
        self.assertIn("work_hint_exact_phrase", outcome.search_query_strategy)
        self.assertGreaterEqual(outcome.work_hint_candidate_count, 1)
        self.assertGreaterEqual(outcome.work_hint_used_count, 1)
        self.assertTrue(outcome.resolution.canonical_song_title_verified)
        self.assertTrue(outcome.resolution.metadata_relation_verified)
        self.assertEqual(song_title, outcome.resolution.canonical_song_title)
        self.assertEqual(work_name, outcome.resolution.work_name)
        self.assertFalse(
            outcome.metadata_diagnostics.candidate_view_count_available
        )
        self.assertEqual("low", outcome.source_authority_confidence)
        self.assertEqual("second_pass", outcome.selected_search_stage)

    async def test_work_hint_query_alone_cannot_verify_song_work_relation(self) -> None:
        work_name = "Example Quest"
        song_title = "Hidden Theme"
        base = replace(
            resolve_lyric_evidence(_identification(), _bundle()),
            work_name=None,
            work_name_verified=False,
            youtube_search_hints=(
                LyricMetadataHint(
                    work_name,
                    "provisional_exact_lyric_context",
                    0.4,
                    "provisional_work_name",
                ),
            ),
        )
        video = _video(
            title=f"{song_title} (Official Audio)",
            description=_PHRASE,
            video_id="query-only-work-hint",
            channel_id="community-channel",
            official=False,
        )
        contextual_query = f'{work_name} "{_PHRASE}"'
        first_pass_video = _video(
            title="Official Audio",
            description=f"Game: {work_name}\n{_PHRASE}",
            video_id="query-only-first-pass",
            channel_id="first-pass-channel",
            official=False,
        )
        provider = _Provider(
            (first_pass_video, video),
            candidates_by_query={
                f'"{_PHRASE}"': (
                    YouTubeVideoCandidate(
                        first_pass_video.video_id,
                        first_pass_video.channel_id,
                        None,
                        first_pass_video.title,
                    ),
                ),
                contextual_query: (
                    YouTubeVideoCandidate(video.video_id, video.channel_id, None, video.title),
                ),
            },
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]

        outcome = await fallback.resolve(
            identification=_identification(), resolution=base, bundle=None,
        )

        self.assertIn(contextual_query, provider.search_calls)
        self.assertFalse(outcome.resolution.canonical_song_title_verified)
        self.assertFalse(outcome.metadata_relation_verified)

    async def test_partial_wrong_work_does_not_beat_exact_matching_work_context(self) -> None:
        first_pass_video = _video(
            title="Official Audio",
            description=f"Game: {_WORK}\n{_PHRASE}",
            video_id="partial-first-pass",
            channel_id="first-pass-channel",
            official=False,
        )
        correct = _video(
            title=f"{_WORK} - {_SONG}",
            video_id="exact-matching-work",
            channel_id="small-channel",
            official=False,
        )
        contextual_query = f'{_WORK} "{_PHRASE}"'
        provider = _Provider(
            (first_pass_video, correct),
            candidates_by_query={
                f'"{_PHRASE}"': (
                    YouTubeVideoCandidate(
                        first_pass_video.video_id,
                        first_pass_video.channel_id,
                        None,
                        first_pass_video.title,
                    ),
                ),
                contextual_query: (
                    YouTubeVideoCandidate(correct.video_id, correct.channel_id, None, correct.title),
                ),
            },
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]

        outcome = await fallback.resolve(
            identification=_identification(),
            resolution=resolve_lyric_evidence(_identification(), _bundle()),
            bundle=_bundle(),
        )

        self.assertEqual(_SONG, outcome.resolution.canonical_song_title)
        self.assertTrue(outcome.resolution.canonical_song_title_verified)
        self.assertEqual("second_pass", outcome.selected_search_stage)

    async def test_no_work_hint_keeps_plain_lyric_lookup_safe(self) -> None:
        video = _video(
            title=f"{_SONG} | Independent OST",
            channel_id="one",
            official=False,
        )
        provider = _Provider(
            (video,),
            candidates=(YouTubeVideoCandidate(video.video_id, video.channel_id, None, video.title),),
        )
        fallback = LyricsYouTubeDescriptionFallback(_settings(), provider)  # type: ignore[arg-type]
        base = replace(
            resolve_lyric_evidence(_identification(), _bundle()),
            work_name=None,
            work_name_verified=False,
            youtube_search_hints=(),
        )

        outcome = await fallback.resolve(
            identification=_identification(), resolution=base, bundle=None,
        )

        self.assertEqual(0, outcome.work_hint_candidate_count)
        self.assertGreaterEqual(outcome.search_query_count, 1)
        self.assertFalse(outcome.resolution.canonical_song_title_verified)

    def test_common_video_title_forms_extract_song_and_work_without_whole_title_guessing(self) -> None:
        cases = (
            ("Example Work - Example Song", "Example Work", "Example Song"),
            ("Example Song - Example Work OST", "Example Work", "Example Song"),
            ("【Example Work】Example Song", "Example Work", "Example Song"),
            ("Example Song | Example Work OST", "Example Work", "Example Song"),
            ("Example Work OST: Example Song", "Example Work", "Example Song"),
            ("Example Song（Example Work）", "Example Work", "Example Song"),
        )
        for title, work, song in cases:
            with self.subTest(title=title):
                extraction = _extract_video_metadata(
                    _video(title=title, description=_PHRASE, official=False),
                    known_work_name=work,
                )
                self.assertEqual(song, extraction.song_title)
                self.assertEqual(work, extraction.work_name)

    def test_artist_song_title_uses_channel_identity_without_treating_artist_as_song(self) -> None:
        metadata = _video(
            title="Example Artist - Example Song",
            description=_PHRASE,
            official=False,
        )
        metadata = replace(metadata, channel_title="Example Artist")

        extraction = _extract_video_metadata(metadata, known_work_name=None)

        self.assertEqual("Example Song", extraction.song_title)
        self.assertIsNone(extraction.work_name)


if __name__ == "__main__":
    unittest.main()
