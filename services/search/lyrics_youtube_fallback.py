"""Fail-closed YouTube-description fallback for unresolved lyric identity.

This service is intentionally invoked only after the ordinary Brave and
SerpApi-Google lyric paths.  It uses local literal phrase matching and never
asks a model to guess a song title from lyrics.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlparse

from services.config_loader import LyricsYouTubeDescriptionFallbackSettings

from .lyric_evidence import LyricEvidenceResolution, LyricMetadataHint
from .lyric_identification import (
    LyricIdentification,
    build_exact_queries,
    build_relaxed_query,
    match_lyric_phrase,
    normalize_phrase,
)
from .models import SearchEvidenceBundle, SearchEvidenceItem, SourceType
from .models import SearchExecutionContext
from .search_usage import SearchUsageAccountingService
from services.usage.models import SearchQuotaReservation
from .youtube_lyrics_provider import (
    YouTubeDataApiProvider,
    YouTubeLyricsProviderError,
    YouTubeVideoCandidate,
    YouTubeVideoMetadata,
)


logger = logging.getLogger(__name__)
_MUSIC_CUE = re.compile(
    r"\b(?:song|track|music|ost|soundtrack|ep|official\s+audio|music\s+video|theme)\b",
    re.IGNORECASE,
)
_TITLE_WORK_OST = re.compile(
    r"^(?P<song>.+?)\s*(?:\||—|-)\s*(?P<work>.+?)\s+"
    r"(?:original\s+soundtrack|ost)\b",
    re.IGNORECASE,
)
_WORK_EP_TITLE = re.compile(
    r"^(?P<work>.+?)\s+(?:character\s+ep|ep)\s*:\s*(?P<song>.+)$",
    re.IGNORECASE,
)
_TITLE_DECORATION = re.compile(
    r"\s*(?:\(|\[)?(?:official\s+audio|official\s+music\s+video|lyrics?|ost|soundtrack)(?:\)|\])?\s*$",
    re.IGNORECASE,
)
_DESCRIPTION_TITLE = re.compile(
    r"(?im)^\s*(?:song|track|music|title)\s*[:：]\s*(?P<value>[^\r\n]{1,200})$"
)
_DESCRIPTION_WORK = re.compile(
    r"(?im)^\s*(?:game|work|from|for|series)\s*[:：]\s*(?P<value>[^\r\n]{1,200})$"
)
_GENERIC_TITLE = frozenset({"song", "track", "music", "ost", "soundtrack", "ep"})

# Keep the actual parsing vocabulary explicit and locale-neutral.  The legacy
# patterns above are retained for compatibility with older serialized traces,
# but all current extraction paths use these corrected patterns.
_MUSIC_CUE = re.compile(
    r"\b(?:song|track|music|ost|soundtrack|ep|official\s+audio|music\s+video|theme)\b"
    r"|(?:\u6b4c\u66f2|\u6b4c\u8a5e|\u66f2\u76ee|\u539f\u8072|\u97f3\u6a02|\u4e3b\u984c\u66f2|\u89d2\u8272\s*ep)",
    re.IGNORECASE,
)
_TITLE_WORK_OST = re.compile(
    r"^(?P<song>.+?)\s*(?:\||\u2014|\u2013|\u00b7|\u2022|\s+-\s+)\s*(?P<work>.+?)\s+"
    r"(?:original\s+soundtrack|ost|soundtrack|character\s+ep|ep)\b",
    re.IGNORECASE,
)
_WORK_EP_TITLE = re.compile(
    r"^(?P<work>.+?)\s+(?:character\s+ep|ep|ost|soundtrack)\s*[:\uff1a]\s*(?P<song>.+)$",
    re.IGNORECASE,
)
_DESCRIPTION_TITLE = re.compile(
    r"(?im)^\s*(?:song|track|music|title|theme)\s*[:\uff1a]\s*(?P<value>[^\r\n]{1,200})$"
)
_DESCRIPTION_WORK = re.compile(
    r"(?im)^\s*(?:game|work|from|for|series)\s*[:\uff1a]\s*(?P<value>[^\r\n]{1,200})$"
)
_TITLE_SEPARATOR = re.compile(r"\s*(?:\||\u2014|\u2013|\u00b7|\u2022|\s+-\s+)\s*")
_QUOTED_TITLE = re.compile(r"(?:\"|\u300c|\u300e)(?P<value>[^\"\u300d\u300f]{1,160})(?:\"|\u300d|\u300f)")
_BRACKETED_WORK_TITLE = re.compile(
    r"^[\[\u3010](?P<work>[^\]\u3011]{2,160})[\]\u3011]\s*(?P<song>.+)$"
)
_PARENTHESIZED_WORK_TITLE = re.compile(
    r"^(?P<song>.+?)\s*[\(\uff08](?P<work>[^\)\uff09]{2,160})[\)\uff09]$"
)
_DESCRIPTION_ALBUM = re.compile(
    r"(?im)^\s*(?:album|ep|soundtrack|ost)\s*[:\uff1a]\s*(?P<value>[^\r\n]{1,200})$"
)
_TRAILING_TITLE_DECORATION = re.compile(
    r"(?:\s*[\[\(\uff08]?\s*(?:official(?:\s+(?:audio|music\s+video))?|"
    r"lyrics?|ost|bgm|music|soundtrack|theme|mv|pv|full\s+version|"
    r"\u4e2d\u6587\u7ffb\u8b6f|\u4e2d\u6587\u5b57\u5e55)\s*[\]\)\uff09]?)$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class LyricsYouTubeFallbackOutcome:
    resolution: LyricEvidenceResolution
    invoked: bool
    candidate_from_existing_results_count: int
    search_query_count: int
    candidate_video_count: int
    description_fetched_count: int
    exact_description_match_count: int
    official_channel_match_count: int
    song_title_extraction_source: str | None
    metadata_relation_verified: bool
    metadata_diagnostics: "YouTubeMetadataDiagnostics"
    search_query_strategy: tuple[str, ...]
    work_hint_candidate_count: int
    work_hint_used_count: int
    search_queries_redacted: tuple[str, ...]
    identity_confidence: str | None
    source_authority_confidence: str | None
    search_pass_count: int = 0
    first_pass_query_count: int = 0
    first_pass_result_count: int = 0
    first_pass_exact_match_count: int = 0
    first_pass_work_candidate_count: int = 0
    second_pass_triggered: bool = False
    second_pass_trigger_reason: str | None = None
    second_pass_work_hint_candidate_count: int = 0
    second_pass_work_hint_used_count: int = 0
    second_pass_query_count: int = 0
    second_pass_result_count: int = 0
    second_pass_new_video_count: int = 0
    second_pass_exact_match_count: int = 0
    selected_search_stage: str | None = None
    selected_query_strategy: str | None = None
    selected_query_work_hint: str | None = None
    error_category: str | None = None
    external_call_attempted: bool = False


@dataclass(frozen=True, slots=True)
class _MatchedVideo:
    metadata: YouTubeVideoMetadata
    match_type: str
    song_title: str | None
    song_source: str | None
    work_name: str | None
    album_or_ep_name: str | None
    relation_verified: bool
    relation_type: str | None
    work_hint_matched: bool
    matched_query_strategy: str | None
    matched_query_work_hint: str | None
    matched_query_index: int | None
    work_hint_match_location: str | None
    search_stage: str
    extraction: "_VideoMetadataExtraction"


@dataclass(frozen=True, slots=True)
class _YouTubeQueryPlan:
    text: str
    strategy: str
    search_stage: str
    work_hint: LyricMetadataHint | None = None


@dataclass(frozen=True, slots=True)
class _TitleSegment:
    role: str
    value: str


@dataclass(frozen=True, slots=True)
class _VideoMetadataExtraction:
    song_title: str | None
    song_source: str | None
    work_name: str | None
    album_or_ep_name: str | None
    relation_verified: bool
    relation_type: str | None
    title_segments: tuple[_TitleSegment, ...]
    song_title_candidate_count: int
    work_name_candidate_count: int
    album_or_ep_candidate_count: int
    song_title_from_video_title: bool
    song_title_from_description: bool
    has_music_context: bool
    ambiguous_title_segments: bool
    rejection_reasons: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class YouTubeMetadataDiagnostics:
    video_title_segment_count: int
    song_title_candidate_count: int
    work_name_candidate_count: int
    album_or_ep_candidate_count: int
    title_candidate_rejection_reason_counts: tuple[tuple[str, int], ...]
    song_title_missing_from_video_title: int
    song_title_missing_from_description: int
    ambiguous_title_segments: int
    missing_music_context: int
    unofficial_source_requires_cross_validation: int
    song_work_relation_missing: int
    candidate_collides_with_work_name: int
    candidate_collides_with_channel_name: int
    identity_score_counts: tuple[tuple[str, int], ...]
    candidate_rejection_reason_counts: tuple[tuple[str, int], ...]
    work_hint_match_count: int
    title_song_match_count: int
    description_song_match_count: int
    candidate_view_count_available: bool
    trace_exact_match_candidates: tuple[dict[str, object], ...]


class LyricsYouTubeDescriptionFallback:
    """Run a small YouTube metadata lookup without weakening lyric evidence."""

    def __init__(
        self,
        settings: LyricsYouTubeDescriptionFallbackSettings,
        provider: YouTubeDataApiProvider | None,
        usage_accounting: SearchUsageAccountingService | None = None,
    ) -> None:
        self._settings = settings
        self._provider = provider
        self._usage_accounting = usage_accounting

    @property
    def available(self) -> bool:
        return bool(self._settings.enabled and self._provider is not None and self._provider.available)

    def should_run(
        self,
        *,
        resolution: LyricEvidenceResolution,
    ) -> bool:
        """Run after exact lyric evidence when the song title remains unresolved.

        This is deliberately independent of secondary-search provider state.  A
        rejected or unavailable secondary metadata source must not prevent an
        exact lyric match from being checked against YouTube video descriptions.
        Availability is handled safely by :meth:`resolve`.
        """
        return bool(
            resolution.lyric_match_type in {"exact_phrase", "ordered_near_exact"}
            and not resolution.canonical_song_title_verified
        )

    async def resolve(
        self,
        *,
        identification: LyricIdentification,
        resolution: LyricEvidenceResolution,
        bundle: SearchEvidenceBundle | None,
        context: SearchExecutionContext | None = None,
        search_quota_reservation: SearchQuotaReservation | None = None,
    ) -> LyricsYouTubeFallbackOutcome:
        """Resolve only an exact/near lyric plus explicit video song metadata."""
        if self._usage_accounting is not None and (
            (context is None) != (search_quota_reservation is None)
        ):
            raise ValueError(
                "YouTube fallback accounting requires context and search reservation together."
            )
        if (
            search_quota_reservation is not None
            and context is not None
            and search_quota_reservation.parent_request_id != context.request_id
        ):
            raise ValueError("YouTube fallback must use the parent search reservation.")
        if not self.available:
            return _outcome(resolution, error_category="provider_unavailable")
        assert self._provider is not None
        existing_ids = _youtube_video_ids(bundle)
        candidate_ids = list(existing_ids)
        initial_work_hints = _youtube_work_hints(resolution)
        first_pass_plan = _youtube_first_pass_query_plan(identification)
        used_work_hint_names: list[str] = []
        executed_query_plan: list[_YouTubeQueryPlan] = []
        search_query_count = 0
        search_result_count = 0
        first_pass_result_count = 0
        second_pass_result_count = 0
        second_pass_new_video_count = 0
        second_pass_triggered = False
        second_pass_trigger_reason: str | None = None
        second_pass_work_hints: tuple[LyricMetadataHint, ...] = ()
        metadata: tuple[YouTubeVideoMetadata, ...] = ()
        metadata_request_count = 0
        external_call_attempted = False
        query_provenance: dict[str, tuple[_YouTubeQueryPlan, int]] = {}
        try:
            if candidate_ids:
                metadata_request_count += 1
                external_call_attempted = True
                metadata = await self._get_video_metadata(
                    candidate_ids[:self._settings.max_candidate_videos],
                    context=context, query_index=metadata_request_count,
                )
            first_pass_matches = _match_videos_with_work_hints(
                identification,
                metadata,
                resolution,
                (),
                query_provenance=query_provenance,
            )
            first_pass_selected = _select_verified_song(first_pass_matches, bundle)
            if first_pass_selected is None:
                for planned_query in first_pass_plan:
                    if search_query_count >= self._settings.max_total_search_queries:
                        break
                    search_query_count += 1
                    executed_query_plan.append(planned_query)
                    external_call_attempted = True
                    candidates = await self._search_videos(
                        planned_query.text,
                        context=context,
                        query_index=search_query_count,
                        max_results=min(10, self._settings.max_candidate_videos),
                        relevance_language="en" if _has_latin(identification.original_phrase) else None,
                    )
                    first_pass_result_count += len(candidates)
                    search_result_count += len(candidates)
                    new_ids = _record_youtube_candidates(
                        candidates=candidates,
                        candidate_ids=candidate_ids,
                        query_provenance=query_provenance,
                        planned_query=planned_query,
                        query_index=search_query_count,
                        max_candidate_videos=self._settings.max_candidate_videos,
                    )
                    if new_ids:
                        metadata_request_count += 1
                        external_call_attempted = True
                        newly_fetched = await self._get_video_metadata(
                            new_ids, context=context, query_index=metadata_request_count,
                        )
                        metadata = tuple(dict.fromkeys((*metadata, *newly_fetched)))
                    first_pass_matches = _match_videos_with_work_hints(
                        identification,
                        metadata,
                        resolution,
                        (),
                        query_provenance=query_provenance,
                    )
                    if _select_verified_song(first_pass_matches, bundle) is not None:
                        break
                    if len(candidate_ids) >= self._settings.max_candidate_videos:
                        break

            first_pass_selected = _select_verified_song(first_pass_matches, bundle)
            first_pass_exact_matches = sum(
                item.match_type == "exact_phrase" for item in first_pass_matches
            )
            metadata_work_hints = _youtube_metadata_work_hints(first_pass_matches)
            second_pass_work_hints = _combine_second_pass_work_hints(
                initial_work_hints,
                metadata_work_hints,
            )
            if first_pass_selected is not None:
                second_pass_trigger_reason = "first_pass_verified_candidate"
            elif not first_pass_exact_matches:
                second_pass_trigger_reason = "no_first_pass_exact_lyric_match"
            # A textual hint can refine the eventual second-pass plan, but it
            # must not by itself cause a contextual search.  This keeps the
            # two-pass flow grounded in a first-pass exact lyric video whose
            # metadata supplied at least one usable, search-only work clue.
            elif not metadata_work_hints:
                second_pass_trigger_reason = "no_first_pass_metadata_work_hint"
            elif search_query_count >= self._settings.max_total_search_queries:
                second_pass_trigger_reason = "total_query_limit_reached"
            else:
                second_pass_triggered = True
                second_pass_trigger_reason = "first_pass_unresolved_with_work_hint"
                for planned_query in _youtube_second_pass_query_plan(
                    identification,
                    second_pass_work_hints,
                ):
                    if search_query_count >= self._settings.max_total_search_queries:
                        break
                    search_query_count += 1
                    executed_query_plan.append(planned_query)
                    external_call_attempted = True
                    if (
                        planned_query.work_hint is not None
                        and planned_query.work_hint.name not in used_work_hint_names
                    ):
                        used_work_hint_names.append(planned_query.work_hint.name)
                    candidates = await self._search_videos(
                        planned_query.text,
                        context=context,
                        query_index=search_query_count,
                        max_results=min(10, self._settings.max_candidate_videos),
                        relevance_language="en" if _has_latin(identification.original_phrase) else None,
                    )
                    second_pass_result_count += len(candidates)
                    search_result_count += len(candidates)
                    new_ids = _record_youtube_candidates(
                        candidates=candidates,
                        candidate_ids=candidate_ids,
                        query_provenance=query_provenance,
                        planned_query=planned_query,
                        query_index=search_query_count,
                        max_candidate_videos=self._settings.max_candidate_videos,
                    )
                    second_pass_new_video_count += len(new_ids)
                    if new_ids:
                        metadata_request_count += 1
                        external_call_attempted = True
                        newly_fetched = await self._get_video_metadata(
                            new_ids, context=context, query_index=metadata_request_count,
                        )
                        metadata = tuple(dict.fromkeys((*metadata, *newly_fetched)))
                    preview_matches = _match_videos_with_work_hints(
                        identification,
                        metadata,
                        resolution,
                        second_pass_work_hints,
                        query_provenance=query_provenance,
                    )
                    if _select_verified_song(preview_matches, bundle) is not None:
                        break
                    if len(candidate_ids) >= self._settings.max_candidate_videos:
                        break
        except YouTubeLyricsProviderError as error:
            logger.info(
                "YouTube lyric fallback invoked=true youtube_existing_candidate_count=%d "
                "youtube_candidate_from_existing_results_count=%d "
                "youtube_search_invoked=%s youtube_search_result_count=%d "
                "youtube_video_metadata_count=0 youtube_exact_description_match_count=0 "
                "youtube_official_source_count=0 youtube_song_title_verified=false "
                "youtube_work_relation_verified=false error_category=%s.",
                len(existing_ids), len(existing_ids), bool(search_query_count), search_result_count,
                error.error_category,
            )
            return _outcome(
                resolution,
                invoked=True,
                existing_count=len(existing_ids),
                search_query_count=search_query_count,
                error_category=error.error_category,
                external_call_attempted=external_call_attempted,
            )

        matched = _match_videos_with_work_hints(
            identification,
            metadata,
            resolution,
            second_pass_work_hints,
            query_provenance=query_provenance,
        )
        exact_description_matches = sum(
            value.match_type == "exact_phrase" for value in matched
        )
        official_matches = sum(
            value.metadata.official_channel and value.match_type == "exact_phrase"
            for value in matched
        )
        selected = _select_verified_song(matched, bundle)
        if selected is None:
            final_resolution = resolution
        else:
            final_resolution = _resolution_from_video(
                original=resolution,
                selected=selected,
                all_matches=matched,
                lyric_phrase=identification.original_phrase,
            )
        metadata_diagnostics = _collect_metadata_diagnostics(
            matched,
            bundle=bundle,
            lyric_phrase=identification.original_phrase,
        )
        identity_confidence = _identity_confidence(selected)
        source_authority_confidence = _source_authority_confidence(
            selected,
            matched,
            bundle,
        )
        logger.info(
            "YouTube lyric fallback invoked=true youtube_existing_candidate_count=%d "
            "youtube_candidate_from_existing_results_count=%d "
            "youtube_search_invoked=%s youtube_search_result_count=%d "
            "youtube_search_query_strategy=%s youtube_search_query_count=%d "
            "youtube_search_queries_redacted=%s youtube_work_hint_scope=combined_second_pass_plan "
            "youtube_work_hint_candidate_count=%d "
            "youtube_work_hint_used_count=%d youtube_work_hint_names=%s "
            "youtube_search_pass_count=%d youtube_first_pass_query_count=%d "
            "youtube_first_pass_result_count=%d youtube_first_pass_exact_match_count=%d "
            "youtube_first_pass_work_candidate_count=%d youtube_second_pass_triggered=%s "
            "youtube_second_pass_trigger_reason=%s "
            "youtube_second_pass_work_hint_candidate_count=%d "
            "youtube_second_pass_work_hint_used_count=%d youtube_second_pass_query_count=%d "
            "youtube_second_pass_result_count=%d youtube_second_pass_new_video_count=%d "
            "youtube_second_pass_exact_match_count=%d youtube_selected_search_stage=%s "
            "youtube_selected_query_strategy=%s youtube_selected_query_work_hint=%s "
            "youtube_candidate_view_count=unknown youtube_candidate_view_count_available=%s "
            "youtube_candidate_exact_lyric_match=%d "
            "youtube_candidate_work_name_match=%d youtube_candidate_music_context_match=%d "
            "youtube_candidate_identity_score=%s youtube_candidate_source_authority_score=%s "
            "youtube_candidate_rejection_reason=%s youtube_selected_video_id=%s "
            "youtube_selected_song_title=%s youtube_selected_work_name=%s "
            "youtube_song_title_verification_basis=%s "
            "youtube_work_relation_verification_basis=%s "
            "youtube_video_metadata_count=%d youtube_exact_description_match_count=%d "
            "youtube_official_source_count=%d youtube_song_title_verified=%s "
            "youtube_work_relation_verified=%s video_title_segment_count=%d "
            "song_title_candidate_count=%d work_name_candidate_count=%d "
            "album_or_ep_candidate_count=%d youtube_title_candidate_rejection_reason_counts=%s "
            "song_title_missing_from_video_title=%d song_title_missing_from_description=%d "
            "ambiguous_title_segments=%d missing_music_context=%d "
            "unofficial_source_requires_cross_validation=%d song_work_relation_missing=%d "
            "candidate_collides_with_work_name=%d candidate_collides_with_channel_name=%d "
            "youtube_candidate_identity_score_counts=%s "
            "youtube_candidate_rejection_reason_counts=%s "
            "youtube_candidate_work_hint_match_count=%d "
            "youtube_candidate_title_song_match_count=%d "
            "youtube_candidate_description_song_match_count=%d "
            "error_category=none.",
            len(existing_ids), len(existing_ids), bool(search_query_count), search_result_count,
            _query_strategy_summary(executed_query_plan),
            search_query_count,
            _redacted_query_plan(executed_query_plan),
            len(second_pass_work_hints),
            len(used_work_hint_names),
            _redacted_names(used_work_hint_names),
            2 if second_pass_triggered else 1,
            sum(item.search_stage == "first_pass" for item in executed_query_plan),
            first_pass_result_count,
            first_pass_exact_matches,
            len(metadata_work_hints),
            second_pass_triggered,
            second_pass_trigger_reason or "none",
            len(second_pass_work_hints),
            len(used_work_hint_names),
            sum(item.search_stage == "second_pass" for item in executed_query_plan),
            second_pass_result_count,
            second_pass_new_video_count,
            sum(
                item.match_type == "exact_phrase" and item.search_stage == "second_pass"
                for item in matched
            ),
            selected.search_stage if selected is not None else "none",
            selected.matched_query_strategy if selected is not None else "none",
            _redacted_identifier(
                selected.matched_query_work_hint if selected is not None else None
            ),
            metadata_diagnostics.candidate_view_count_available,
            exact_description_matches,
            _work_hint_match_count(matched, second_pass_work_hints),
            sum(item.extraction.has_music_context for item in matched),
            identity_confidence or "none",
            source_authority_confidence or "none",
            _format_reason_counts(
                metadata_diagnostics.title_candidate_rejection_reason_counts
            ),
            _redacted_identifier(selected.metadata.video_id) if selected else "none",
            _redacted_identifier(selected.song_title) if selected else "none",
            _redacted_identifier(selected.work_name) if selected and selected.work_name else "none",
            final_resolution.canonical_song_title_verification_basis or "none",
            final_resolution.work_name_verification_basis or "none",
            len(metadata), exact_description_matches, official_matches,
            final_resolution.canonical_song_title_verified,
            final_resolution.metadata_relation_verified,
            metadata_diagnostics.video_title_segment_count,
            metadata_diagnostics.song_title_candidate_count,
            metadata_diagnostics.work_name_candidate_count,
            metadata_diagnostics.album_or_ep_candidate_count,
            _format_reason_counts(
                metadata_diagnostics.title_candidate_rejection_reason_counts
            ),
            metadata_diagnostics.song_title_missing_from_video_title,
            metadata_diagnostics.song_title_missing_from_description,
            metadata_diagnostics.ambiguous_title_segments,
            metadata_diagnostics.missing_music_context,
            metadata_diagnostics.unofficial_source_requires_cross_validation,
            metadata_diagnostics.song_work_relation_missing,
            metadata_diagnostics.candidate_collides_with_work_name,
            metadata_diagnostics.candidate_collides_with_channel_name,
            _format_reason_counts(metadata_diagnostics.identity_score_counts),
            _format_reason_counts(
                metadata_diagnostics.candidate_rejection_reason_counts
            ),
            metadata_diagnostics.work_hint_match_count,
            metadata_diagnostics.title_song_match_count,
            metadata_diagnostics.description_song_match_count,
        )
        return LyricsYouTubeFallbackOutcome(
            resolution=final_resolution,
            invoked=True,
            candidate_from_existing_results_count=len(existing_ids),
            search_query_count=search_query_count,
            candidate_video_count=len(candidate_ids),
            description_fetched_count=len(metadata),
            exact_description_match_count=exact_description_matches,
            official_channel_match_count=official_matches,
            song_title_extraction_source=(selected.song_source if selected else None),
            metadata_relation_verified=(
                final_resolution.metadata_relation_verified
                if selected is not None else False
            ),
            metadata_diagnostics=metadata_diagnostics,
            search_query_strategy=tuple(item.strategy for item in executed_query_plan),
            # This legacy aggregate remains a count of the bounded hints that
            # were actually eligible for contextual video lookup.  The
            # stage-specific counts below keep first-pass metadata discovery
            # observable without leaking the hint text.
            work_hint_candidate_count=len(second_pass_work_hints),
            work_hint_used_count=len(used_work_hint_names),
            search_queries_redacted=_redacted_query_plan(executed_query_plan),
            identity_confidence=identity_confidence,
            source_authority_confidence=source_authority_confidence,
            search_pass_count=2 if second_pass_triggered else 1,
            first_pass_query_count=sum(
                item.search_stage == "first_pass" for item in executed_query_plan
            ),
            first_pass_result_count=first_pass_result_count,
            first_pass_exact_match_count=first_pass_exact_matches,
            first_pass_work_candidate_count=len(metadata_work_hints),
            second_pass_triggered=second_pass_triggered,
            second_pass_trigger_reason=second_pass_trigger_reason,
            second_pass_work_hint_candidate_count=len(second_pass_work_hints),
            second_pass_work_hint_used_count=len(used_work_hint_names),
            second_pass_query_count=sum(
                item.search_stage == "second_pass" for item in executed_query_plan
            ),
            second_pass_result_count=second_pass_result_count,
            second_pass_new_video_count=second_pass_new_video_count,
            second_pass_exact_match_count=sum(
                item.match_type == "exact_phrase" and item.search_stage == "second_pass"
                for item in matched
            ),
            selected_search_stage=(selected.search_stage if selected else None),
            selected_query_strategy=(
                selected.matched_query_strategy if selected else None
            ),
            selected_query_work_hint=(
                selected.matched_query_work_hint if selected else None
            ),
            external_call_attempted=external_call_attempted,
        )

    async def _search_videos(
        self,
        query: str,
        *,
        context: SearchExecutionContext | None,
        query_index: int,
        **kwargs: object,
    ) -> tuple[YouTubeVideoCandidate, ...]:
        """Execute one YouTube ``search.list`` and write safe operation metadata."""
        assert self._provider is not None
        started = time.monotonic()
        try:
            values = await self._provider.search_videos(query, **kwargs)
        except Exception as error:
            await self._record_provider_failure(
                context=context, operation_type="youtube_search", query_index=query_index,
                error=error, started=started,
            )
            raise
        await self._record_provider_result(
            context=context, operation_type="youtube_search", query_index=query_index,
            result_count=len(values), usable_result_count=len(values), started=started,
        )
        return values

    async def _get_video_metadata(
        self,
        video_ids: list[str] | tuple[str, ...],
        *,
        context: SearchExecutionContext | None,
        query_index: int,
    ) -> tuple[YouTubeVideoMetadata, ...]:
        """Execute one batched ``videos.list`` without retaining video identifiers."""
        assert self._provider is not None
        started = time.monotonic()
        try:
            values = await self._provider.get_video_metadata(video_ids)
        except Exception as error:
            await self._record_provider_failure(
                context=context, operation_type="youtube_video_metadata",
                query_index=query_index, error=error, started=started,
            )
            raise
        await self._record_provider_result(
            context=context, operation_type="youtube_video_metadata", query_index=query_index,
            result_count=len(values), usable_result_count=len(values), started=started,
        )
        return values

    async def _record_provider_result(
        self,
        *,
        context: SearchExecutionContext | None,
        operation_type: str,
        query_index: int,
        result_count: int,
        usable_result_count: int,
        started: float,
    ) -> None:
        if self._usage_accounting is None or context is None:
            return
        await self._usage_accounting.record_external_result(
            context=context, provider_name="youtube_data_api", operation_type=operation_type,
            query_index=query_index, result_count=result_count,
            usable_result_count=usable_result_count,
            duration_ms=max(0, int((time.monotonic() - started) * 1000)),
        )

    async def _record_provider_failure(
        self,
        *,
        context: SearchExecutionContext | None,
        operation_type: str,
        query_index: int,
        error: BaseException,
        started: float,
    ) -> None:
        if self._usage_accounting is None or context is None:
            return
        await self._usage_accounting.record_external_failure(
            context=context, provider_name="youtube_data_api", operation_type=operation_type,
            query_index=query_index, error=error,
            duration_ms=max(0, int((time.monotonic() - started) * 1000)),
        )


def _outcome(
    resolution: LyricEvidenceResolution,
    *,
    invoked: bool = False,
    existing_count: int = 0,
    search_query_count: int = 0,
    error_category: str | None = None,
    external_call_attempted: bool = False,
) -> LyricsYouTubeFallbackOutcome:
    return LyricsYouTubeFallbackOutcome(
        resolution=resolution,
        invoked=invoked,
        candidate_from_existing_results_count=existing_count,
        search_query_count=search_query_count,
        candidate_video_count=0,
        description_fetched_count=0,
        exact_description_match_count=0,
        official_channel_match_count=0,
        song_title_extraction_source=None,
        metadata_relation_verified=False,
        metadata_diagnostics=_empty_metadata_diagnostics(),
        search_query_strategy=(),
        work_hint_candidate_count=0,
        work_hint_used_count=0,
        search_queries_redacted=(),
        identity_confidence=None,
        source_authority_confidence=None,
        error_category=error_category,
        external_call_attempted=external_call_attempted,
    )


def _empty_metadata_diagnostics() -> YouTubeMetadataDiagnostics:
    return YouTubeMetadataDiagnostics(
        video_title_segment_count=0,
        song_title_candidate_count=0,
        work_name_candidate_count=0,
        album_or_ep_candidate_count=0,
        title_candidate_rejection_reason_counts=(),
        song_title_missing_from_video_title=0,
        song_title_missing_from_description=0,
        ambiguous_title_segments=0,
        missing_music_context=0,
        unofficial_source_requires_cross_validation=0,
        song_work_relation_missing=0,
        candidate_collides_with_work_name=0,
        candidate_collides_with_channel_name=0,
        identity_score_counts=(),
        candidate_rejection_reason_counts=(),
        work_hint_match_count=0,
        title_song_match_count=0,
        description_song_match_count=0,
        candidate_view_count_available=False,
        trace_exact_match_candidates=(),
    )


def _youtube_video_ids(bundle: SearchEvidenceBundle | None) -> tuple[str, ...]:
    if bundle is None:
        return ()
    values: list[str] = []
    for item in bundle.items:
        video_id = _video_id_from_url(item.url)
        if video_id is not None and video_id not in values:
            values.append(video_id)
    return tuple(values)


def _video_id_from_url(value: str) -> str | None:
    try:
        parsed = urlparse(value)
    except ValueError:
        return None
    host = (parsed.hostname or "").casefold()
    if host not in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}:
        return None
    if parsed.scheme != "https":
        return None
    if host == "youtu.be":
        candidate = parsed.path.strip("/")
    elif parsed.path == "/watch":
        candidate = parse_qs(parsed.query).get("v", [""])[0]
    else:
        return None
    if not re.fullmatch(r"[A-Za-z0-9_-]{6,128}", candidate):
        return None
    return candidate


def _youtube_work_hints(
    resolution: LyricEvidenceResolution,
) -> tuple[LyricMetadataHint, ...]:
    values = list(resolution.youtube_search_hints)
    if resolution.work_name and not any(
        normalize_phrase(hint.name) == normalize_phrase(resolution.work_name)
        for hint in values
    ):
        values.append(LyricMetadataHint(
            name=resolution.work_name,
            source="resolved_work_name",
            confidence=1.0 if resolution.work_name_verified else 0.6,
            candidate_type="work_name",
        ))
    values.sort(key=lambda hint: hint.confidence, reverse=True)
    return tuple(values[:2])


def _match_videos_with_work_hints(
    identification: LyricIdentification,
    metadata: tuple[YouTubeVideoMetadata, ...],
    resolution: LyricEvidenceResolution,
    work_hints: tuple[LyricMetadataHint, ...],
    *,
    query_provenance: Mapping[str, tuple[_YouTubeQueryPlan, int]] | None = None,
) -> tuple[_MatchedVideo, ...]:
    """Match every video against at most two query-only work hints.

    A second high-confidence hint must remain viable; matching all videos only
    against the first hint would silently discard a legitimate contextual
    result later obtained from the second bounded query stage.
    """
    names: list[str] = []
    if resolution.work_name:
        names.append(resolution.work_name)
    names.extend(hint.name for hint in work_hints)
    unique_names = tuple(dict.fromkeys(
        name for name in names if name.strip()
    ))
    matches: list[_MatchedVideo] = []
    for video in metadata:
        provenance = (query_provenance or {}).get(video.video_id)
        provenance_hint = provenance[0].work_hint.name if (
            provenance is not None and provenance[0].work_hint is not None
        ) else None
        candidate_names = tuple(dict.fromkeys(
            name for name in (provenance_hint, *unique_names) if name
        ))
        candidates = tuple(
            value
            for name in candidate_names
            if (value := _match_video(
                identification,
                video,
                known_work_name=name,
                matched_query_strategy=(provenance[0].strategy if provenance else None),
                matched_query_work_hint=provenance_hint,
                matched_query_index=(provenance[1] if provenance else None),
                search_stage=(provenance[0].search_stage if provenance else "existing_result"),
            )) is not None
        )
        if candidates:
            matches.append(next(
                (value for value in candidates if value.work_hint_matched),
                candidates[0],
            ))
            continue
        value = _match_video(
            identification,
            video,
            known_work_name=None,
            matched_query_strategy=(provenance[0].strategy if provenance else None),
            matched_query_work_hint=provenance_hint,
            matched_query_index=(provenance[1] if provenance else None),
            search_stage=(provenance[0].search_stage if provenance else "existing_result"),
        )
        if value is not None:
            matches.append(value)
    return tuple(matches)


def _youtube_first_pass_query_plan(
    identification: LyricIdentification,
) -> tuple[_YouTubeQueryPlan, ...]:
    exact, exact_lyrics = build_exact_queries(identification)
    return _deduplicate_youtube_query_plan((
        _YouTubeQueryPlan(exact, "exact_phrase", "first_pass"),
        _YouTubeQueryPlan(exact_lyrics, "exact_phrase_lyrics", "first_pass"),
    ))


def _youtube_second_pass_query_plan(
    identification: LyricIdentification,
    work_hints: tuple[LyricMetadataHint, ...],
) -> tuple[_YouTubeQueryPlan, ...]:
    """Build one bounded work-context pass after literal-lyric discovery."""
    exact, exact_lyrics = build_exact_queries(identification)
    values: list[_YouTubeQueryPlan] = []
    for hint in work_hints[:2]:
        values.extend((
            _YouTubeQueryPlan(
                f"{hint.name} {exact}",
                "work_hint_exact_phrase",
                "second_pass",
                hint,
            ),
            _YouTubeQueryPlan(
                f"{hint.name} {exact_lyrics}",
                "work_hint_exact_phrase_lyrics",
                "second_pass",
                hint,
            ),
            _YouTubeQueryPlan(
                f"{hint.name} {exact} OST",
                "work_hint_exact_phrase_ost",
                "second_pass",
                hint,
            ),
        ))
    return _deduplicate_youtube_query_plan(tuple(values))


def _deduplicate_youtube_query_plan(
    values: tuple[_YouTubeQueryPlan, ...],
) -> tuple[_YouTubeQueryPlan, ...]:
    unique: list[_YouTubeQueryPlan] = []
    seen: set[str] = set()
    for value in values:
        if value.text in seen:
            continue
        seen.add(value.text)
        unique.append(value)
    return tuple(unique)


def _record_youtube_candidates(
    *,
    candidates: tuple[YouTubeVideoCandidate, ...],
    candidate_ids: list[str],
    query_provenance: dict[str, tuple[_YouTubeQueryPlan, int]],
    planned_query: _YouTubeQueryPlan,
    query_index: int,
    max_candidate_videos: int,
) -> list[str]:
    """Deduplicate IDs before metadata fetch while retaining first provenance."""
    new_ids: list[str] = []
    for candidate in candidates:
        query_provenance.setdefault(
            candidate.video_id,
            (planned_query, query_index),
        )
        if candidate.video_id not in candidate_ids:
            candidate_ids.append(candidate.video_id)
            new_ids.append(candidate.video_id)
        if len(candidate_ids) >= max_candidate_videos:
            break
    return new_ids


def _combine_second_pass_work_hints(
    initial_hints: tuple[LyricMetadataHint, ...],
    metadata_hints: tuple[LyricMetadataHint, ...],
) -> tuple[LyricMetadataHint, ...]:
    """Keep verified/text hints first, then bounded metadata-only hints."""
    values: list[LyricMetadataHint] = []
    seen: set[str] = set()
    for hint in (*initial_hints, *metadata_hints):
        normalized = normalize_phrase(hint.name)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        values.append(hint)
        if len(values) >= 2:
            break
    return tuple(values)


def _youtube_metadata_work_hints(
    matches: tuple[_MatchedVideo, ...],
) -> tuple[LyricMetadataHint, ...]:
    """Extract search-only work candidates from first-pass exact matches.

    This deliberately consumes only already fetched video metadata.  It never
    changes the lyric resolution or upgrades a work into a final answer claim.
    """
    values: list[LyricMetadataHint] = []
    seen: set[str] = set()
    for match in matches:
        if match.match_type not in {"exact_phrase", "ordered_near_exact"}:
            continue
        candidates: list[tuple[str, str, float]] = []
        if match.work_name:
            candidates.append((
                match.work_name,
                "youtube_video_work_metadata",
                0.55,
            ))
        for segment in match.extraction.title_segments:
            if segment.role == "work_name":
                candidates.append((
                    segment.value,
                    "youtube_video_title_work_segment",
                    0.5,
                ))
        for tag in match.metadata.tags:
            candidate = _work_hint_from_tag(tag, match.song_title)
            if candidate is not None:
                candidates.append((
                    candidate,
                    "youtube_video_tag_work_hint",
                    0.35,
                ))
        for name, source, confidence in candidates:
            cleaned = _valid_search_only_work_hint(
                name,
                song_title=match.song_title,
                channel_name=match.metadata.channel_title,
            )
            if cleaned is None:
                continue
            normalized = normalize_phrase(cleaned)
            if normalized in seen:
                continue
            seen.add(normalized)
            values.append(LyricMetadataHint(
                name=cleaned,
                source=source,
                confidence=confidence,
                candidate_type="youtube_metadata_work_hint",
            ))
    values.sort(key=lambda hint: hint.confidence, reverse=True)
    return tuple(values[:2])


def _work_hint_from_tag(tag: str, song_title: str | None) -> str | None:
    if not isinstance(tag, str) or not _MUSIC_CUE.search(tag):
        return None
    candidate = re.sub(
        r"\b(?:game\s+)?(?:ost|soundtrack|theme|bgm|music)\b.*$",
        "",
        tag,
        flags=re.IGNORECASE,
    ).strip(" -|:[]()")
    return _valid_search_only_work_hint(candidate, song_title=song_title, channel_name=None)


def _valid_search_only_work_hint(
    value: str | None,
    *,
    song_title: str | None,
    channel_name: str | None,
) -> str | None:
    cleaned = _clean_name(value)
    if cleaned is None:
        return None
    # An album marker can surround a useful work title ("Example Quest OST")
    # but is never useful on its own.  Trim only a trailing marker; this does
    # not reinterpret the surrounding metadata or manufacture a title.
    cleaned = re.sub(
        r"\s+(?:original\s+soundtrack|soundtrack|ost|bgm|music|theme)$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    if not cleaned:
        return None
    normalized = normalize_phrase(cleaned)
    if (
        normalized in _GENERIC_TITLE
        or normalized in {"independent", "official", "unknown"}
        or _same_normalized_name(cleaned, song_title)
        or _same_normalized_name(cleaned, channel_name)
        or any(marker in normalized for marker in (
            "official", "lyrics", "youtube", "channel", "artist",
            "full version", "music video", " mv", " pv",
        ))
    ):
        return None
    return cleaned


def _query_strategy_summary(values: list[_YouTubeQueryPlan]) -> str:
    return ",".join(value.strategy for value in values) or "existing_video_metadata"


def _redacted_query_plan(values: list[_YouTubeQueryPlan]) -> tuple[str, ...]:
    return tuple(
        f"{value.strategy}:{_redacted_identifier(value.text)}"
        for value in values
    )


def _redacted_names(values: list[str]) -> tuple[str, ...]:
    return tuple(_redacted_identifier(value) for value in values)


def _redacted_identifier(value: str | None) -> str:
    if not value:
        return "none"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]
    return f"sha256:{digest}"


def _work_hint_match_count(
    matches: tuple[_MatchedVideo, ...],
    hints: tuple[LyricMetadataHint, ...],
) -> int:
    return sum(
        any(
            _contains_normalized(
                f"{match.metadata.title} {match.metadata.description}",
                hint.name,
            )
            for hint in hints
        )
        for match in matches
    )


def _identity_confidence(selected: _MatchedVideo | None) -> str | None:
    if selected is None:
        return None
    if selected.match_type == "exact_phrase" and selected.song_title:
        return "high" if selected.relation_verified else "medium"
    return "low"


def _source_authority_confidence(
    selected: _MatchedVideo | None,
    matches: tuple[_MatchedVideo, ...],
    bundle: SearchEvidenceBundle | None,
) -> str | None:
    if selected is None:
        return None
    if selected.metadata.official_channel:
        return "high"
    matching_channels = {
        item.metadata.channel_id or item.metadata.video_id
        for item in matches
        if item.song_title
        and selected.song_title
        and normalize_phrase(item.song_title) == normalize_phrase(selected.song_title)
    }
    if len(matching_channels) >= 2 or _external_song_support_domains(
        bundle,
        selected.song_title or "",
    ):
        return "medium"
    return "low"


def _match_video(
    identification: LyricIdentification,
    metadata: YouTubeVideoMetadata,
    *,
    known_work_name: str | None = None,
    matched_query_strategy: str | None = None,
    matched_query_work_hint: str | None = None,
    matched_query_index: int | None = None,
    search_stage: str = "existing_result",
) -> _MatchedVideo | None:
    # A video title can be copied, translated, or misleading.  Only its
    # description may unlock metadata extraction, and only after it contains
    # an exact or ordered-near-exact lyric match.
    phrase_match = match_lyric_phrase(identification, "", metadata.description)
    if phrase_match.match_type not in {"exact_phrase", "ordered_near_exact"}:
        return None
    extraction = _extract_video_metadata(
        metadata,
        known_work_name=known_work_name,
    )
    work_hint_match_location = _work_hint_match_location(
        metadata,
        extraction,
        known_work_name,
    )
    relation_verified = extraction.relation_verified
    relation_type = extraction.relation_type
    # A work-hint query narrows discovery only.  It becomes a verified
    # relation solely when the fetched video metadata independently contains
    # the same hint, an exact lyric, and a clear title-derived song candidate.
    if (
        matched_query_work_hint
        and _same_normalized_name(matched_query_work_hint, known_work_name)
        and work_hint_match_location is not None
        and extraction.song_title is not None
        and extraction.work_name is not None
        and extraction.has_music_context
    ):
        relation_verified = True
        relation_type = "work_hint_exact_lyric_video_metadata"
    return _MatchedVideo(
        metadata=metadata,
        match_type=phrase_match.match_type,
        song_title=extraction.song_title,
        song_source=extraction.song_source,
        work_name=extraction.work_name,
        album_or_ep_name=extraction.album_or_ep_name,
        relation_verified=relation_verified,
        relation_type=relation_type,
        work_hint_matched=work_hint_match_location is not None,
        matched_query_strategy=matched_query_strategy,
        matched_query_work_hint=matched_query_work_hint,
        matched_query_index=matched_query_index,
        work_hint_match_location=work_hint_match_location,
        search_stage=search_stage,
        extraction=extraction,
    )


def _extract_video_metadata(
    metadata: YouTubeVideoMetadata,
    *,
    known_work_name: str | None,
) -> _VideoMetadataExtraction:
    title = _clean_name(metadata.title)
    description = metadata.description
    has_music_context = bool(
        (title and _MUSIC_CUE.search(title))
        or _DESCRIPTION_TITLE.search(description)
        or _MUSIC_CUE.search(description)
    )
    structured_song: str | None = None
    structured_work: str | None = None
    song_source: str | None = None
    if title:
        structured = _TITLE_WORK_OST.match(title)
        if structured is not None:
            structured_song = _valid_song_name(structured.group("song"))
            structured_work = _valid_work_name(structured.group("work"))
            song_source = "video_title_song_work_relation"
        else:
            structured = _WORK_EP_TITLE.match(title)
            if structured is not None:
                structured_song = _valid_song_name(structured.group("song"))
                structured_work = _valid_work_name(structured.group("work"))
                song_source = "video_title_work_ep_relation"
            else:
                structured = _BRACKETED_WORK_TITLE.match(title)
                if structured is not None:
                    structured_song = _valid_song_name(structured.group("song"))
                    structured_work = _valid_work_name(structured.group("work"))
                    song_source = "video_title_bracketed_work_relation"
                else:
                    structured = _PARENTHESIZED_WORK_TITLE.match(title)
                    if structured is not None:
                        structured_song = _valid_song_name(structured.group("song"))
                        structured_work = _valid_work_name(structured.group("work"))
                        song_source = "video_title_parenthesized_work_relation"

    description_match = _DESCRIPTION_TITLE.search(metadata.description)
    description_song = (
        _valid_song_name(description_match.group("value"))
        if description_match is not None else None
    )
    description_work_match = _DESCRIPTION_WORK.search(description)
    description_work = (
        _valid_work_name(description_work_match.group("value"))
        if description_work_match is not None else None
    )
    description_album_match = _DESCRIPTION_ALBUM.search(description)
    description_album = (
        _valid_work_name(description_album_match.group("value"))
        if description_album_match is not None else None
    )

    quoted_song = None
    if title and has_music_context:
        quoted = _QUOTED_TITLE.search(title)
        if quoted is not None:
            quoted_song = _valid_song_name(quoted.group("value"))

    title_candidates = _unique_names(
        value for value in (structured_song, quoted_song) if value is not None
    )
    work_candidates = _unique_names(
        value for value in (structured_work, description_work) if value is not None
    )
    if known_work_name and title and _contains_normalized(title, known_work_name):
        work_candidates = _unique_names((*work_candidates, known_work_name))

    raw_segments = _split_title_segments(title)
    channel_name = _clean_name(metadata.channel_title)
    if (
        known_work_name
        and title
        and len(raw_segments) == 2
        and not structured_song
    ):
        known_work_segment = next(
            (segment for segment in raw_segments if _same_normalized_name(segment, known_work_name)),
            None,
        )
        other_segment = next(
            (segment for segment in raw_segments if segment != known_work_segment),
            None,
        )
        if known_work_segment is not None and other_segment is not None:
            structured_song = _valid_song_name(other_segment)
            structured_work = known_work_name
            song_source = "video_title_work_hint_relation"
            title_candidates = _unique_names(
                value for value in (structured_song, quoted_song) if value is not None
            )
    if (
        not known_work_name
        and len(raw_segments) == 2
        and not structured_song
        and channel_name
        and _same_normalized_name(raw_segments[0], channel_name)
    ):
        structured_song = _valid_song_name(raw_segments[1])
        if structured_song is not None:
            song_source = "video_title_artist_song_relation"
            title_candidates = (structured_song,)
    generic_title_candidates = tuple(
        value
        for value in (_valid_song_name(segment) for segment in raw_segments)
        if value is not None
        and not _name_in_values(value, work_candidates)
        and not _same_normalized_name(value, channel_name)
        and not _contains_music_marker(value)
    )
    if has_music_context and not title_candidates and len(generic_title_candidates) == 1:
        title_candidates = generic_title_candidates
        song_source = "video_title_music_context"

    candidate_rejections: Counter[str] = Counter()
    if len(generic_title_candidates) > 1 and not structured_song and not quoted_song:
        candidate_rejections["ambiguous_title_segments"] += 1
    song_title = title_candidates[0] if len(title_candidates) == 1 else description_song
    if song_title is not None and _name_in_values(song_title, work_candidates):
        candidate_rejections["candidate_collides_with_work_name"] += 1
        song_title = None
        song_source = None
    if song_title is not None and _same_normalized_name(song_title, channel_name):
        candidate_rejections["candidate_collides_with_channel_name"] += 1
        song_title = None
        song_source = None
    if song_title is None and description_song is not None:
        song_title = description_song
        song_source = "video_description_labeled_metadata"

    work_name = work_candidates[0] if len(work_candidates) == 1 else None
    album_or_ep_name = description_album or _album_or_ep_name(title)
    segments = _classify_title_segments(
        raw_segments,
        song_title=song_title,
        work_name=work_name,
        album_or_ep_name=album_or_ep_name,
        channel_name=channel_name,
    )
    relation_verified = bool(
        song_title
        and work_name
        and (
            has_music_context
            or song_source in {
                "video_title_work_hint_relation",
                "video_title_bracketed_work_relation",
                "video_title_parenthesized_work_relation",
            }
        )
    )
    return _VideoMetadataExtraction(
        song_title=song_title,
        song_source=song_source,
        work_name=work_name,
        album_or_ep_name=album_or_ep_name,
        relation_verified=relation_verified,
        relation_type=(
            _relation_type(title, description)
            if relation_verified else None
        ),
        title_segments=segments,
        song_title_candidate_count=len(title_candidates) + int(description_song is not None),
        work_name_candidate_count=len(work_candidates),
        album_or_ep_candidate_count=int(album_or_ep_name is not None),
        song_title_from_video_title=bool(title_candidates),
        song_title_from_description=description_song is not None,
        has_music_context=has_music_context,
        ambiguous_title_segments=(
            candidate_rejections["ambiguous_title_segments"] > 0
        ),
        rejection_reasons=tuple(sorted(candidate_rejections.items())),
    )


def _split_title_segments(title: str | None) -> tuple[str, ...]:
    if not title:
        return ()
    structured = _WORK_EP_TITLE.match(title)
    if structured is not None:
        return tuple(
            value for value in (
                _clean_name(structured.group("work")),
                _clean_name(structured.group("song")),
            ) if value is not None
        )
    return tuple(
        value for value in (_clean_name(part) for part in _TITLE_SEPARATOR.split(title))
        if value is not None
    )


def _classify_title_segments(
    segments: tuple[str, ...],
    *,
    song_title: str | None,
    work_name: str | None,
    album_or_ep_name: str | None,
    channel_name: str | None,
) -> tuple[_TitleSegment, ...]:
    values: list[_TitleSegment] = []
    for segment in segments:
        if _same_normalized_name(segment, song_title):
            role = "song_title"
        elif _same_normalized_name(segment, work_name) or (
            work_name is not None and _contains_normalized(segment, work_name)
        ):
            role = "work_name"
        elif _contains_music_marker(segment):
            role = "album_or_ep"
        elif _same_normalized_name(segment, channel_name):
            role = "channel_brand"
        else:
            role = "unknown"
        values.append(_TitleSegment(role=role, value=segment))
    return tuple(values)


def _album_or_ep_name(title: str | None) -> str | None:
    if not title:
        return None
    match = re.search(
        r"\b(?:character\s+ep|original\s+soundtrack|soundtrack|ost|ep)\b",
        title,
        re.IGNORECASE,
    )
    return match.group(0) if match is not None else None


def _contains_music_marker(value: str) -> bool:
    return bool(_MUSIC_CUE.search(value))


def _relation_type(title: str | None, description: str) -> str:
    combined = f"{title or ''}\n{description}".casefold()
    if "character ep" in combined:
        return "character_ep"
    if _DESCRIPTION_WORK.search(description) is not None:
        return "song_from_game"
    return "soundtrack_track"


def _unique_names(values: object) -> tuple[str, ...]:
    result: list[str] = []
    for value in values:  # type: ignore[union-attr]
        if value is not None and not _name_in_values(value, result):
            result.append(value)
    return tuple(result)


def _name_in_values(value: str, values: tuple[str, ...] | list[str]) -> bool:
    return any(_same_normalized_name(value, other) for other in values)


def _same_normalized_name(left: str | None, right: str | None) -> bool:
    return bool(left and right and normalize_phrase(left) == normalize_phrase(right))


def _contains_normalized(value: str, candidate: str) -> bool:
    normalized_value = normalize_phrase(value)
    normalized_candidate = normalize_phrase(candidate)
    return bool(normalized_candidate and normalized_candidate in normalized_value)


def _work_hint_match_location(
    metadata: YouTubeVideoMetadata,
    extraction: _VideoMetadataExtraction,
    known_work_name: str | None,
) -> str | None:
    """Confirm that a query-only work hint occurs in the matched video's metadata.

    The hint is never an answer claim.  It merely makes a single exact-lyric
    video eligible when its independently parsed title establishes a matching
    song-to-work relation.
    """
    if not known_work_name or not extraction.work_name:
        return None
    if not _same_normalized_name(extraction.work_name, known_work_name):
        return None
    if _contains_normalized(metadata.title, known_work_name):
        return "title"
    if _contains_normalized(metadata.description, known_work_name):
        return "description"
    return None


def _extract_song_title(metadata: YouTubeVideoMetadata) -> tuple[str | None, str | None]:
    extraction = _extract_video_metadata(metadata, known_work_name=None)
    return extraction.song_title, extraction.song_source


def _extract_work_name(metadata: YouTubeVideoMetadata) -> str | None:
    return _extract_video_metadata(metadata, known_work_name=None).work_name


def _explicit_relation(metadata: YouTubeVideoMetadata) -> bool:
    return _extract_video_metadata(metadata, known_work_name=None).relation_verified


def _valid_song_name(value: str | None) -> str | None:
    cleaned = _clean_song_title(value)
    if not cleaned or normalize_phrase(cleaned) in _GENERIC_TITLE:
        return None
    lowered = cleaned.casefold()
    if any(marker in lowered for marker in ("official channel", "wiki", "game official")):
        return None
    return cleaned


def _valid_work_name(value: str | None) -> str | None:
    cleaned = _clean_name(value)
    if not cleaned:
        return None
    lowered = cleaned.casefold()
    if lowered in _GENERIC_TITLE or "official channel" in lowered:
        return None
    return cleaned


def _clean_name(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.split()).strip(" -|:[]()")
    return cleaned if cleaned and len(cleaned) <= 200 else None


def _clean_song_title(value: str | None) -> str | None:
    cleaned = _clean_name(value)
    while cleaned is not None:
        without_decoration = _TRAILING_TITLE_DECORATION.sub("", cleaned).strip(
            " -|:[]()\uff08\uff09"
        )
        if without_decoration == cleaned:
            break
        cleaned = without_decoration or None
    return cleaned


def _select_verified_song(
    matches: tuple[_MatchedVideo, ...],
    bundle: SearchEvidenceBundle | None,
) -> _MatchedVideo | None:
    candidates = [item for item in matches if item.song_title]
    if not candidates:
        return None
    grouped: dict[str, list[_MatchedVideo]] = {}
    for item in candidates:
        grouped.setdefault(normalize_phrase(item.song_title or ""), []).append(item)

    eligible: list[tuple[_MatchedVideo, int, int]] = []
    for same_title in grouped.values():
        same_title.sort(
            key=lambda item: (
                item.metadata.official_channel,
                item.match_type == "exact_phrase",
                item.relation_verified,
            ),
            reverse=True,
        )
        winner = same_title[0]
        if winner.match_type != "exact_phrase":
            continue
        independent_channels = {
            item.metadata.channel_id or item.metadata.video_id for item in same_title
        }
        external_domains = _external_song_support_domains(
            bundle,
            winner.song_title or "",
        )
        support_count = len(independent_channels) + len(external_domains)
        identity_complete = bool(
            winner.relation_verified and winner.work_hint_matched
        )
        if winner.metadata.official_channel or support_count >= 2 or identity_complete:
            eligible.append((winner, support_count, len(external_domains)))
    # Two distinct exact-lyric song titles with otherwise equally local
    # evidence are a genuine metadata conflict, not two confirmations.
    if len(eligible) > 1:
        strongest = max(value[1] for value in eligible)
        competing = [value for value in eligible if value[1] == strongest]
        if (
            len(competing) > 1
            and not any(value[0].metadata.official_channel for value in competing)
        ):
            return None
    if not eligible:
        return None
    eligible.sort(
        key=lambda value: (
            value[0].metadata.official_channel,
            value[1],
            value[0].relation_verified,
        ),
        reverse=True,
    )
    return eligible[0][0]


def _external_song_support_domains(
    bundle: SearchEvidenceBundle | None,
    song_title: str,
) -> frozenset[str]:
    if bundle is None or not song_title:
        return frozenset()
    values: set[str] = set()
    for item in bundle.items:
        if item.source_domain.casefold().endswith("youtube.com"):
            continue
        searchable = f"{item.title} {item.snippet}"
        if _contains_normalized(searchable, song_title):
            values.add(item.source_domain.casefold())
    return frozenset(values)


def _external_song_support_positions(
    bundle: SearchEvidenceBundle | None,
    song_title: str | None,
) -> tuple[int, ...]:
    if bundle is None or not song_title:
        return ()
    return tuple(
        item.rank
        for item in bundle.items
        if not item.source_domain.casefold().endswith("youtube.com")
        and _contains_normalized(f"{item.title} {item.snippet}", song_title)
    )[:5]


def _collect_metadata_diagnostics(
    matches: tuple[_MatchedVideo, ...],
    *,
    bundle: SearchEvidenceBundle | None,
    lyric_phrase: str,
) -> YouTubeMetadataDiagnostics:
    exact_matches = tuple(
        item for item in matches if item.match_type == "exact_phrase"
    )
    reasons: Counter[str] = Counter()
    identity_scores: Counter[str] = Counter()
    trace_candidates: list[dict[str, object]] = []
    for item in exact_matches:
        reasons.update(dict(item.extraction.rejection_reasons))
        if item.song_title is None:
            reasons["song_title_not_extracted"] += 1
            identity_scores["none"] += 1
        elif item.relation_verified and item.work_hint_matched:
            identity_scores["high"] += 1
        elif item.relation_verified:
            identity_scores["probable"] += 1
        else:
            identity_scores["low"] += 1
        if len(trace_candidates) >= 2:
            continue
        trace_candidates.append({
            "video_title": item.metadata.title[:240],
            "channel_title": item.metadata.channel_title[:160],
            "matched_description_excerpt": _bounded_match_excerpt(
                item.metadata.description,
                lyric_phrase,
            )[:320],
            "parsed_title_segments": tuple(
                {"role": segment.role, "value": segment.value[:160]}
                for segment in item.extraction.title_segments
            ),
            "candidate_roles": {
                "song_title": int(item.song_title is not None),
                "work_name": int(item.work_name is not None),
                "album_or_ep": int(item.album_or_ep_name is not None),
            },
            "rejection_reasons": dict(item.extraction.rejection_reasons),
            "supporting_external_result_positions": _external_song_support_positions(
                bundle,
                item.song_title,
            ),
        })
    return YouTubeMetadataDiagnostics(
        video_title_segment_count=sum(
            len(item.extraction.title_segments) for item in exact_matches
        ),
        song_title_candidate_count=sum(
            item.extraction.song_title_candidate_count for item in exact_matches
        ),
        work_name_candidate_count=sum(
            item.extraction.work_name_candidate_count for item in exact_matches
        ),
        album_or_ep_candidate_count=sum(
            item.extraction.album_or_ep_candidate_count for item in exact_matches
        ),
        title_candidate_rejection_reason_counts=tuple(sorted(reasons.items())),
        song_title_missing_from_video_title=sum(
            not item.extraction.song_title_from_video_title for item in exact_matches
        ),
        song_title_missing_from_description=sum(
            not item.extraction.song_title_from_description for item in exact_matches
        ),
        ambiguous_title_segments=sum(
            item.extraction.ambiguous_title_segments for item in exact_matches
        ),
        missing_music_context=sum(
            not item.extraction.has_music_context for item in exact_matches
        ),
        unofficial_source_requires_cross_validation=sum(
            not item.metadata.official_channel and item.song_title is not None
            for item in exact_matches
        ),
        song_work_relation_missing=sum(
            item.song_title is not None and not item.relation_verified
            for item in exact_matches
        ),
        candidate_collides_with_work_name=reasons["candidate_collides_with_work_name"],
        candidate_collides_with_channel_name=reasons["candidate_collides_with_channel_name"],
        identity_score_counts=tuple(sorted(identity_scores.items())),
        candidate_rejection_reason_counts=tuple(sorted(reasons.items())),
        work_hint_match_count=sum(item.work_hint_matched for item in exact_matches),
        title_song_match_count=sum(
            item.extraction.song_title_from_video_title for item in exact_matches
        ),
        description_song_match_count=sum(
            item.extraction.song_title_from_description for item in exact_matches
        ),
        # The provider requests only ``snippet``; it never fetches statistics.
        candidate_view_count_available=False,
        trace_exact_match_candidates=tuple(trace_candidates),
    )


def _format_reason_counts(values: tuple[tuple[str, int], ...]) -> str:
    return ",".join(f"{name}:{count}" for name, count in values) or "none"


def _resolution_from_video(
    *,
    original: LyricEvidenceResolution,
    selected: _MatchedVideo,
    all_matches: tuple[_MatchedVideo, ...],
    lyric_phrase: str,
) -> LyricEvidenceResolution:
    assert selected.song_title is not None
    canonical_song_title, work_name = _normalize_presentation_song_work_roles(
        selected.song_title,
        selected.work_name,
        selected.song_source,
    )
    supporting = tuple(
        _to_evidence_item(value, index, lyric_phrase)
        for index, value in enumerate(
            (
                item for item in all_matches
                if _matched_video_has_song_title(item, canonical_song_title)
            ),
            start=1,
        )
    )[:3]
    relation_verified = selected.relation_verified
    status = "confirmed" if selected.metadata.official_channel else "probable"
    return replace(
        original,
        status=status,
        canonical_song_title=canonical_song_title,
        song_aliases=(),
        work_name=work_name,
        work_aliases=(),
        localized_song_title=None,
        localized_work_name=None,
        album_or_ep_name=selected.album_or_ep_name,
        metadata_relation_type=(selected.relation_type if relation_verified else None),
        lyric_match_type=selected.match_type,
        supporting_items=supporting,
        metadata_items=(supporting[:1] if relation_verified else ()),
        exact_match_result_positions=tuple(
            item.rank for item in supporting if selected.match_type == "exact_phrase"
        ),
        exact_match_count=max(original.exact_match_count, len(supporting)),
        canonical_song_title_source=selected.song_source,
        song_title_source_type="youtube_video_metadata",
        work_name_source_type=("youtube_video_metadata" if relation_verified else None),
        canonical_song_title_verified=True,
        work_name_verified=relation_verified,
        metadata_relation_verified=relation_verified,
        canonical_song_title_verification_basis="youtube_exact_description_metadata",
        work_name_verification_basis=(
            "youtube_explicit_song_work_relation" if relation_verified else None
        ),
    )


_COLLECTION_TITLE_SUFFIX = re.compile(
    r"(?:^|\s)(?:ep|ost|soundtrack|album)(?:\s*\d+)?$",
    re.IGNORECASE,
)


def _normalize_presentation_song_work_roles(
    song_title: str,
    work_name: str | None,
    song_source: str | None,
) -> tuple[str, str | None]:
    """Keep collection labels in the work field after metadata parsing.

    This is a narrow role normalization for the existing structured
    ``song - work OST`` parser.  It does not create a candidate, change
    evidence thresholds, or attempt a translation; it merely prevents a
    title ending in an explicit collection label such as ``EP`` from being
    presented as the song when the opposite segment is the track title.
    """
    if (
        song_source == "video_title_song_work_relation"
        and work_name is not None
        and _COLLECTION_TITLE_SUFFIX.search(song_title) is not None
        and _COLLECTION_TITLE_SUFFIX.search(work_name) is None
    ):
        return work_name, song_title
    return song_title, work_name


def _matched_video_has_song_title(
    value: _MatchedVideo,
    canonical_song_title: str,
) -> bool:
    """Compare finalized display roles without altering evidence admission."""
    song_title, _ = _normalize_presentation_song_work_roles(
        value.song_title or "",
        value.work_name,
        value.song_source,
    )
    return bool(song_title and normalize_phrase(song_title) == normalize_phrase(canonical_song_title))


def _to_evidence_item(
    value: _MatchedVideo, rank: int, lyric_phrase: str,
) -> SearchEvidenceItem:
    metadata = value.metadata
    return SearchEvidenceItem(
        citation_id=rank,
        result_id=f"youtube-{metadata.video_id}",
        title=metadata.title,
        source_domain="youtube.com",
        url=f"https://www.youtube.com/watch?v={metadata.video_id}",
        snippet=_bounded_match_excerpt(metadata.description, lyric_phrase),
        published_at=None,
        rank=rank,
        source_type=SourceType.PRIMARY if metadata.official_channel else SourceType.COMMUNITY,
        originating_query_index=1,
        provider_name=YouTubeDataApiProvider.provider_name,
        result_type="video_metadata",
    )


def _bounded_match_excerpt(value: str, lyric_phrase: str) -> str:
    normalized = " ".join(value.split())
    target = normalize_phrase(lyric_phrase)
    position = normalize_phrase(normalized).find(target)
    if position < 0:
        return normalized[:400]
    start = max(0, position - 120)
    return normalized[start:start + len(target) + 240]


def _has_latin(value: str) -> bool:
    return bool(re.search(r"[A-Za-z]", value))
