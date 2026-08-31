"""Fail-closed metadata resolution for text-only lyric identification.

Lyrics prove that a phrase belongs to a track; they do not by themselves prove
the track's game, album, or release context.  This module keeps those evidence
roles separate so a work page can never silently replace the song title.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace

from .lyric_identification import LyricIdentification, match_lyric_phrase, normalize_phrase
from .models import SearchEvidenceBundle, SearchEvidenceItem


_SITE_SUFFIX = re.compile(
    r"\s*(?:\||\u2014)\s*(?:genius|musixmatch|azlyrics|lyrics\.com)\b.*$",
    re.IGNORECASE,
)
_LOCALIZED_CHROME_SUFFIX = re.compile(
    r"\s*(?::|\||\u2014|-)\s*(?:"
    r"paroles de chansons,? vid[ée]oclips et concerts|"
    r"lyrics,? videos and concerts|"
    r"song lyrics|lyrics(?:\s*\|\s*[^|]+)?"
    r")\s*$",
    re.IGNORECASE,
)
_LYRICS_SUFFIX = re.compile(r"\s*(?:\(|\[)?lyrics(?:\)|\])?\s*$", re.IGNORECASE)
_TITLE_AND_ARTIST = re.compile(r"^(?P<title>.+?)\s+-\s+(?P<artist>.+)$")
_TITLE_AND_WORK_OST = re.compile(
    r"^(?P<title>.+?)\s*(?:\||\u2014|-)\s*(?P<work>.+?)\s+"
    r"(?P<relation>original\s+soundtrack|ost)\b",
    re.IGNORECASE,
)
_WORK_EP_AND_TITLE = re.compile(
    r"^(?P<work>.+?)\s+(?P<relation>character\s+ep|ep)\s*:\s*"
    r"(?P<title>.+)$",
    re.IGNORECASE,
)
_EXPLICIT_SONG_COLLECTION_FIELDS = re.compile(
    r"^(?:song|track|title)\s*:\s*[\"“']?(?P<song>.+?)[\"”']?\s*"
    r"(?:\||\u2014|-|;)\s*"
    r"(?:album|ep|ost|soundtrack|original\s+soundtrack|single|mini\s+album)"
    r"\s*:\s*[\"“']?(?P<work>.+?)[\"”']?$",
    re.IGNORECASE,
)
_TITLE_AND_WORK_WIKI = re.compile(
    r"^(?P<title>.+?)\s*\|\s*(?P<work>.+?)\s+(?:game\s+)?wiki\b",
    re.IGNORECASE,
)
_CONTAINER_MARKER = re.compile(
    r"(?:^|\s)(?:original\s+soundtrack|soundtrack|ost|ep|album|single|"
    r"mini\s+album)(?:\s|$)",
    re.IGNORECASE,
)
_WORK_PAGE_MARKERS = (
    " wiki", "wiki", "official website", "official game", "franchise",
    "series", "video game", "game database",
)
_GENERIC = {"lyrics", "song lyrics", "lyrics meaning", "music"}
_SONG_ROLE_CUE = re.compile(
    r"\b(?:song|track|lyrics|music\s+video|ost|soundtrack|single|theme\s+song)\b"
    r"|paroles\s+de\s+chansons|\u6b4c\u66f2|\u6b4c\u8a5e|\u6b4c\u540d|\u66f2\u540d",
    re.IGNORECASE,
)
_PROVISIONAL_WORK_CONTEXT = re.compile(
    r"\b(?:game|ost|soundtrack|theme|bgm|from|featured\s+in)\b"
    r"|(?:\u904a\u6232|\u6e38\u620f|\uac8c\uc784|\u63d2\u66f2|\u4e3b\u984c\u66f2|\u4e3b\u9898\u66f2)",
    re.IGNORECASE,
)
_PROVISIONAL_BRACKETED_NAME = re.compile(
    r"(?:\u300a|\u3008|\u300c|\u300e|\[)(?P<value>[^\u300b\u3009\u300d\u300f\]\r\n]{2,160})(?:\u300b|\u3009|\u300d|\u300f|\])"
)
_PROVISIONAL_CONTEXT_NAME = re.compile(
    r"(?:\bfrom\b|\bfeatured\s+in\b|\bgame\b|\u904a\u6232|\u6e38\u620f|\uac8c\uc784)"
    r"\s*(?:[:\-\u2014|]\s*)?(?P<value>[^|\u2014\-\r\n]{2,160})",
    re.IGNORECASE,
)
_PROVISIONAL_TRAILING_CONTEXT = re.compile(
    r"\s*(?:\b(?:game\s+)?ost|\bsoundtrack|\btheme|\bbgm|"
    r"\u904a\u6232\s*(?:ost|\u63d2\u66f2|\u4e3b\u984c\u66f2)?|"
    r"\u6e38\u620f\s*(?:ost|\u63d2\u66f2|\u4e3b\u9898\u66f2)?|"
    r"\uac8c\uc784\s*(?:ost|\uc0bd\uc785\uace1|\ud14c\ub9c8\uace1)?)\b.*$",
    re.IGNORECASE,
)
_PROVISIONAL_TITLE_CONTEXT_SUFFIX = re.compile(
    r"^(?P<value>.+?)\s+(?:game\s+)?(?:ost|soundtrack|theme|bgm)"
    r"(?:\s+lyrics?)?$|^(?P<value_cjk>.+?)\s*(?:\u904a\u6232|\u6e38\u620f|\uac8c\uc784)"
    r"\s*(?:ost|\u63d2\u66f2|\u4e3b\u984c\u66f2|\u4e3b\u9898\u66f2|\uc0bd\uc785\uace1|\ud14c\ub9c8\uace1)",
    re.IGNORECASE,
)
_PROVISIONAL_WORK_EXCLUSIONS = frozenset({
    "lyrics", "chinese lyrics", "official", "wiki", "namu wiki",
    "namuwiki", "facebook", "x", "twitter", "youtube", "channel",
    "artist", "song", "track", "music", "ost", "soundtrack", "theme",
    "bgm",
})


@dataclass(frozen=True, slots=True)
class LyricMetadataHint:
    """Unverified metadata used only to narrow a later YouTube lookup."""

    name: str
    source: str
    confidence: float
    candidate_type: str


@dataclass(frozen=True, slots=True)
class LocalizedTitleCandidate:
    """A display-only alias for an already verified lyric entity.

    ``locale`` and ``reliable`` describe title presentation evidence only. They
    are deliberately not used to verify song identity or its work relation.
    """

    title: str
    locale: str | None = None
    source: str = "localized_evidence"
    reliable: bool = True


@dataclass(frozen=True, slots=True)
class LyricEvidenceResolution:
    """Verified song identity plus separately-gated optional work metadata."""

    status: str
    canonical_song_title: str | None
    song_aliases: tuple[str, ...]
    artist_name: str | None
    work_name: str | None
    work_aliases: tuple[str, ...]
    localized_song_title: str | None
    localized_work_name: str | None
    album_or_ep_name: str | None
    metadata_relation_type: str | None
    lyric_match_type: str
    supporting_items: tuple[SearchEvidenceItem, ...]
    metadata_items: tuple[SearchEvidenceItem, ...]
    exact_match_result_positions: tuple[int, ...]
    rejected_count: int
    exact_match_count: int = 0
    near_match_count: int = 0
    partial_match_count: int = 0
    canonical_song_title_source: str | None = None
    song_title_source_type: str | None = None
    work_name_source_type: str | None = None
    canonical_song_title_verified: bool = False
    work_name_verified: bool = False
    metadata_relation_verified: bool = False
    page_title_suffix_removed_count: int = 0
    localized_page_chrome_removed_count: int = 0
    song_title_candidate_count: int = 0
    work_name_candidate_count: int = 0
    metadata_candidate_role_counts: tuple[tuple[str, int], ...] = ()
    title_segment_count: int = 0
    song_role_evidence_candidate_count: int = 0
    work_role_evidence_candidate_count: int = 0
    unknown_role_candidate_count: int = 0
    song_candidate_rejection_reason_counts: tuple[tuple[str, int], ...] = ()
    song_work_field_collision_count: int = 0
    canonical_song_title_verification_basis: str | None = None
    work_name_verification_basis: str | None = None
    metadata_resolver_invoked: bool = False
    metadata_resolver_output_candidate_count: int = 0
    metadata_resolver_rejected_candidate_count: int = 0
    youtube_search_hints: tuple[LyricMetadataHint, ...] = ()
    lyric_song_candidate_container_marker: bool = False
    lyric_work_candidate_container_marker: bool = False
    lyric_song_candidate_role_score: int = 0
    lyric_work_candidate_role_score: int = 0
    lyric_relation_direction: str | None = None
    lyric_role_consistency_check_applied: bool = False
    lyric_role_swap_applied: bool = False
    lyric_role_swap_reason: str | None = None

    @property
    def canonical_title(self) -> str | None:
        """Compatibility alias for pre-metadata-resolution call sites."""
        return self.canonical_song_title

    @property
    def singer_name(self) -> str | None:
        """Compatibility alias for the former field name."""
        return self.artist_name

    @property
    def confirmed(self) -> bool:
        return self.status == "confirmed" and self.canonical_song_title_verified

    @property
    def resolved(self) -> bool:
        return self.status in {"confirmed", "probable"} and self.canonical_song_title_verified


@dataclass(frozen=True, slots=True)
class _SongCandidate:
    item: SearchEvidenceItem
    match_type: str
    song_title: str
    title_source: str
    source_type: str
    artist_name: str | None
    suffix_count: int
    chrome_count: int


@dataclass(frozen=True, slots=True)
class _WorkMetadata:
    item: SearchEvidenceItem
    work_name: str
    relation_type: str
    source_type: str
    album_or_ep_name: str | None = None
    song_candidate_has_container_marker: bool = False
    work_candidate_has_container_marker: bool = False
    song_candidate_role_score: int = 0
    work_candidate_role_score: int = 0
    relation_direction: str | None = None
    role_consistency_check_applied: bool = False
    role_swap_applied: bool = False
    role_swap_reason: str | None = None


@dataclass(frozen=True, slots=True)
class _StructuredSongWorkRelation:
    """A title relation normalized to the invariant track -> collection."""

    song_title: str
    work_name: str
    relation_type: str
    source_type: str
    album_or_ep_name: str | None
    song_candidate_has_container_marker: bool
    work_candidate_has_container_marker: bool
    song_candidate_role_score: int
    work_candidate_role_score: int
    relation_direction: str
    role_consistency_check_applied: bool
    role_swap_applied: bool
    role_swap_reason: str | None


@dataclass(frozen=True, slots=True)
class _WorkRoleCandidate:
    """A title segment that is explicitly a work, not a track title."""

    item: SearchEvidenceItem
    work_name: str
    source_type: str
    candidate_type: str


def resolve_lyric_evidence(
    identification: LyricIdentification,
    bundle: SearchEvidenceBundle | None,
) -> LyricEvidenceResolution:
    """Resolve a song first, then add a work only with explicit relation proof."""
    if bundle is None:
        return _empty("no_match", 0)

    work_candidates = _work_name_candidates(bundle.items)
    known_work_names = frozenset(
        normalize_phrase(candidate.work_name) for candidate in work_candidates
    )
    candidates: list[_SongCandidate] = []
    rejection_reasons: Counter[str] = Counter()
    rejected = 0
    strongest = "no_match"
    exact_count = 0
    near_count = 0
    fragment_count = 0
    song_role_evidence_count = 0
    unknown_role_count = 0
    title_segment_count = 0
    high_quality_lyric_items: list[SearchEvidenceItem] = []
    for item in bundle.items:
        title_segment_count += _title_segment_count(item.title)
        phrase_match = match_lyric_phrase(identification, item.title, item.snippet)
        strongest = _stronger(strongest, phrase_match.match_type)
        if phrase_match.match_type == "exact_phrase":
            exact_count += 1
            high_quality_lyric_items.append(item)
        elif phrase_match.match_type == "ordered_near_exact":
            near_count += 1
            high_quality_lyric_items.append(item)
        elif phrase_match.match_type == "distinctive_fragment":
            fragment_count += 1
        candidate = _song_candidate_from_item(item, phrase_match.match_type)
        if candidate is not None:
            song_role_evidence_count += 1
        elif not _work_name_candidates_for_item(item):
            unknown_role_count += 1
        if not phrase_match.matched:
            rejected += 1
            continue
        if candidate is None:
            rejected += 1
            rejection_reasons[_song_candidate_rejection_reason(item)] += 1
            continue
        if normalize_phrase(candidate.song_title) in known_work_names:
            rejected += 1
            rejection_reasons["song_work_field_collision"] += 1
            continue
        candidates.append(candidate)

    if not candidates:
        empty_resolution = _empty(
            strongest, rejected, exact_count, near_count, fragment_count,
        )
        return _with_role_diagnostics(
            empty_resolution,
            work_candidates=work_candidates,
            song_role_evidence_count=song_role_evidence_count,
            unknown_role_count=unknown_role_count,
            title_segment_count=title_segment_count,
            rejection_reasons=rejection_reasons,
            high_quality_lyric_items=tuple(high_quality_lyric_items),
            lyric_phrase=identification.original_phrase,
        )

    candidates.sort(
        key=lambda value: (_match_rank(value.match_type), -value.item.rank),
        reverse=True,
    )
    winner = candidates[0]
    supporting = tuple(
        candidate.item
        for candidate in candidates
        if candidate.match_type == winner.match_type
        and normalize_phrase(candidate.song_title) == normalize_phrase(winner.song_title)
    )[:5]
    # Different pages can name different tracks while containing the same lyric.
    # Never convert another independently-derived title into an alias here.
    song_aliases: tuple[str, ...] = ()
    metadata = _work_metadata_for_song(bundle.items, winner.song_title)
    work_name = metadata.work_name if metadata is not None else None
    used_secondary = any(item.provider_name == "serpapi_google" for item in supporting)
    song_verified = bool(
        supporting
        and winner.match_type in {"exact_phrase", "ordered_near_exact"}
        and winner.source_type != "document_title_cleaned"
        and normalize_phrase(winner.song_title) not in known_work_names
    )
    work_verified = metadata is not None
    return _with_role_diagnostics(LyricEvidenceResolution(
        status="probable" if used_secondary else "confirmed",
        canonical_song_title=winner.song_title,
        song_aliases=song_aliases,
        artist_name=winner.artist_name,
        work_name=work_name,
        work_aliases=(),
        localized_song_title=None,
        localized_work_name=None,
        album_or_ep_name=(metadata.album_or_ep_name if metadata is not None else None),
        metadata_relation_type=(metadata.relation_type if metadata is not None else None),
        lyric_match_type=winner.match_type,
        supporting_items=supporting,
        metadata_items=((metadata.item,) if metadata is not None else ()),
        exact_match_result_positions=tuple(
            item.rank for item in supporting if winner.match_type == "exact_phrase"
        ),
        rejected_count=rejected,
        exact_match_count=exact_count,
        near_match_count=near_count,
        partial_match_count=fragment_count,
        canonical_song_title_source=winner.title_source,
        song_title_source_type=winner.source_type,
        work_name_source_type=(metadata.source_type if metadata is not None else None),
        canonical_song_title_verified=song_verified,
        work_name_verified=work_verified,
        metadata_relation_verified=work_verified,
        page_title_suffix_removed_count=winner.suffix_count,
        localized_page_chrome_removed_count=winner.chrome_count,
        song_title_candidate_count=len(candidates),
        work_name_candidate_count=len(work_candidates),
        canonical_song_title_verification_basis=(
            winner.source_type if song_verified else None
        ),
        work_name_verification_basis=(
            metadata.source_type if metadata is not None else None
        ),
        lyric_song_candidate_container_marker=(
            metadata.song_candidate_has_container_marker
            if metadata is not None else False
        ),
        lyric_work_candidate_container_marker=(
            metadata.work_candidate_has_container_marker
            if metadata is not None else False
        ),
        lyric_song_candidate_role_score=(
            metadata.song_candidate_role_score if metadata is not None else 0
        ),
        lyric_work_candidate_role_score=(
            metadata.work_candidate_role_score if metadata is not None else 0
        ),
        lyric_relation_direction=(
            metadata.relation_direction if metadata is not None else None
        ),
        lyric_role_consistency_check_applied=(
            metadata.role_consistency_check_applied
            if metadata is not None else False
        ),
        lyric_role_swap_applied=(
            metadata.role_swap_applied if metadata is not None else False
        ),
        lyric_role_swap_reason=(
            metadata.role_swap_reason if metadata is not None else None
        ),
    ),
        work_candidates=work_candidates,
        song_role_evidence_count=song_role_evidence_count,
        unknown_role_count=unknown_role_count,
        title_segment_count=title_segment_count,
        rejection_reasons=rejection_reasons,
        high_quality_lyric_items=tuple(high_quality_lyric_items),
        lyric_phrase=identification.original_phrase,
    )


def _with_role_diagnostics(
    resolution: LyricEvidenceResolution,
    *,
    work_candidates: tuple[_WorkRoleCandidate, ...],
    song_role_evidence_count: int,
    unknown_role_count: int,
    title_segment_count: int,
    rejection_reasons: Counter[str],
    high_quality_lyric_items: tuple[SearchEvidenceItem, ...],
    lyric_phrase: str,
) -> LyricEvidenceResolution:
    """Attach content-free role-classification diagnostics to one resolution."""
    page_count = sum(
        1 for candidate in work_candidates
        if candidate.source_type == "title_work_page_relation"
    )
    role_counts = (
        ("song_title", song_role_evidence_count),
        ("work_name", len(work_candidates)),
        ("site_name", page_count),
        ("unknown", unknown_role_count),
    )
    return replace(
        resolution,
        work_name_candidate_count=len(work_candidates),
        metadata_candidate_role_counts=tuple(
            (role, count) for role, count in role_counts if count
        ),
        title_segment_count=title_segment_count,
        song_role_evidence_candidate_count=song_role_evidence_count,
        work_role_evidence_candidate_count=len(work_candidates),
        unknown_role_candidate_count=unknown_role_count,
        song_candidate_rejection_reason_counts=tuple(sorted(
            (reason, count) for reason, count in rejection_reasons.items() if count
        )),
        song_work_field_collision_count=rejection_reasons[
            "song_work_field_collision"
        ],
        youtube_search_hints=_youtube_search_hints(
            work_candidates,
            high_quality_lyric_items=high_quality_lyric_items,
            lyric_phrase=lyric_phrase,
        ),
    )


def _youtube_search_hints(
    work_candidates: tuple[_WorkRoleCandidate, ...],
    *,
    high_quality_lyric_items: tuple[SearchEvidenceItem, ...] = (),
    lyric_phrase: str = "",
) -> tuple[LyricMetadataHint, ...]:
    """Retain bounded work-like names as search hints, never answer claims.

    A title may be enough to make a future YouTube lookup more precise without
    being enough to state that a song belongs to that work.  Keep that boundary
    explicit in both the type and the confidence values.
    """
    values: list[LyricMetadataHint] = []
    seen: set[str] = set()
    for candidate in work_candidates:
        normalized = normalize_phrase(candidate.work_name)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        confidence = (
            0.75
            if candidate.source_type in {
                "title_song_work_relation",
                "title_work_ep_song_relation",
                "title_song_work_wiki_relation",
            }
            else 0.55
        )
        values.append(LyricMetadataHint(
            name=candidate.work_name,
            source=candidate.source_type,
            confidence=confidence,
            candidate_type=candidate.candidate_type,
        ))
        if len(values) >= 5:
            break
    for hint in _provisional_youtube_work_hints(
        high_quality_lyric_items,
        lyric_phrase=lyric_phrase,
    ):
        normalized = normalize_phrase(hint.name)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        values.append(hint)
    return tuple(values)


def _provisional_youtube_work_hints(
    items: tuple[SearchEvidenceItem, ...],
    *,
    lyric_phrase: str,
) -> tuple[LyricMetadataHint, ...]:
    """Return at most two query-only work hints from literal lyric evidence.

    These deliberately never populate ``work_name`` or any verified metadata
    field.  They only help the later YouTube query plan find a video whose own
    title and description can prove the song/work relationship.
    """
    counts: Counter[str] = Counter()
    names: dict[str, str] = {}
    repeated_primary_counts: Counter[str] = Counter()
    repeated_primary_names: dict[str, str] = {}
    for item in items:
        for name in _provisional_work_names_for_item(item, lyric_phrase):
            normalized = normalize_phrase(name)
            if not normalized:
                continue
            counts[normalized] += 1
            names.setdefault(normalized, name)
        primary_name = _repeated_primary_title_hint(item, lyric_phrase)
        if primary_name is not None:
            normalized = normalize_phrase(primary_name)
            repeated_primary_counts[normalized] += 1
            repeated_primary_names.setdefault(normalized, primary_name)

    values: list[LyricMetadataHint] = []
    for normalized, count in counts.most_common():
        name = names[normalized]
        values.append(LyricMetadataHint(
            name=name,
            source="provisional_exact_lyric_context",
            confidence=0.45 if count > 1 else 0.35,
            candidate_type="provisional_work_name",
        ))
        if len(values) >= 2:
            break
    for normalized, count in repeated_primary_counts.most_common():
        if count < 2 or normalized in counts:
            continue
        values.append(LyricMetadataHint(
            name=repeated_primary_names[normalized],
            source="provisional_repeated_exact_lyric_title",
            confidence=0.4,
            candidate_type="provisional_work_name",
        ))
        if len(values) >= 2:
            break
    return tuple(values)


def _provisional_work_names_for_item(
    item: SearchEvidenceItem,
    lyric_phrase: str,
) -> tuple[str, ...]:
    """Extract only context-marked names; never derive one from lyric words."""
    text = f"{item.title}\n{item.snippet}"
    if not _PROVISIONAL_WORK_CONTEXT.search(text):
        return ()

    values: list[str] = []
    for match in _PROVISIONAL_BRACKETED_NAME.finditer(text):
        value = _valid_provisional_work_hint(match.group("value"), lyric_phrase)
        if value is not None:
            values.append(value)
    for match in _PROVISIONAL_CONTEXT_NAME.finditer(text):
        value = _valid_provisional_work_hint(match.group("value"), lyric_phrase)
        if value is not None:
            values.append(value)

    # A page title's primary segment can be a useful low-confidence work hint
    # only when the same item explicitly has game/OST/theme context.
    cleaned_title = _clean_document_title(item.title)[0]
    if cleaned_title:
        context_title = _PROVISIONAL_TITLE_CONTEXT_SUFFIX.match(cleaned_title)
        if context_title is not None:
            value = _valid_provisional_work_hint(
                context_title.group("value") or context_title.group("value_cjk"),
                lyric_phrase,
            )
            if value is not None:
                values.append(value)
        for segment in re.split(r"\s*(?:\||\u2014|-)\s*", cleaned_title):
            stripped = _PROVISIONAL_TRAILING_CONTEXT.sub("", segment).strip()
            value = _valid_provisional_work_hint(stripped, lyric_phrase)
            if value is not None and stripped != segment:
                values.append(value)
    return _unique_names(values)


def _valid_provisional_work_hint(value: str, lyric_phrase: str) -> str | None:
    cleaned = " ".join(value.split()).strip(" -:\u2014|[]()\u300a\u300b\u3008\u3009\u300c\u300d\u300e\u300f")
    normalized = normalize_phrase(cleaned)
    if (
        not cleaned
        or len(cleaned) > 160
        or normalized in _PROVISIONAL_WORK_EXCLUSIONS
        or normalized == normalize_phrase(lyric_phrase)
        or "lyrics" in normalized
    ):
        return None
    return cleaned


def _repeated_primary_title_hint(
    item: SearchEvidenceItem,
    lyric_phrase: str,
) -> str | None:
    """Use a repeated unknown page title only as a low-confidence query hint."""
    if _has_song_role_cue(item.title):
        return None
    cleaned = _clean_document_title(item.title)[0]
    if not cleaned:
        return None
    primary = re.split(r"\s*(?:\||\u2014|-)\s*", cleaned, maxsplit=1)[0]
    return _valid_provisional_work_hint(primary, lyric_phrase)


def format_lyric_answer(
    resolution: LyricEvidenceResolution,
    *,
    language: str = "zh-TW",
) -> str:
    """Render only claims whose evidence role has independently been verified."""
    chinese = language.casefold().startswith("zh")
    if not resolution.resolved:
        if chinese and resolution.work_name_verified and resolution.work_name:
            work_title = _select_display_title(
                resolution.work_name,
                _resolution_localized_candidates(resolution.localized_work_name),
                preferred_locale=language,
            )
            return f"我找到這句歌詞與《{work_title}》有關，但還沒確認歌名。"
        if not chinese and resolution.work_name_verified and resolution.work_name:
            return (
                f"I found this lyric is related to “{resolution.work_name}”, "
                "but I could not verify the song title yet."
            )
        return "這句歌詞目前查不到可靠的出處。" if chinese else "I couldn't find a reliable source for this lyric."
    assert resolution.canonical_song_title is not None
    song_title = _select_display_title(
        resolution.canonical_song_title,
        _resolution_localized_candidates(resolution.localized_song_title),
        preferred_locale=language,
    )
    if chinese:
        opening = "這句歌詞應該出自" if resolution.status == "probable" else "這句歌詞出自"
        if resolution.metadata_relation_verified and resolution.work_name_verified and resolution.work_name:
            work_title = _select_display_title(
                resolution.work_name,
                _resolution_localized_candidates(resolution.localized_work_name),
                preferred_locale=language,
            )
            return f"{opening}《{song_title}》，收錄於《{work_title}》。"
        return f"{opening}《{song_title}》。"
    if resolution.metadata_relation_verified and resolution.work_name_verified and resolution.work_name:
        opening = "This lyric is probably from" if resolution.status == "probable" else "This lyric is from"
        return f"{opening} “{song_title}”, a song from “{resolution.work_name}”."
    opening = "This lyric is probably from" if resolution.status == "probable" else "This lyric is from"
    return f"{opening} “{song_title}”."


_SIMPLIFIED_ONLY_HINTS = frozenset(
    "这为国个们后发里东万与台网游戏乐简体"
)


def _select_display_title(
    canonical_title: str | None,
    localized_candidates: Iterable[LocalizedTitleCandidate | str] = (),
    *,
    preferred_locale: str = "zh-TW",
) -> str:
    """Choose a literal display name without translating a proper noun.

    The canonical title remains the safe fallback.  A localized alias can
    outrank it only when its source/locale and Unicode script are compatible
    with the user's requested language.  This is presentation ordering, never
    entity verification.
    """
    candidates: list[tuple[LocalizedTitleCandidate, bool]] = []
    if canonical_title and canonical_title.strip():
        candidates.append((
            LocalizedTitleCandidate(
                title=canonical_title.strip(),
                source="canonical_source_title",
            ),
            True,
        ))
    for value in localized_candidates:
        candidate = (
            LocalizedTitleCandidate(value.strip())
            if isinstance(value, str) else value
        )
        if candidate.title.strip():
            candidates.append((
                LocalizedTitleCandidate(
                    title=candidate.title.strip(),
                    locale=candidate.locale,
                    source=candidate.source,
                    reliable=candidate.reliable,
                ),
                False,
            ))
    if not candidates:
        return ""

    deduplicated: dict[str, tuple[LocalizedTitleCandidate, bool]] = {}
    for candidate, is_canonical in candidates:
        key = normalize_phrase(candidate.title)
        existing = deduplicated.get(key)
        if existing is None or (is_canonical and not existing[1]):
            deduplicated[key] = (candidate, is_canonical)

    return max(
        deduplicated.values(),
        key=lambda value: _display_title_score(
            value[0],
            is_canonical=value[1],
            preferred_locale=preferred_locale,
        ),
    )[0].title


def _resolution_localized_candidates(
    localized_title: str | None,
) -> tuple[LocalizedTitleCandidate, ...]:
    """Tag existing zh-TW lookup output while still validating its script."""
    if not localized_title or not localized_title.strip():
        return ()
    return (
        LocalizedTitleCandidate(
            title=localized_title,
            locale="zh-Hant",
            source="zh_hant_localized_lookup",
        ),
    )


def _display_title_score(
    candidate: LocalizedTitleCandidate,
    *,
    is_canonical: bool,
    preferred_locale: str,
) -> tuple[int, int, int, str]:
    """Score only title-display compatibility; never infer an entity."""
    locale = (candidate.locale or "").replace("_", "-").casefold()
    preferred = preferred_locale.replace("_", "-").casefold()
    source = candidate.source.casefold()
    scripts = _title_scripts(candidate.title)
    has_han = scripts["han"] > 0
    has_hangul = scripts["hangul"] > 0
    zh_preferred = preferred.startswith("zh")
    zh_hant_locale = locale in {"zh-hant", "zh-tw", "zh-hk", "zh-mo"}
    zh_locale = locale.startswith("zh")
    compatible_han = has_han and not has_hangul

    if is_canonical:
        primary = 700 if zh_preferred else 900
    elif not candidate.reliable:
        primary = 100
    elif zh_preferred and zh_hant_locale and compatible_han:
        primary = 1_050 if any(
            marker in source for marker in ("official", "primary", "original")
        ) else 1_000
    elif zh_preferred and zh_locale and compatible_han:
        primary = 900
    elif zh_preferred and compatible_han and not _likely_simplified(candidate.title):
        primary = 850
    elif zh_preferred and compatible_han:
        primary = 800
    elif zh_preferred and has_hangul:
        primary = 300
    elif zh_preferred and scripts["japanese"] > 0:
        primary = 250
    else:
        primary = 500
    return (
        primary,
        int(candidate.reliable),
        int(compatible_han),
        normalize_phrase(candidate.title),
    )


def _title_scripts(value: str) -> dict[str, int]:
    """Return coarse Unicode-script counts for display selection only."""
    counts = {"han": 0, "hangul": 0, "japanese": 0, "latin": 0}
    for character in value:
        codepoint = ord(character)
        if 0x3400 <= codepoint <= 0x4DBF or 0x4E00 <= codepoint <= 0x9FFF:
            counts["han"] += 1
        elif 0xAC00 <= codepoint <= 0xD7AF:
            counts["hangul"] += 1
        elif 0x3040 <= codepoint <= 0x30FF:
            counts["japanese"] += 1
        elif character.isascii() and character.isalpha():
            counts["latin"] += 1
    return counts


def _likely_simplified(value: str) -> bool:
    """A small script signal only; locale evidence remains the primary cue."""
    return any(character in _SIMPLIFIED_ONLY_HINTS for character in value)


def _empty(
    match_type: str,
    rejected: int,
    exact_count: int = 0,
    near_count: int = 0,
    fragment_count: int = 0,
) -> LyricEvidenceResolution:
    return LyricEvidenceResolution(
        status="insufficient",
        canonical_song_title=None,
        song_aliases=(),
        artist_name=None,
        work_name=None,
        work_aliases=(),
        localized_song_title=None,
        localized_work_name=None,
        album_or_ep_name=None,
        metadata_relation_type=None,
        lyric_match_type=match_type,
        supporting_items=(),
        metadata_items=(),
        exact_match_result_positions=(),
        rejected_count=rejected,
        exact_match_count=exact_count,
        near_match_count=near_count,
        partial_match_count=fragment_count,
    )


def _structured_song_work_relation(
    title: str,
) -> _StructuredSongWorkRelation | None:
    """Parse explicit title metadata into the invariant track -> collection.

    Search-result titles are not globally ordered.  The common ``track - work
    OST`` form is ordered as expected, but some music pages put an EP or album
    title first.  A collection marker on that first segment is strong role
    evidence, so normalize that case here before either field is verified.
    """
    explicit = _EXPLICIT_SONG_COLLECTION_FIELDS.match(title)
    if explicit is not None:
        return _relation_from_explicit_roles(
            song_title=_strip_title_quotes(explicit.group("song")),
            work_name=_strip_title_quotes(explicit.group("work")),
            relation_type="album_track",
            source_type="title_explicit_song_collection_relation",
        )

    soundtrack = _TITLE_AND_WORK_OST.match(title)
    if soundtrack is not None:
        first_segment = soundtrack.group("title").strip()
        second_segment = soundtrack.group("work").strip()
        return _relation_from_title_song_work_order(
            first_segment=first_segment,
            second_segment=second_segment,
        )

    work_ep = _WORK_EP_AND_TITLE.match(title)
    if work_ep is not None:
        return _relation_from_explicit_roles(
            song_title=work_ep.group("title").strip(),
            work_name=work_ep.group("work").strip(),
            relation_type="character_ep",
            source_type="title_work_ep_song_relation",
            album_or_ep_name="EP",
        )

    wiki_relation = _TITLE_AND_WORK_WIKI.match(title)
    if wiki_relation is not None:
        return _relation_from_explicit_roles(
            song_title=wiki_relation.group("title").strip(),
            work_name=wiki_relation.group("work").strip(),
            relation_type="song_from_game",
            source_type="title_song_work_wiki_relation",
        )
    return None


def _relation_from_title_song_work_order(
    *,
    first_segment: str,
    second_segment: str,
) -> _StructuredSongWorkRelation | None:
    """Normalize ``first - second OST`` without relying on title order alone."""
    first_marker = _container_marker(first_segment)
    second_marker = _container_marker(second_segment)

    if first_marker and second_marker:
        # Both segments look like containers, so title punctuation cannot prove
        # which one is the track.  Fail closed instead of verifying bad roles.
        return None
    if first_marker:
        if not _looks_like_track_title(second_segment):
            return None
        return _make_structured_relation(
            song_title=second_segment,
            work_name=first_segment,
            relation_type="soundtrack_track",
            source_type="title_song_work_relation",
            album_or_ep_name=first_marker,
            relation_direction="track_to_collection_normalized",
            consistency_check_applied=True,
            role_swap_applied=True,
            role_swap_reason="first_title_segment_has_container_marker",
        )
    return _make_structured_relation(
        song_title=first_segment,
        work_name=second_segment,
        relation_type="soundtrack_track",
        source_type="title_song_work_relation",
        album_or_ep_name="OST",
        relation_direction="track_to_collection",
        consistency_check_applied=True,
        role_swap_applied=False,
        role_swap_reason=None,
    )


def _relation_from_explicit_roles(
    *,
    song_title: str,
    work_name: str,
    relation_type: str,
    source_type: str,
    album_or_ep_name: str | None = None,
) -> _StructuredSongWorkRelation | None:
    """Keep labelled song/collection fields authoritative over suffix hints."""
    if not _looks_like_track_title(song_title) or not _looks_like_track_title(work_name):
        return None
    return _make_structured_relation(
        song_title=song_title,
        work_name=work_name,
        relation_type=relation_type,
        source_type=source_type,
        album_or_ep_name=album_or_ep_name or _container_marker(work_name),
        relation_direction="track_to_collection_explicit",
        consistency_check_applied=True,
        role_swap_applied=False,
        role_swap_reason=None,
        song_role_score=12,
        work_role_score=12,
    )


def _make_structured_relation(
    *,
    song_title: str,
    work_name: str,
    relation_type: str,
    source_type: str,
    album_or_ep_name: str | None,
    relation_direction: str,
    consistency_check_applied: bool,
    role_swap_applied: bool,
    role_swap_reason: str | None,
    song_role_score: int | None = None,
    work_role_score: int | None = None,
) -> _StructuredSongWorkRelation:
    song_has_marker = _container_marker(song_title) is not None
    work_has_marker = _container_marker(work_name) is not None
    return _StructuredSongWorkRelation(
        song_title=song_title,
        work_name=work_name,
        relation_type=relation_type,
        source_type=source_type,
        album_or_ep_name=album_or_ep_name,
        song_candidate_has_container_marker=song_has_marker,
        work_candidate_has_container_marker=work_has_marker,
        song_candidate_role_score=(
            song_role_score
            if song_role_score is not None
            else _candidate_role_score(song_has_marker, "song")
        ),
        work_candidate_role_score=(
            work_role_score
            if work_role_score is not None
            else _candidate_role_score(work_has_marker, "work")
        ),
        relation_direction=relation_direction,
        role_consistency_check_applied=consistency_check_applied,
        role_swap_applied=role_swap_applied,
        role_swap_reason=role_swap_reason,
    )


def _container_marker(value: str) -> str | None:
    match = _CONTAINER_MARKER.search(value)
    if match is None:
        return None
    marker = " ".join(match.group(0).split()).casefold()
    if marker == "original soundtrack":
        return "Original Soundtrack"
    return marker.upper() if marker in {"ep", "ost"} else marker.title()


def _candidate_role_score(has_container_marker: bool, role: str) -> int:
    if role == "song":
        return -8 if has_container_marker else 6
    return 10 if has_container_marker else 3


def _looks_like_track_title(value: str) -> bool:
    normalized = normalize_phrase(value)
    return bool(
        normalized
        and normalized not in _GENERIC
        and not _looks_like_work_or_page(value)
    )


def _strip_title_quotes(value: str) -> str:
    return value.strip().strip(" \"'“”")


def _song_candidate_from_item(
    item: SearchEvidenceItem,
    match_type: str,
) -> _SongCandidate | None:
    """Accept only a title segment with affirmative song-role evidence."""
    original = item.title.strip()
    cleaned, suffix_count, chrome_count = _clean_document_title(original)
    if not cleaned:
        return None

    artist_name: str | None = None
    structured = _structured_song_work_relation(cleaned)
    if structured is not None:
        song = structured.song_title
        source_type = structured.source_type
    else:
        # A cleaned document title is only a song title when it itself names a
        # song/track/lyric item.  A bare page title is deliberately unknown.
        if _looks_like_work_or_page(cleaned) or not _has_song_role_cue(original):
            return None
        song = _LYRICS_SUFFIX.sub("", cleaned).strip(" -:\u2014|[]()")
        artist_match = _TITLE_AND_ARTIST.match(song)
        if artist_match and _looks_like_artist_segment(artist_match.group("artist")):
            song = artist_match.group("title").strip()
            artist_name = artist_match.group("artist").strip()
            source_type = "title_song_artist_relation"
        else:
            source_type = "title_song_role_cue"
    if not song or song.casefold() in _GENERIC or _looks_like_work_or_page(song):
        return None
    return _SongCandidate(
        item=item,
        match_type=match_type,
        song_title=song,
        title_source="document_title_cleaned",
        source_type=source_type,
        artist_name=artist_name,
        suffix_count=suffix_count,
        chrome_count=chrome_count,
    )


def _work_name_candidates(
    items: tuple[SearchEvidenceItem, ...],
) -> tuple[_WorkRoleCandidate, ...]:
    candidates = [
        candidate
        for item in items
        for candidate in _work_name_candidates_for_item(item)
    ]
    candidates.sort(key=lambda candidate: candidate.item.rank)
    return tuple(candidates)


def _work_name_candidates_for_item(
    item: SearchEvidenceItem,
) -> tuple[_WorkRoleCandidate, ...]:
    """Classify only explicit work/page segments; never infer from a bare title."""
    cleaned = _clean_document_title(item.title)[0]
    if not cleaned:
        return ()
    structured = _structured_song_work_relation(cleaned)
    if structured is not None:
        return (_WorkRoleCandidate(
            item=item,
            work_name=structured.work_name,
            source_type=structured.source_type,
            candidate_type=(
                "album_or_ep" if structured.album_or_ep_name is not None
                else "work_name"
            ),
        ),)
    if _looks_like_work_or_page(cleaned):
        return (_WorkRoleCandidate(
            item=item,
            work_name=_work_name_from_page_title(cleaned),
            source_type="title_work_page_relation",
            candidate_type="game_name",
        ),)
    return ()


def _work_name_from_page_title(value: str) -> str:
    """Drop only an explicit page-chrome suffix from a work page title."""
    return re.sub(
        r"\s*(?:\||\u2014|-)\s*(?:official\s+(?:website|game)|"
        r"(?:game\s+)?wiki)\b.*$",
        "",
        value,
        flags=re.IGNORECASE,
    ).strip(" -:\u2014|") or value


def _has_song_role_cue(value: str) -> bool:
    return _SONG_ROLE_CUE.search(value) is not None


def _song_candidate_rejection_reason(item: SearchEvidenceItem) -> str:
    cleaned = _clean_document_title(item.title)[0]
    if _work_name_candidates_for_item(item):
        return "candidate_is_verified_work_name"
    if _looks_like_work_or_page(cleaned):
        return "candidate_is_site_name"
    return "missing_song_role_evidence"


def _title_segment_count(value: str) -> int:
    return max(1, len([segment for segment in re.split(r"\s*(?:\||\u2014|-)\s*", value) if segment.strip()]))


def _work_metadata_for_song(
    items: tuple[SearchEvidenceItem, ...],
    song_title: str,
) -> _WorkMetadata | None:
    """Accept work metadata only where the literal song/work relation is explicit."""
    normalized_song = normalize_phrase(song_title)
    candidates: list[_WorkMetadata] = []
    for item in items:
        title = _clean_document_title(item.title)[0]
        if not title:
            continue
        structured = _structured_song_work_relation(title)
        if (
            structured is not None
            and normalize_phrase(structured.song_title) == normalized_song
        ):
            candidates.append(_WorkMetadata(
                item=item,
                work_name=structured.work_name,
                relation_type=structured.relation_type,
                source_type=structured.source_type,
                album_or_ep_name=structured.album_or_ep_name,
                song_candidate_has_container_marker=(
                    structured.song_candidate_has_container_marker
                ),
                work_candidate_has_container_marker=(
                    structured.work_candidate_has_container_marker
                ),
                song_candidate_role_score=structured.song_candidate_role_score,
                work_candidate_role_score=structured.work_candidate_role_score,
                relation_direction=structured.relation_direction,
                role_consistency_check_applied=(
                    structured.role_consistency_check_applied
                ),
                role_swap_applied=structured.role_swap_applied,
                role_swap_reason=structured.role_swap_reason,
            ))
            continue
        text = f"{item.title}\n{item.snippet}"
        if normalized_song not in normalize_phrase(text):
            continue
        metadata = _relation_from_text(text)
        if metadata is not None:
            candidates.append(_WorkMetadata(
                item=item,
                work_name=metadata[0],
                relation_type=metadata[1],
                source_type="snippet_song_work_relation",
                album_or_ep_name=metadata[2],
            ))
    if not candidates:
        return None
    candidates.sort(key=lambda value: value.item.rank)
    return candidates[0]


def _relation_from_text(text: str) -> tuple[str, str, str | None] | None:
    """Parse only explicitly stated song-to-work relationship language."""
    normalized = " ".join(text.split())
    patterns = (
        (r"(?:soundtrack\s+(?:track|song)\s+for|song\s+from)\s+[“\"《]?(?P<work>[^”\"》\n|]{2,120})", "song_from_game", None),
        (r"(?:character\s+ep)\s+(?:from|for)\s+[“\"《]?(?P<work>[^”\"》\n|]{2,120})", "character_ep", "EP"),
        (r"(?:track|song)\s+from\s+(?:the\s+)?album\s+[“\"《]?(?P<work>[^”\"》\n|]{2,120})", "album_track", "album"),
        (r"(?:from|for)\s+[“\"《](?P<work>[^”\"》]{2,120})[”\"》]", "song_from_game", None),
    )
    for pattern, relation_type, album_or_ep in patterns:
        match = re.search(pattern, normalized, re.IGNORECASE)
        if match is not None:
            work = match.group("work").strip(" -:|()[]")
            if work and not _looks_like_work_or_page(work):
                return work, relation_type, album_or_ep
    return None


def _clean_document_title(value: str) -> tuple[str, int, int]:
    original = value.strip()
    cleaned = _SITE_SUFFIX.sub("", original)
    suffix_removed = int(cleaned != original)
    before_chrome = cleaned
    cleaned = _LOCALIZED_CHROME_SUFFIX.sub("", cleaned)
    chrome_removed = int(cleaned != before_chrome)
    return cleaned.strip(" -:\u2014|[]()"), suffix_removed, chrome_removed


def _looks_like_work_or_page(value: str) -> bool:
    folded = value.casefold()
    return any(marker in folded for marker in _WORK_PAGE_MARKERS)


def _looks_like_artist_segment(value: str) -> bool:
    folded = value.casefold()
    return any(marker in folded for marker in ("&", " feat", " ft.", " x ", " and "))


def _unique_names(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    names: list[str] = []
    for value in values:
        if not value.strip():
            continue
        key = normalize_phrase(value)
        if key in seen:
            continue
        seen.add(key)
        names.append(value.strip())
    return tuple(names[:5])


def _match_rank(value: str) -> int:
    return {"exact_phrase": 3, "ordered_near_exact": 2}.get(value, 0)


def _stronger(first: str, second: str) -> str:
    values = {
        "no_match": 0,
        "keyword_only": 1,
        "distinctive_fragment": 2,
        "ordered_near_exact": 3,
        "exact_phrase": 4,
    }
    return second if values[second] > values[first] else first
