"""Deterministically turn direct visual text into a small candidate set."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from services.config_loader import EntityResolutionSettings, VisualExtractionSettings

from .entity_models import EntityCandidate, EntityCandidateType
from .evidence_assessment import assess_candidate_page_relevance
from .models import NormalizedSearchEvidence
from .visual_evidence_models import VisualEvidenceReport, VisualTextItem


_GENERIC_UI_TEXT = frozenset({
    "開始遊戲", "按下按鈕", "設定", "公告", "伺服器", "asia", "返回",
    "start game", "press any button", "settings", "notice", "server", "back",
    "\u958b\u59cb\u904a\u6232", "\u6309\u4e0b\u6309\u9215", "\u8a2d\u5b9a", "\u516c\u544a", "\u4f3a\u670d\u5668",
    "\u8fd4\u56de", "\u4e9e\u6d32",
})
_TITLE_CONTEXT_TERMS = (
    "title", "login", "startup", "splash", "logo", "main menu", "game",
    "標題", "登入", "啟動", "作品", "遊戲", "主選單", "標誌",
)


@dataclass(frozen=True, slots=True)
class CandidateGenerationDiagnostics:
    """Content-free, request-local facts explaining candidate generation."""

    visible_text_candidate_input_count: int
    title_like_text_count: int
    generic_ui_text_rejected_count: int
    combined_title_candidate_count: int
    alias_group_count: int
    candidate_source_type_counts: tuple[tuple[str, int], ...]
    candidate_role_counts: tuple[tuple[str, int], ...]
    canonical_title_candidate_count: int
    developer_candidate_count: int
    suppressed_auxiliary_candidate_count: int
    candidate_generation_reason: str
    candidate_rejection_reason_counts: tuple[tuple[str, int], ...]
    final_candidate_count: int
    speaker_name_candidate_count: int
    dialogue_text_rejected_count: int
    title_dialogue_merge_rejected_count: int


class EntityCandidateGenerator:
    """No LLM, title speculation, or partial-model expansion occurs in this class."""

    def __init__(
        self, extraction: VisualExtractionSettings, resolution: EntityResolutionSettings
    ) -> None:
        self._extraction = extraction
        self._resolution = resolution

    def generate(
        self, report: VisualEvidenceReport, *, challenged_claim: str | None = None
    ) -> tuple[EntityCandidate, ...]:
        candidates, _ = self.generate_with_diagnostics(
            report, challenged_claim=challenged_claim
        )
        return candidates

    def generate_with_diagnostics(
        self, report: VisualEvidenceReport, *, challenged_claim: str | None = None
    ) -> tuple[tuple[EntityCandidate, ...], CandidateGenerationDiagnostics]:
        if not isinstance(report, VisualEvidenceReport):
            raise TypeError("report must be VisualEvidenceReport.")
        direct = tuple(
            (index, item) for index, item in enumerate(report.visible_text_items)
            if item.directly_visible and item.confidence >= self._extraction.minimum_direct_text_confidence
        )
        searchable = tuple((index, item) for index, item in direct if item.searchable)
        rejected = Counter[str]()
        for _, item in direct:
            if not item.searchable:
                rejected["not_searchable"] += 1
        dialogue_items = tuple(
            (index, item)
            for index, item in searchable
            if _looks_like_dialogue_or_subtitle(item)
        )
        dialogue_indexes = {index for index, _ in dialogue_items}
        non_dialogue_searchable = tuple(
            (index, item)
            for index, item in searchable
            if index not in dialogue_indexes
        )
        # A speaker label can be a single CJK character, which would normally
        # be below the general named-entity minimum length.  Detect it before
        # building the title-like set so a nearby dialogue line cannot erase a
        # legitimate character-name candidate.
        speaker_name_indexes = _speaker_name_indexes(
            non_dialogue_searchable, dialogue_items
        )
        title_like = tuple(
            (index, item) for index, item in non_dialogue_searchable
            if (
                _looks_like_named_entity_text(item.normalized_text)
                or index in speaker_name_indexes
            )
        )
        title_context = _looks_like_title_screen(report)
        organization_indexes = _organization_brand_indexes(
            report, direct, title_context=title_context
        )
        generic_ui_rejected_count = sum(
            1 for _, item in searchable if _is_generic_ui_text(item.normalized_text)
        )
        if generic_ui_rejected_count:
            rejected["generic_ui_text"] = generic_ui_rejected_count
        if dialogue_items:
            rejected["dialogue_or_subtitle"] = len(dialogue_items)
        title_like = tuple(
            (index, item) for index, item in title_like
            if not _is_generic_ui_text(item.normalized_text)
            and (
                index not in organization_indexes
                or index in speaker_name_indexes
            )
        )
        # A vision model can put a speaker label in its model/brand hint
        # arrays. A short label next to ordinary dialogue is stronger local UI
        # evidence, so it must not be promoted to product/organization first.
        organization_indexes.difference_update(speaker_name_indexes)
        product_identity_items = tuple(
            (index, item)
            for index, item in direct
            if index not in dialogue_indexes and index not in speaker_name_indexes
        )
        title_dialogue_merge_rejected_count = _title_dialogue_merge_rejected_count(
            title_like, dialogue_items
        )
        generated: list[EntityCandidate] = []
        suppressed_auxiliary_candidate_count = 0
        grouped_indexes: set[int] = set()

        # For title, logo, and login screens, directly visible high-confidence
        # strings in the same/nearby region can form one work/game title. This
        # only groups observed text; it never translates or invents a title.
        nearby_groups = _nearby_title_groups(title_like)
        title_groups = tuple(
            group
            for group in nearby_groups
            # A declared title/login/logo context remains the normal route.
            # A colocated CJK + non-CJK pair is also a deterministic title
            # signal: it commonly represents the same work in two scripts and
            # must not become two competing candidates merely because the
            # extractor omitted a screen-type hint.
            if title_context or _contains_multilingual_title_pair(group)
        )
        for group in title_groups:
            if len(group) < 2:
                continue
            canonical, aliases = _title_name_and_aliases(group)
            if not canonical:
                continue
            indexes = tuple(index for index, _ in group)
            generated.append(self._candidate(
                name=canonical,
                candidate_type=_title_candidate_type(report),
                clue_indexes=indexes,
                score=0.72,
                source="combined_title_clues",
                direct=True,
                aliases=aliases,
                visual_feature_support=bool(
                    report.object_clues or report.distinctive_features
                ),
            ))
            grouped_indexes.update(indexes)

        # A co-located title pair is a stronger identity signal than loose
        # visual hints. Brand/model lists and object clues remain bounded
        # search context, but must not become competing candidates here.
        has_strong_work_title = bool(grouped_indexes)
        if not has_strong_work_title:
            # Explicit combined brand + model is the highest-value direct identity clue.
            for brand in report.visible_brand_candidates:
                for model in report.visible_model_candidates:
                    brand_item = _direct_item_for(brand, product_identity_items)
                    model_item = _direct_item_for(model, product_identity_items)
                    if (
                        brand_item is not None
                        and model_item is not None
                        and brand_item[0] not in grouped_indexes
                        and model_item[0] not in grouped_indexes
                    ):
                        generated.append(self._candidate(
                            name=f"{brand} {model}", candidate_type=EntityCandidateType.PRODUCT,
                            clue_indexes=(brand_item[0], model_item[0]),
                            score=0.78, source="combined_clues", direct=True,
                        ))
            # A complete visible product/model string remains valid alone; low confidence never reaches this list.
            model_values = {value.casefold() for value in report.visible_model_candidates}
            version_values = {value.casefold() for value in report.visible_version_candidates}
            for index, item in product_identity_items:
                if index in grouped_indexes:
                    continue
                normalized = item.normalized_text.casefold()
                if normalized in model_values:
                    generated.append(self._candidate(
                        name=item.normalized_text, candidate_type=EntityCandidateType.PRODUCT,
                        clue_indexes=(index,), score=0.68, source="exact_visible_text", direct=True,
                    ))
                elif normalized in version_values:
                    generated.append(self._candidate(
                        name=item.normalized_text, candidate_type=EntityCandidateType.VERSION,
                        clue_indexes=(index,), score=0.60, source="exact_visible_text", direct=True,
                    ))
                elif _looks_like_complete_product_name(item.normalized_text):
                    generated.append(self._candidate(
                        name=item.normalized_text, candidate_type=EntityCandidateType.PRODUCT,
                        clue_indexes=(index,), score=0.62, source="exact_visible_text", direct=True,
                    ))
        else:
            suppressed_auxiliary_candidate_count += _auxiliary_candidate_count(
                report, direct, grouped_indexes
            )
            if suppressed_auxiliary_candidate_count:
                rejected["suppressed_auxiliary_candidate"] += suppressed_auxiliary_candidate_count
        # A high-confidence, searchable text string that is not generic UI is
        # still a valid observed named-entity candidate. This preserves games,
        # works, characters, people, organizations, and software titles even
        # when Qwen did not label them as a product model.
        for index, item in title_like:
            if index in grouped_indexes:
                continue
            if has_strong_work_title:
                suppressed_auxiliary_candidate_count += 1
                continue
            generated.append(self._candidate(
                name=item.normalized_text,
                candidate_type=_candidate_type_for_text(
                    report,
                    item=item,
                    title_context=title_context,
                    speaker_name=(index in speaker_name_indexes),
                ),
                clue_indexes=(index,),
                score=(0.58 if index in speaker_name_indexes else 0.60),
                source="generic_visible_text",
                direct=True,
                visual_feature_support=bool(
                    report.object_clues or report.distinctive_features
                ),
            ))
        # A visible brand/studio mark on a title/login screen is a distinct
        # organization clue, not another work title.  It remains available to
        # resolution as auxiliary context, while the planner prevents it from
        # becoming a primary query when a complete title is present.
        for index in sorted(organization_indexes):
            item = report.visible_text_items[index]
            generated.append(self._candidate(
                name=item.normalized_text,
                candidate_type=EntityCandidateType.ORGANIZATION,
                clue_indexes=(index,),
                score=0.58,
                source="generic_visible_text",
                direct=True,
            ))
        # A user-challenged name is an explicit *claim*, not visual evidence.
        if challenged_claim and challenged_claim.strip():
            generated.append(EntityCandidate(
                candidate_id="candidate-user-claim", candidate_type=EntityCandidateType.OTHER,
                canonical_name=challenged_claim.strip(), aliases=(), originating_clue_ids=(),
                generation_source="user_challenged_claim", initial_score=0.10,
                direct_text_support=False, visual_feature_support=False, date_support=False,
                uncertainty_notes=("This is an unverified user-challenged claim.",),
            ))
        if suppressed_auxiliary_candidate_count:
            rejected["suppressed_auxiliary_candidate"] = suppressed_auxiliary_candidate_count
        candidates = self._deduplicate_and_limit(generated)
        reason = _generation_reason(
            candidates=candidates,
            title_groups=title_groups,
            title_like=title_like,
            generic_ui_rejected_count=generic_ui_rejected_count,
        )
        diagnostics = CandidateGenerationDiagnostics(
            visible_text_candidate_input_count=len(searchable),
            title_like_text_count=len(title_like),
            generic_ui_text_rejected_count=generic_ui_rejected_count,
            combined_title_candidate_count=sum(
                1
                for candidate in candidates
                if candidate.generation_source == "combined_title_clues"
            ),
            alias_group_count=sum(1 for candidate in candidates if candidate.aliases),
            candidate_source_type_counts=tuple(sorted(
                Counter(
                    f"{candidate.generation_source}:{candidate.candidate_type.value}"
                    for candidate in candidates
                ).items()
            )),
            candidate_role_counts=tuple(sorted(
                Counter(candidate.candidate_type.value for candidate in candidates).items()
            )),
            canonical_title_candidate_count=sum(
                1 for candidate in candidates
                if candidate.candidate_type in _TITLE_CANDIDATE_TYPES
            ),
            developer_candidate_count=sum(
                1 for candidate in candidates
                if candidate.candidate_type is EntityCandidateType.ORGANIZATION
                and candidate.direct_text_support
            ),
            suppressed_auxiliary_candidate_count=suppressed_auxiliary_candidate_count,
            candidate_generation_reason=reason,
            candidate_rejection_reason_counts=tuple(sorted(rejected.items())),
            final_candidate_count=len(candidates),
            speaker_name_candidate_count=sum(
                1
                for candidate in candidates
                if candidate.candidate_type is EntityCandidateType.CHARACTER_NAME
                and any(
                    clue_id == f"visual-text-{index}"
                    for index in speaker_name_indexes
                    for clue_id in candidate.originating_clue_ids
                )
            ),
            dialogue_text_rejected_count=len(dialogue_items),
            title_dialogue_merge_rejected_count=title_dialogue_merge_rejected_count,
        )
        return candidates, diagnostics

    def merge_search_cooccurring_title_candidates(
        self,
        report: VisualEvidenceReport,
        candidates: tuple[EntityCandidate, ...],
        normalized_evidence: NormalizedSearchEvidence | None,
    ) -> tuple[EntityCandidate, ...]:
        """Merge co-located title translations after snippets confirm co-occurrence.

        Candidate generation intentionally happens before search planning.  This
        narrow second pass handles only title-like direct-text candidates that
        survived separately because the extractor did not provide enough title
        screen metadata.  It never translates, guesses, or merges products,
        people, and characters.
        """
        if normalized_evidence is None or len(candidates) < 2:
            return candidates
        remaining = list(candidates)
        merged: list[EntityCandidate] = []
        while remaining:
            current = remaining.pop(0)
            match_index = next(
                (
                    index
                    for index, other in enumerate(remaining)
                    if _can_merge_title_candidates(
                        report, current, other, normalized_evidence
                    )
                ),
                None,
            )
            if match_index is None:
                merged.append(current)
                continue
            other = remaining.pop(match_index)
            merged.append(_merge_title_candidates(current, other))
        return self._deduplicate_and_limit(merged)

    @staticmethod
    def _candidate(
        *, name: str, candidate_type: EntityCandidateType, clue_indexes: tuple[int, ...],
        score: float, source: str, direct: bool, aliases: tuple[str, ...] = (),
        visual_feature_support: bool = False,
    ) -> EntityCandidate:
        canonical = " ".join(name.split())
        candidate_id = f"candidate-{len(clue_indexes)}-{_candidate_key(canonical)}"
        return EntityCandidate(
            candidate_id=candidate_id, candidate_type=candidate_type,
            canonical_name=canonical, aliases=aliases,
            originating_clue_ids=tuple(f"visual-text-{index}" for index in clue_indexes),
            generation_source=source, initial_score=score, direct_text_support=direct,
            visual_feature_support=visual_feature_support, date_support=False,
            uncertainty_notes=(),
        )

    def _deduplicate_and_limit(self, values: list[EntityCandidate]) -> tuple[EntityCandidate, ...]:
        selected: list[EntityCandidate] = []
        seen: set[str] = set()
        for item in values:
            key = _candidate_key(item.canonical_name)
            if key in seen or key in {"unknown product", "latest device"}:
                continue
            # When direct evidence produced "Brand X200" first, its exact
            # component "X200" is not an independent entity candidate.
            if any(key in _candidate_key(selected_item.canonical_name) for selected_item in selected):
                continue
            seen.add(key)
            selected.append(item)
            if len(selected) >= self._resolution.max_candidates:
                break
        return tuple(selected)


def _candidate_key(value: str) -> str:
    """Normalize spacing/punctuation but preserve model hyphens and digits."""
    return re.sub(r"\s+", " ", value.strip()).casefold()


def _looks_like_complete_product_name(value: str) -> bool:
    # A word plus a digit-bearing model token (e.g. Brand X200-Pro) is precise
    # enough to search; an ordinary one-word category is intentionally ignored.
    tokens = value.split()
    return len(tokens) >= 2 and any(any(char.isdigit() for char in token) for token in tokens)


def _auxiliary_candidate_count(
    report: VisualEvidenceReport,
    direct: tuple[tuple[int, VisualTextItem], ...],
    grouped_indexes: set[int],
) -> int:
    """Count potential non-title candidates suppressed by a stronger title.

    The count is diagnostics only. Object clues never become candidates in
    this function; they remain contextual visual evidence for title-anchored
    search queries.
    """
    model_values = {value.casefold() for value in report.visible_model_candidates}
    version_values = {value.casefold() for value in report.visible_version_candidates}
    direct_product_like = sum(
        1
        for index, item in direct
        if index not in grouped_indexes
        and (
            item.normalized_text.casefold() in model_values
            or item.normalized_text.casefold() in version_values
            or _looks_like_complete_product_name(item.normalized_text)
        )
    )
    combined_brand_model = sum(
        1
        for brand in report.visible_brand_candidates
        for model in report.visible_model_candidates
        if _direct_item_for(brand, direct) is not None
        and _direct_item_for(model, direct) is not None
    )
    return direct_product_like + combined_brand_model


def _looks_like_title_screen(report: VisualEvidenceReport) -> bool:
    evidence = " ".join((
        report.evidence_summary,
        *(clue.category for clue in report.object_clues),
        *(clue.visible_description for clue in report.object_clues),
        *(feature.feature_type for feature in report.distinctive_features),
        *(feature.description for feature in report.distinctive_features),
    )).casefold()
    return any(
        term in evidence
        for term in (
            *_TITLE_CONTEXT_TERMS,
            "\u6a19\u984c", "\u767b\u5165", "\u555f\u52d5", "\u4e3b\u756b\u9762", "\u904a\u6232",
        )
    )


def _organization_brand_indexes(
    report: VisualEvidenceReport,
    direct: tuple[tuple[int, VisualTextItem], ...],
    *,
    title_context: bool,
) -> set[int]:
    """Classify extractor-labelled brands as organization/studio evidence.

    A brand next to a model remains product evidence.  On a title-oriented
    screen (or when no model exists), an observed brand/logo is instead an
    organization candidate and must not be folded into a work-title alias.
    """
    if not (title_context or not report.visible_model_candidates):
        return set()
    brand_keys = {
        " ".join(value.split()).casefold()
        for value in report.visible_brand_candidates
        if value.strip() and not _is_generic_ui_text(value)
    }
    return {
        index
        for index, item in direct
        if " ".join(item.normalized_text.split()).casefold() in brand_keys
    }


def _nearby_title_groups(
    values: tuple[tuple[int, VisualTextItem], ...],
) -> tuple[tuple[tuple[int, VisualTextItem], ...], ...]:
    groups: list[tuple[tuple[int, VisualTextItem], ...]] = []
    pending = list(values)
    while pending:
        first = pending.pop(0)
        group = [first]
        remainder: list[tuple[int, VisualTextItem]] = []
        for candidate in pending:
            if (
                candidate[1].source_image_index == first[1].source_image_index
                and _regions_are_nearby(first[1].region_hint, candidate[1].region_hint)
            ):
                group.append(candidate)
            else:
                remainder.append(candidate)
        pending = remainder
        groups.append(tuple(group))
    return tuple(groups)


def _regions_are_nearby(left: str, right: str) -> bool:
    if left == right or "full_image" in {left, right}:
        return True
    pairs = {
        frozenset(("top_left", "top_right")),
        frozenset(("bottom_left", "bottom_right")),
    }
    return frozenset((left, right)) in pairs


def _title_name_and_aliases(
    group: tuple[tuple[int, VisualTextItem], ...],
) -> tuple[str, tuple[str, ...]]:
    names = tuple(" ".join(item.normalized_text.split()) for _, item in group)
    cjk_names = tuple(name for name in names if _contains_cjk(name))
    canonical = " ".join(cjk_names) if cjk_names else max(names, key=len)
    aliases = tuple(name for name in names if name.casefold() != canonical.casefold())
    return canonical, aliases


def _contains_multilingual_title_pair(
    group: tuple[tuple[int, VisualTextItem], ...],
) -> bool:
    """Recognize co-located title translations without guessing either name."""
    names = tuple(item.normalized_text for _, item in group)
    return any(_contains_cjk(name) for name in names) and any(
        any(character.isascii() and character.isalpha() for character in name)
        for name in names
    )


def _title_candidate_type(report: VisualEvidenceReport) -> EntityCandidateType:
    evidence = " ".join((
        report.evidence_summary,
        *(clue.category for clue in report.object_clues),
        *(clue.visible_description for clue in report.object_clues),
        *(feature.feature_type for feature in report.distinctive_features),
        *(feature.description for feature in report.distinctive_features),
    )).casefold()
    if "game" in evidence or "遊戲" in evidence:
        return EntityCandidateType.GAME_TITLE
    if "software" in evidence or "app" in evidence or "軟體" in evidence:
        return EntityCandidateType.SOFTWARE_TITLE
    return EntityCandidateType.WORK_TITLE


_TITLE_CANDIDATE_TYPES = frozenset({
    EntityCandidateType.GAME_TITLE,
    EntityCandidateType.WORK_TITLE,
    EntityCandidateType.SOFTWARE_TITLE,
})


def _can_merge_title_candidates(
    report: VisualEvidenceReport,
    left: EntityCandidate,
    right: EntityCandidate,
    normalized_evidence: NormalizedSearchEvidence,
) -> bool:
    if (
        left.candidate_type not in _TITLE_CANDIDATE_TYPES
        or right.candidate_type not in _TITLE_CANDIDATE_TYPES
        or not left.direct_text_support
        or not right.direct_text_support
        or not _candidate_clues_are_nearby(report, left, right)
    ):
        return False
    for item in normalized_evidence.items:
        left_relevance = assess_candidate_page_relevance(
            left.canonical_name,
            aliases=left.aliases,
            title=item.title,
            passages=(item.snippet,),
        )
        right_relevance = assess_candidate_page_relevance(
            right.canonical_name,
            aliases=right.aliases,
            title=item.title,
            passages=(item.snippet,),
        )
        if (
            (left_relevance.exact_name_match or left_relevance.alias_match)
            and (right_relevance.exact_name_match or right_relevance.alias_match)
        ):
            return True
    return False


def _candidate_clues_are_nearby(
    report: VisualEvidenceReport,
    left: EntityCandidate,
    right: EntityCandidate,
) -> bool:
    items_by_id = {
        f"visual-text-{index}": item
        for index, item in enumerate(report.visible_text_items)
    }
    left_items = tuple(
        items_by_id[clue_id]
        for clue_id in left.originating_clue_ids
        if clue_id in items_by_id
    )
    right_items = tuple(
        items_by_id[clue_id]
        for clue_id in right.originating_clue_ids
        if clue_id in items_by_id
    )
    return any(
        left_item.source_image_index == right_item.source_image_index
        and _regions_are_nearby(left_item.region_hint, right_item.region_hint)
        for left_item in left_items
        for right_item in right_items
    )


def _merge_title_candidates(
    left: EntityCandidate,
    right: EntityCandidate,
) -> EntityCandidate:
    names = (left.canonical_name, right.canonical_name)
    cjk_names = tuple(name for name in names if _contains_cjk(name))
    canonical = " ".join(cjk_names) if cjk_names else max(names, key=len)
    aliases = tuple(dict.fromkeys(
        name
        for name in (*left.aliases, *right.aliases, *names)
        if name.casefold() != canonical.casefold()
    ))
    return EntityCandidate(
        candidate_id=f"candidate-{_candidate_key(canonical)}",
        candidate_type=(
            EntityCandidateType.GAME_TITLE
            if EntityCandidateType.GAME_TITLE in {
                left.candidate_type, right.candidate_type
            }
            else left.candidate_type
        ),
        canonical_name=canonical,
        aliases=aliases,
        originating_clue_ids=tuple(dict.fromkeys(
            (*left.originating_clue_ids, *right.originating_clue_ids)
        )),
        generation_source="combined_title_clues",
        initial_score=max(left.initial_score, right.initial_score),
        direct_text_support=True,
        visual_feature_support=(
            left.visual_feature_support or right.visual_feature_support
        ),
        date_support=left.date_support or right.date_support,
        uncertainty_notes=tuple(dict.fromkeys(
            (*left.uncertainty_notes, *right.uncertainty_notes)
        )),
    )


def _candidate_type_for_text(
    report: VisualEvidenceReport,
    *,
    item: VisualTextItem,
    title_context: bool,
    speaker_name: bool = False,
) -> EntityCandidateType:
    if speaker_name:
        return EntityCandidateType.CHARACTER_NAME
    for clue in report.object_clues:
        if clue.source_image_index != item.source_image_index or not _regions_are_nearby(
            clue.region_hint, item.region_hint
        ):
            continue
        category = clue.category.casefold()
        if "character" in category or "角色" in clue.category:
            return EntityCandidateType.CHARACTER_NAME
        if "person" in category or "人物" in clue.category:
            return EntityCandidateType.PERSON_NAME
        if any(term in category for term in ("organization", "company", "brand")):
            return EntityCandidateType.ORGANIZATION
        if "event" in category or "活動" in clue.category:
            return EntityCandidateType.EVENT
    if title_context:
        return _title_candidate_type(report)
    return EntityCandidateType.UNKNOWN_NAMED_ENTITY


def _looks_like_dialogue_or_subtitle(item: VisualTextItem) -> bool:
    """Recognize ordinary spoken/UI dialogue without interpreting its meaning."""
    value = " ".join(item.normalized_text.split())
    if not value or _is_generic_ui_text(value) or any(char.isdigit() for char in value):
        return False
    if any(mark in value for mark in ("。", "！", "？", "…", "!", "?", "\u201c", "\u201d", "\u300c", "\u300d")):
        return len(value) >= 4
    cjk_count = sum("\u4e00" <= char <= "\u9fff" for char in value)
    if cjk_count >= 7:
        return True
    word_count = len(re.findall(r"[A-Za-z]+", value))
    return word_count >= 5 and len(value) >= 24


def _speaker_name_indexes(
    title_like: tuple[tuple[int, VisualTextItem], ...],
    dialogue_items: tuple[tuple[int, VisualTextItem], ...],
) -> set[int]:
    """Classify short non-sentence labels near a subtitle as speaker names."""
    if not dialogue_items:
        return set()
    speaker_indexes: set[int] = set()
    for index, item in title_like:
        value = " ".join(item.normalized_text.split())
        if not _looks_like_short_speaker_name(value):
            continue
        if any(
            item.source_image_index == dialogue.source_image_index
            and _regions_are_nearby(item.region_hint, dialogue.region_hint)
            for _, dialogue in dialogue_items
        ):
            speaker_indexes.add(index)
    return speaker_indexes


def _looks_like_short_speaker_name(value: str) -> bool:
    if any(mark in value for mark in ("。", "！", "？", "…", "!", "?", "\u201c", "\u201d", "\u300c", "\u300d")):
        return False
    if (
        _is_generic_ui_text(value)
        or any(char.isdigit() for char in value)
        or not 1 <= len(value) <= 40
    ):
        return False
    cjk_count = sum("\u4e00" <= char <= "\u9fff" for char in value)
    if cjk_count:
        return cjk_count <= 8
    return 2 <= len(value) and len(re.findall(r"[A-Za-z]+", value)) <= 4


def _title_dialogue_merge_rejected_count(
    title_like: tuple[tuple[int, VisualTextItem], ...],
    dialogue_items: tuple[tuple[int, VisualTextItem], ...],
) -> int:
    return sum(
        1
        for _, dialogue in dialogue_items
        if any(
            item.source_image_index == dialogue.source_image_index
            and _regions_are_nearby(item.region_hint, dialogue.region_hint)
            for _, item in title_like
        )
    )


def _looks_like_named_entity_text(value: str) -> bool:
    normalized = " ".join(value.split())
    if len(normalized) < 2 or _is_generic_ui_text(normalized):
        return False
    if normalized.isdigit():
        return False
    return any(character.isalnum() or _contains_cjk(character) for character in normalized)


def _is_generic_ui_text(value: str) -> bool:
    normalized = " ".join(re.sub(r"[\W_]+", " ", value.casefold()).split())
    return normalized in _GENERIC_UI_TEXT


def _contains_cjk(value: str) -> bool:
    return any("\u4e00" <= character <= "\u9fff" for character in value)


def _generation_reason(
    *, candidates: tuple[EntityCandidate, ...],
    title_groups: tuple[tuple[tuple[int, VisualTextItem], ...], ...],
    title_like: tuple[tuple[int, VisualTextItem], ...],
    generic_ui_rejected_count: int,
) -> str:
    if any(candidate.generation_source == "combined_title_clues" for candidate in candidates):
        return "combined_title_clues"
    if candidates:
        return "direct_visible_entity"
    if generic_ui_rejected_count and not title_like:
        return "only_generic_ui_text"
    if title_groups:
        return "title_group_not_eligible"
    return "no_eligible_searchable_text"


def _direct_item_for(value: str, direct: tuple[tuple[int, object], ...]):
    key = value.casefold()
    for index, item in direct:
        normalized = getattr(item, "normalized_text", "").casefold()
        if key in normalized:
            return index, item
    return None
