"""Build bounded, deterministic query plans from already-approved decisions."""

from datetime import date
import re

from services.config_loader import SearchPolicySettings

from .temporal_evidence import TemporalEvidencePolicy
from .lyric_identification import (
    build_exact_queries,
    build_relaxed_query,
    detect_lyric_identification,
)
from .models import (
    ImageClueExtractionResult,
    ImageClueExtractionStatus,
    SearchDecision,
    SearchMode,
    SearchPlan,
    SearchQuery,
    SearchFreshness,
)


_EXPLICIT_CHINESE_YEAR = re.compile(r"(?<!\d)\d{4}\s*年")
_EXPLICIT_CHINESE_MONTH_DAY = re.compile(
    r"(?<!\d)(?P<month>1[0-2]|0?[1-9])\s*月\s*"
    r"(?P<day>3[01]|[12]\d|0?[1-9])\s*(?:日|號|号)?"
)


class SearchPlanBuilder:
    """Never asks a model to invent queries and never retains a search plan."""

    def __init__(
        self,
        settings: SearchPolicySettings,
        *,
        temporal_policy: TemporalEvidencePolicy | None = None,
    ) -> None:
        self._settings = settings
        self._temporal_policy = temporal_policy or TemporalEvidencePolicy()

    def build(
        self,
        decision: SearchDecision,
        user_text: str,
        *,
        image_clues: ImageClueExtractionResult | None = None,
        locale: str | None = None,
        previous_answer_challenged: bool = False,
        current_local_date: date | None = None,
    ) -> SearchPlan:
        if not isinstance(decision, SearchDecision):
            raise TypeError("decision must be a SearchDecision.")
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("user_text must be non-blank.")
        if decision.mode is SearchMode.INSUFFICIENT_EVIDENCE:
            return SearchPlan(decision, (), False, (), False)
        if decision.mode is SearchMode.NONE:
            return SearchPlan(decision, (), False, (), True)
        if image_clues is not None and image_clues.status is ImageClueExtractionStatus.INSUFFICIENT:
            raise ValueError("Cannot build a search plan from insufficient image evidence.")

        candidates: list[tuple[str, str]] = []
        lyric_identification = detect_lyric_identification(user_text)
        if "lyric_identification" in decision.reason_codes and lyric_identification is not None:
            exact, exact_with_keyword = build_exact_queries(lyric_identification)
            candidates.extend(((exact, "lyric_exact"), (exact_with_keyword, "lyric_exact_with_keyword")))
            relaxed = build_relaxed_query(lyric_identification)
            if relaxed is not None:
                # The orchestrator defers this query until both literal forms
                # return no result.  Keeping it in the plan preserves one
                # auditable bounded request-local plan.
                candidates.append((relaxed, "lyric_relaxed"))
        else:
            temporal_question = self._temporal_policy.is_current_question(user_text)
            text = _anchor_explicit_holiday_month_day_query(
                user_text,
                decision=decision,
                current_local_date=current_local_date,
            )
            text = _bounded(text, self._settings.max_query_characters)
            if temporal_question and self._settings.max_query_count == 1:
                # Preserve the user wording while still making the only available
                # query explicitly current when a deployment uses a one-query cap.
                text = _bounded(
                    self._temporal_policy.build_followup_query(
                        user_text,
                        current_local_date=current_local_date,
                    ),
                    self._settings.max_query_characters,
                )
            candidates.append((text, "correction_verification" if previous_answer_challenged else "user_explicit"))
            if temporal_question and self._settings.max_query_count > 1:
                candidates.append((
                    _bounded(
                        self._temporal_policy.build_followup_query(
                            user_text,
                            current_local_date=current_local_date,
                        ),
                        self._settings.max_query_characters,
                    ),
                    "temporal_followup",
                ))
        if image_clues is not None:
            for query in image_clues.suggested_queries:
                candidates.append((_bounded(query, self._settings.max_query_characters), "image_visible_clue"))
            for clue in image_clues.clues:
                if clue.directly_visible:
                    candidates.append((_bounded(clue.text, self._settings.max_query_characters), "image_visible_clue"))

        deduplicated: list[tuple[str, str]] = []
        seen: set[str] = set()
        for query, source in candidates:
            normalized = " ".join(query.split()).casefold()
            if normalized and normalized not in seen:
                seen.add(normalized)
                deduplicated.append((query, source))
            if len(deduplicated) >= self._settings.max_query_count:
                break
        if not deduplicated and decision.mode is SearchMode.REQUIRED:
            raise ValueError("Required search lacks sufficient query evidence.")
        freshness = _freshness_for(
            user_text,
            temporal_question=self._temporal_policy.is_current_question(user_text),
        )
        queries = tuple(
            SearchQuery(
                query_id=f"q{index}", text=query, source=source,
                priority=index, language=locale, freshness=freshness,
            )
            for index, (query, source) in enumerate(deduplicated, start=1)
        )
        multiple_sources = decision.mode is SearchMode.REQUIRED and any(
            reason in {
                "current_price", "law_or_policy", "current_news",
                "previous_answer_challenged", "recent_time_sensitive",
                "current_version", "product_release_timing",
                "current_product_question",
            }
            for reason in decision.reason_codes
        )
        preferred = ("official", "primary") if multiple_sources else ("official",)
        return SearchPlan(
            decision=decision,
            queries=queries,
            requires_multiple_sources=multiple_sources,
            preferred_source_types=preferred,
            allow_direct_answer_on_failure=decision.mode is not SearchMode.REQUIRED,
        )


def _bounded(value: str, maximum: int) -> str:
    return " ".join(value.split())[:maximum].strip()


def _anchor_explicit_holiday_month_day_query(
    text: str,
    *,
    decision: SearchDecision,
    current_local_date: date | None,
) -> str:
    """Integrate a trusted year before the normal query bound is applied."""
    if (
        current_local_date is None
        or "date_scoped_external_fact" not in decision.reason_codes
        or "holiday_or_observance" not in decision.reason_codes
        or _EXPLICIT_CHINESE_YEAR.search(text) is not None
    ):
        return text
    match = _EXPLICIT_CHINESE_MONTH_DAY.search(text)
    if match is None:
        return text
    try:
        explicit_date = date(
            current_local_date.year,
            int(match.group("month")),
            int(match.group("day")),
        )
    except ValueError:
        return text
    anchored_date = (
        f"{explicit_date.year}年{explicit_date.month}月{explicit_date.day}日"
    )
    return f"{text[:match.start()]}{anchored_date}{text[match.end():]}"


def _freshness_for(
    user_text: str, *, temporal_question: bool = False,
) -> SearchFreshness | None:
    """Use only explicit, deterministic time wording; never infer dates from a clock."""
    text = user_text.casefold()
    if any(token in text for token in ("今天", "今日", "剛發布", "即時", "24 小時", "24小時", "today", "just released")):
        return SearchFreshness.DAY
    if any(token in text for token in ("本週", "最近幾天", "這週", "this week", "last week")):
        return SearchFreshness.WEEK
    if any(token in text for token in ("今年", "this year")):
        return SearchFreshness.YEAR
    if temporal_question or any(token in text for token in ("最近", "近期", "最新", "最新版本", "recent", "latest")):
        return SearchFreshness.MONTH
    return None
