"""Deterministic temporal assessment for ordinary web-search evidence only."""

from __future__ import annotations

import calendar
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime, timezone

from .models import SearchResultItem, SourceType
from .temporal_types import DateConfidence, TemporalStatus


_CURRENT_QUESTION_TERMS = (
    "目前", "現在", "今天", "今日", "最新", "最新消息", "何時推出", "預計推出",
    "上市時間", "發布時間", "推出", "發表", "發布", "上市", "開賣",
    "預計", "何時", "什麼時候", "傳聞", "洩漏",
    "current", "latest", "today", "when", "launch", "release", "announced",
    "expected", "rumor", "rumour", "leak",
)
_PREDICTION_MARKERS = (
    "預計", "预计", "將於", "将于", "預定", "预计于", "可能於", "可能于",
    "expected", "scheduled", "planned", "will launch", "will release",
)
_CHINESE_DATE = re.compile(
    r"(?P<year>20\d{2})\s*年\s*(?P<month>1[0-2]|0?[1-9])\s*月"
    r"(?:\s*(?P<day>3[01]|[12]\d|0?[1-9])\s*[日號])?"
)
_ISO_DATE = re.compile(r"(?P<year>20\d{2})[-/](?P<month>1[0-2]|0?[1-9])[-/](?P<day>3[01]|[12]\d|0?[1-9])")


@dataclass(frozen=True, slots=True)
class TemporalEvidenceAssessment:
    """Derived metadata for one result; never persisted with conversation state."""

    published_at: datetime | None
    updated_at: datetime | None
    date_confidence: DateConfidence
    age_days: int | None
    temporal_status: TemporalStatus
    expired_prediction_date: date | None = None


@dataclass(frozen=True, slots=True)
class TemporalEvidenceSummary:
    """Content-free aggregate values safe to put in normal application logs."""

    is_current_question: bool
    dated_source_count: int
    undated_source_count: int
    recent_source_count: int
    old_source_count: int
    expired_prediction_count: int
    followup_temporal_query_count: int
    newest_source_age_days: int | None
    only_stale_sources: bool


class TemporalEvidencePolicy:
    """Assess dates and order current-question sources without model judgement."""

    def __init__(self, *, now_provider: Callable[[], datetime] | None = None) -> None:
        self._now_provider = now_provider or (lambda: datetime.now(timezone.utc))

    @staticmethod
    def is_current_question(user_text: str) -> bool:
        if not isinstance(user_text, str):
            raise TypeError("user_text must be a string.")
        text = user_text.casefold()
        return any(term in text for term in _CURRENT_QUESTION_TERMS)

    def build_followup_query(
        self,
        user_text: str,
        *,
        current_local_date: date | None = None,
    ) -> str:
        """Build one bounded, content-preserving query for post-prediction updates."""
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("user_text must be non-blank.")
        if current_local_date is not None and type(current_local_date) is not date:
            raise TypeError("current_local_date must be a date or None.")
        date_scope = ""
        if current_local_date is not None:
            if self.has_today_reference(user_text):
                date_scope = (
                    f"{current_local_date.year}年{current_local_date.month}月"
                    f"{current_local_date.day}日 "
                )
            else:
                date_scope = (
                    f"{current_local_date.year}年{current_local_date.month}月 "
                )
        return (
            f"{user_text.strip()} {date_scope}"
            "最新 目前 更新 官方公告 是否推出 是否發布 延期 取消"
        )

    @staticmethod
    def has_today_reference(user_text: str) -> bool:
        if not isinstance(user_text, str):
            raise TypeError("user_text must be a string.")
        text = user_text.casefold()
        return any(term in text for term in ("今天", "今日", "today"))

    def assess(self, item: SearchResultItem) -> TemporalEvidenceAssessment:
        if not isinstance(item, SearchResultItem):
            raise TypeError("item must be a SearchResultItem.")
        today = self._now().date()
        prediction_date = _expired_prediction_date(
            f"{item.title}\n{item.snippet}", today
        )
        anchor = item.updated_at or item.published_at
        age_days = max(0, (today - anchor.date()).days) if anchor is not None else None
        if prediction_date is not None:
            status = TemporalStatus.EXPIRED_PREDICTION
            confidence = DateConfidence.EXPLICIT_PREDICTION_TEXT
        elif anchor is None:
            status = TemporalStatus.UNDATED
            confidence = DateConfidence.UNAVAILABLE
        elif age_days <= 30:
            status = TemporalStatus.CURRENT
            confidence = DateConfidence.METADATA
        elif age_days <= 90:
            status = TemporalStatus.RECENT
            confidence = DateConfidence.METADATA
        else:
            status = TemporalStatus.OLD
            confidence = DateConfidence.METADATA
        return TemporalEvidenceAssessment(
            published_at=item.published_at,
            updated_at=item.updated_at,
            date_confidence=confidence,
            age_days=age_days,
            temporal_status=status,
            expired_prediction_date=prediction_date,
        )

    def order(
        self,
        items: Iterable[SearchResultItem],
        *,
        is_current_question: bool,
    ) -> tuple[tuple[SearchResultItem, TemporalEvidenceAssessment], ...]:
        assessed = tuple((item, self.assess(item)) for item in items)
        if not is_current_question:
            return assessed
        return tuple(sorted(
            assessed,
            key=lambda value: (
                -_temporal_weight(value[1].temporal_status),
                -_source_quality_weight(value[0].source_type),
                value[0].rank,
                value[0].source_domain,
            ),
        ))

    def summarize(
        self,
        assessments: Iterable[TemporalEvidenceAssessment],
        *,
        is_current_question: bool,
        followup_temporal_query_count: int,
    ) -> TemporalEvidenceSummary:
        values = tuple(assessments)
        dated = tuple(item for item in values if item.age_days is not None)
        recent_count = sum(
            item.temporal_status in {TemporalStatus.CURRENT, TemporalStatus.RECENT}
            for item in values
        )
        old_count = sum(item.temporal_status is TemporalStatus.OLD for item in values)
        expired_count = sum(
            item.temporal_status is TemporalStatus.EXPIRED_PREDICTION
            for item in values
        )
        newest_age = min((item.age_days for item in dated), default=None)
        only_stale = (
            is_current_question
            and bool(values)
            and bool(dated)
            and recent_count == 0
            and old_count + expired_count > 0
        )
        return TemporalEvidenceSummary(
            is_current_question=is_current_question,
            dated_source_count=len(dated),
            undated_source_count=sum(item.age_days is None for item in values),
            recent_source_count=recent_count,
            old_source_count=old_count,
            expired_prediction_count=expired_count,
            followup_temporal_query_count=followup_temporal_query_count,
            newest_source_age_days=newest_age,
            only_stale_sources=only_stale,
        )

    def _now(self) -> datetime:
        value = self._now_provider()
        if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("now_provider must return a timezone-aware datetime.")
        return value.astimezone(timezone.utc)


def _expired_prediction_date(text: str, today: date) -> date | None:
    normalized = " ".join(text.casefold().split())
    matches: list[date] = []
    for expression, default_to_month_end in ((_CHINESE_DATE, True), (_ISO_DATE, False)):
        for match in expression.finditer(normalized):
            window = normalized[max(0, match.start() - 72):match.end() + 40]
            if not any(marker in window for marker in _PREDICTION_MARKERS):
                continue
            year = int(match.group("year"))
            month = int(match.group("month"))
            day_group = match.groupdict().get("day")
            day = int(day_group) if day_group else (
                calendar.monthrange(year, month)[1] if default_to_month_end else 1
            )
            try:
                event_date = date(year, month, day)
            except ValueError:
                continue
            if event_date < today:
                matches.append(event_date)
    return max(matches) if matches else None


def _temporal_weight(status: TemporalStatus) -> int:
    return {
        TemporalStatus.CURRENT: 5,
        TemporalStatus.RECENT: 4,
        TemporalStatus.UNDATED: 3,
        TemporalStatus.OLD: 2,
        TemporalStatus.EXPIRED_PREDICTION: 1,
    }[status]


def _source_quality_weight(source_type: SourceType) -> int:
    return {
        SourceType.OFFICIAL: 7,
        SourceType.GOVERNMENT: 7,
        SourceType.PRIMARY: 6,
        SourceType.DOCUMENTATION: 6,
        SourceType.ACADEMIC: 6,
        SourceType.NEWS: 5,
        SourceType.COMMERCIAL: 4,
        SourceType.UNKNOWN: 3,
        SourceType.COMMUNITY: 2,
    }[source_type]
