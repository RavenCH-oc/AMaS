"""Deterministic-first policy for deciding whether external research is needed."""

from __future__ import annotations

import logging
import re
from datetime import date

from .classifier import SearchDecisionClassifier, SearchDecisionClassifierResult
from .errors import (
    RequiredSearchQueryResolutionError,
    SearchDecisionClassifierError,
    SearchDecisionClassifierFailure,
)
from .models import (
    STANDALONE_QUERY_MAX_CHARS,
    DecisionSource,
    ResearchFreshness,
    SearchDecision,
    SearchDecisionClassifierInput,
    SearchDecisionInput,
    SearchDecisionMode,
    SearchDecisionOverride,
    SearchDecisionReason,
    SourcePreference,
)

logger = logging.getLogger(__name__)

_PUNCTUATION = " 　!?！？。.,，;；:："
_EXPLICIT_SEARCH = re.compile(
    r"^(?:請\s*)?(?:幫我\s*)?(?:搜尋|查一下|查找|查詢|查|找一下|幫我找|search(?:\s+for)?|look\s+up)(?:\s+|[：:，,])?",
    re.IGNORECASE,
)
_EXPLICIT_VERIFICATION = re.compile(
    r"(?:核實|查證|驗證|事實查核|fact[ -]?check|verify|(?:給我|提供).{0,20}(?:來源|引用)|(?:來源|citation|source).{0,8}(?:給我|提供|列出))",
    re.IGNORECASE,
)
_REFERENTIAL = re.compile(
    r"\b(?:it|this|that|they|them|its|these|those)\b|"
    r"(?<!其)[它他她]|(?:這個|那個|這台|那台|這款|那款|這項|那項|該項|該法規|上述)",
    re.IGNORECASE,
)
_CURRENT_MARKER = re.compile(
    r"(?:目前|現在|最新|當前|即時|今天|今日|recent|current|currently|latest|live|today|now)",
    re.IGNORECASE,
)
_OBSERVANCE_INTENT = re.compile(
    r"(?:節日|假日|紀念日|什麼節(?:日)?|holiday|observance)",
    re.IGNORECASE,
)
_CALENDAR_DATE = re.compile(
    r"(?<!\d)(?:"
    r"(?P<slash_year>\d{4})[/-](?P<slash_year_month>\d{1,2})[/-]"
    r"(?P<slash_year_day>\d{1,2})|"
    r"(?P<chinese_year>\d{4})年(?P<chinese_year_month>\d{1,2})月"
    r"(?P<chinese_year_day>\d{1,2})日?|"
    r"(?<![/-])(?P<month>\d{1,2})[/-](?P<day>\d{1,2})|"
    r"(?<!年)(?P<chinese_month>\d{1,2})月(?P<chinese_day>\d{1,2})日?"
    r")(?!\d)"
)


class SearchDecisionPolicy:
    def __init__(self, classifier: SearchDecisionClassifier) -> None:
        if not isinstance(classifier, SearchDecisionClassifier):
            raise TypeError("classifier must implement SearchDecisionClassifier")
        self._classifier = classifier

    async def decide(self, decision_input: SearchDecisionInput) -> SearchDecision:
        if not isinstance(decision_input, SearchDecisionInput):
            raise TypeError("decision_input must be a SearchDecisionInput")
        text = decision_input.current_text

        if decision_input.override is SearchDecisionOverride.DISABLE_SEARCH:
            return self._complete(
                self._no_search(SearchDecisionReason.OVERRIDE_DISABLE_SEARCH)
            )

        holiday_date = _resolved_holiday_date(text, decision_input.trusted_date.year)
        explicit_reason = self._required_reason(text, holiday_date)
        if decision_input.override is SearchDecisionOverride.FORCE_SEARCH:
            return self._complete(
                await self._required_decision(
                    decision_input,
                    SearchDecisionReason.OVERRIDE_FORCE_SEARCH,
                    candidate=self._standalone_candidate(
                        text,
                        SearchDecisionReason.OVERRIDE_FORCE_SEARCH,
                        holiday_date=holiday_date,
                    ),
                )
            )
        if explicit_reason is not None:
            candidate = self._standalone_candidate(
                text, explicit_reason, holiday_date=holiday_date
            )
            return self._complete(
                await self._required_decision(
                    decision_input,
                    explicit_reason,
                    candidate=candidate,
                )
            )

        hard_no_reason = self._hard_no_reason(text)
        if hard_no_reason is not None:
            return self._complete(self._no_search(hard_no_reason))

        return self._complete(await self._classify_ambiguous(decision_input))

    async def _required_decision(
        self,
        decision_input: SearchDecisionInput,
        reason: SearchDecisionReason,
        *,
        candidate: str,
    ) -> SearchDecision:
        if not self._is_referential(candidate):
            return SearchDecision(
                mode=SearchDecisionMode.SEARCH_REQUIRED,
                standalone_query=candidate,
                freshness=self._freshness_for(decision_input.current_text),
                source_preference=(
                    SourcePreference.OFFICIAL_PREFERRED
                    if reason
                    in {
                        SearchDecisionReason.EXPLICIT_VERIFICATION,
                        SearchDecisionReason.CURRENT_LAW_POLICY,
                        SearchDecisionReason.HOLIDAY_CALENDAR_DATE,
                    }
                    else SourcePreference.GENERAL
                ),
                reason_codes=(reason,),
                confidence=None,
                decision_source=DecisionSource.DETERMINISTIC,
            )
        if decision_input.selected_reply is None and not decision_input.recent_context:
            raise RequiredSearchQueryResolutionError("missing_context")
        try:
            result = await self._classifier.classify(
                SearchDecisionClassifierInput.from_decision_input(
                    decision_input, forced_mode=SearchDecisionMode.SEARCH_REQUIRED
                )
            )
        except SearchDecisionClassifierError:
            raise RequiredSearchQueryResolutionError("classifier_failure") from None
        if result.mode is not SearchDecisionMode.SEARCH_REQUIRED:
            raise RequiredSearchQueryResolutionError("classifier_downgrade")
        if result.standalone_query is None or self._is_referential(result.standalone_query):
            raise RequiredSearchQueryResolutionError("classifier_unresolved")
        reasons = tuple(
            dict.fromkeys((*result.reason_codes, SearchDecisionReason.REFERENTIAL_QUERY_RESOLVED))
        )
        return self._decision_from_classifier(result, reason_codes=reasons)

    async def _classify_ambiguous(
        self, decision_input: SearchDecisionInput
    ) -> SearchDecision:
        try:
            result = await self._classifier.classify(
                SearchDecisionClassifierInput.from_decision_input(decision_input)
            )
        except SearchDecisionClassifierError as error:
            reason = (
                SearchDecisionReason.INVALID_CLASSIFIER_OUTPUT_FALLBACK
                if error.failure
                in {
                    SearchDecisionClassifierFailure.EMPTY_RESPONSE,
                    SearchDecisionClassifierFailure.INVALID_OUTPUT,
                }
                else SearchDecisionReason.CLASSIFIER_FAILURE_FALLBACK
            )
            return self._classifier_fallback(reason)
        if result.mode in {
            SearchDecisionMode.SEARCH_PREFERRED,
            SearchDecisionMode.SEARCH_REQUIRED,
        }:
            current_is_referential = self._is_referential(decision_input.current_text)
            if not current_is_referential:
                if len(decision_input.current_text) <= STANDALONE_QUERY_MAX_CHARS:
                    return self._decision_from_classifier(
                        result,
                        standalone_query=decision_input.current_text,
                    )
            elif (
                result.standalone_query is not None
                and self._is_referential(result.standalone_query)
            ):
                return self._classifier_fallback(
                    SearchDecisionReason.INVALID_CLASSIFIER_OUTPUT_FALLBACK
                )
        return self._decision_from_classifier(result)

    @staticmethod
    def _decision_from_classifier(
        result: SearchDecisionClassifierResult,
        *,
        reason_codes: tuple[SearchDecisionReason, ...] | None = None,
        standalone_query: str | None = None,
    ) -> SearchDecision:
        return SearchDecision(
            mode=result.mode,
            standalone_query=standalone_query or result.standalone_query,
            freshness=result.freshness,
            source_preference=result.source_preference,
            reason_codes=reason_codes or result.reason_codes,
            confidence=result.confidence,
            decision_source=DecisionSource.CLASSIFIER,
        )

    @staticmethod
    def _classifier_fallback(reason: SearchDecisionReason) -> SearchDecision:
        return SearchDecision(
            mode=SearchDecisionMode.NO_SEARCH,
            standalone_query=None,
            freshness=ResearchFreshness.NONE,
            source_preference=SourcePreference.GENERAL,
            reason_codes=(reason,),
            confidence=None,
            decision_source=DecisionSource.FALLBACK,
        )

    @staticmethod
    def _no_search(reason: SearchDecisionReason) -> SearchDecision:
        return SearchDecision(
            mode=SearchDecisionMode.NO_SEARCH,
            standalone_query=None,
            freshness=ResearchFreshness.NONE,
            source_preference=SourcePreference.GENERAL,
            reason_codes=(reason,),
            confidence=None,
            decision_source=DecisionSource.DETERMINISTIC,
        )

    @staticmethod
    def _complete(decision: SearchDecision) -> SearchDecision:
        logger.info(
            "event=search_decision_completed mode=%s source=%s reasons=%s.",
            decision.mode.value,
            decision.decision_source.value,
            ",".join(reason.value for reason in decision.reason_codes),
        )
        return decision

    @staticmethod
    def _standalone_candidate(
        text: str,
        reason: SearchDecisionReason,
        *,
        holiday_date: date | None = None,
    ) -> str:
        if holiday_date is not None:
            return f"{holiday_date.isoformat()} 節日 紀念日"
        if reason is SearchDecisionReason.EXPLICIT_SEARCH:
            candidate = _EXPLICIT_SEARCH.sub("", text, count=1).strip(_PUNCTUATION)
            return candidate or text
        return text

    @staticmethod
    def _is_referential(candidate: str) -> bool:
        return _REFERENTIAL.search(candidate) is not None

    @staticmethod
    def _freshness_for(text: str) -> ResearchFreshness:
        return ResearchFreshness.CURRENT if _CURRENT_MARKER.search(text) else ResearchFreshness.RECENT

    @staticmethod
    def _required_reason(
        text: str, holiday_date: date | None = None
    ) -> SearchDecisionReason | None:
        lowered = text.casefold()
        if _EXPLICIT_VERIFICATION.search(text):
            return SearchDecisionReason.EXPLICIT_VERIFICATION
        if _EXPLICIT_SEARCH.search(text):
            return SearchDecisionReason.EXPLICIT_SEARCH
        if holiday_date is not None:
            return SearchDecisionReason.HOLIDAY_CALENDAR_DATE
        if re.search(r"(?:天氣|weather)", lowered) and _has_specific_subject(
            lowered, ("天氣", "weather", "今天", "今日", "現在", "目前", "如何", "how", "is")
        ):
            return SearchDecisionReason.CURRENT_WEATHER
        if re.search(r"(?:價格|多少錢|市價|price|cost)", lowered) and _has_specific_subject(
            lowered, ("價格", "多少錢", "市價", "price", "cost", "現在", "目前", "current", "now")
        ):
            return SearchDecisionReason.CURRENT_PRICE
        if _CURRENT_MARKER.search(text) and re.search(
            r"(?:版本|穩定版|發布狀態|version|release|status)", lowered
        ) and _has_specific_subject(lowered, ("版本", "穩定版", "發布狀態", "version", "release", "status", "最新", "目前", "current", "latest")):
            return SearchDecisionReason.CURRENT_VERSION_STATUS
        if _CURRENT_MARKER.search(text) and re.search(
            r"(?:法規|法律|政策|regulation|law|policy)", lowered
        ) and _has_specific_subject(lowered, ("法規", "法律", "政策", "regulation", "law", "policy", "目前", "現行", "current")):
            return SearchDecisionReason.CURRENT_LAW_POLICY
        if _CURRENT_MARKER.search(text) and re.search(
            r"(?:新聞|消息|比分|選舉|任職|news|score|election|office)", lowered
        ) and _has_specific_subject(lowered, ("新聞", "消息", "比分", "選舉", "任職", "news", "score", "election", "office", "最新", "目前", "live", "current")):
            return SearchDecisionReason.CURRENT_NEWS_OR_LIVE_EVENT
        if re.search(r"(?:假日|節日|holiday)", lowered) and re.search(
            r"(?:日期|哪天|哪一天|幾號|date|when)", lowered
        ):
            return SearchDecisionReason.HOLIDAY_CALENDAR_DATE
        return None

    @staticmethod
    def _hard_no_reason(text: str) -> SearchDecisionReason | None:
        normalized = text.casefold().strip(_PUNCTUATION)
        if re.fullmatch(
            r"(?:今天(?:是)?(?:幾號|幾月幾日)|今日(?:是)?(?:幾號|幾月幾日)|what(?:'s| is) the date today|what date is it today)",
            normalized,
        ):
            return SearchDecisionReason.TRUSTED_DATE_ONLY
        if normalized in {
            "你今天過得如何",
            "你今天好嗎",
            "今天心情怎麼樣",
            "how are you today",
            "how's your day",
        }:
            return SearchDecisionReason.SOCIAL_SMALL_TALK
        if re.match(
            r"^(?:請\s*)?(?:翻譯|把.+翻成|重寫|改寫|摘要|總結|格式化|寫一首|寫一個|創作|"
            r"translate|rewrite|summari[sz]e|format|write (?:a|an) (?:poem|story))",
            normalized,
            re.IGNORECASE,
        ):
            return SearchDecisionReason.TRANSFORMATIVE_TASK
        return None


def _has_specific_subject(text: str, removable_terms: tuple[str, ...]) -> bool:
    remainder = text
    for term in removable_terms:
        remainder = remainder.replace(term, " ")
    remainder = re.sub(r"[\s\W_]+", "", remainder, flags=re.UNICODE)
    if not remainder:
        return False
    return not bool(re.fullmatch(r"(?:它|他|她|這個|那個|this|that|it)", remainder, re.IGNORECASE))


def _resolved_holiday_date(text: str, trusted_year: int) -> date | None:
    if _OBSERVANCE_INTENT.search(text) is None:
        return None
    for match in _CALENDAR_DATE.finditer(text):
        if match.group("slash_year") is not None:
            year = int(match.group("slash_year"))
            month = int(match.group("slash_year_month"))
            day = int(match.group("slash_year_day"))
        elif match.group("chinese_year") is not None:
            year = int(match.group("chinese_year"))
            month = int(match.group("chinese_year_month"))
            day = int(match.group("chinese_year_day"))
        elif match.group("month") is not None:
            year = trusted_year
            month = int(match.group("month"))
            day = int(match.group("day"))
        else:
            year = trusted_year
            month = int(match.group("chinese_month"))
            day = int(match.group("chinese_day"))
        try:
            return date(year, month, day)
        except ValueError:
            continue
    return None
