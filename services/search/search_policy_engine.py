"""Deterministic search selection; no provider, tool, network, or model calls."""

import re
from datetime import datetime, timezone

from services.config_loader import ImageResearchSettings, SearchPolicySettings

from .models import SearchDecision, SearchMode, SearchOverride, SearchPolicyInput
from .lyric_identification import detect_lyric_identification


_EXPLICIT_SEARCH = ("搜尋", "查詢", "幫我查", "幫我找", "search", "look up")
_VERIFY = ("查證", "驗證", "核實", "確認一下", "verify", "fact check")
_SOURCE = ("來源", "出處", "source", "citation")
_CORRECTION = ("你錯了", "不是這樣", "更正", "你不對", "that is wrong")
_RECENT = ("現在", "目前", "今天", "今日", "最新", "最近", "剛發布", "當前", "current", "latest", "today", "recent")
_PRICE = ("價格", "售價", "多少錢", "費用", "price", "pricing", "cost")
_VERSION = ("版本", "更新", "發布", "release", "version", "update", "changelog")
_LAW = ("法律", "法規", "政策", "規定", "選舉", "總統", "市長", "law", "policy", "election")
_NEWS = ("新聞", "天氣", "比賽", "比分", "股價", "news", "weather", "score", "sports")
_HOLIDAY_OR_OBSERVANCE = (
    "節日", "节日", "紀念日", "纪念日", "holiday", "holidays",
    "observance", "observances",
)
_CREATIVE = ("寫一首", "創作", "故事", "詩", "翻譯", "改寫", "摘要", "translate", "rewrite", "summarize")
_IMAGE_IDENTIFICATION = ("這是什麼", "這是誰", "品牌", "型號", "版本", "錯誤碼", "logo", "辨識", "identify", "what is this", "who is this")
_INSUFFICIENT_QUERY = ("最新產品", "最新手機", "哪個版本", "latest product", "latest phone")
_PRODUCT_RELEASE_TIMING = (
    "推出", "發表", "發布", "上市", "開賣", "預計", "何時", "什麼時候",
    "最新", "最新消息", "新消息", "目前", "現在", "傳聞", "洩漏",
    "announce", "announced", "launch", "launched", "release", "released",
    "expected", "when", "latest", "current", "rumor", "rumour", "leak",
)
_MODEL_LIKE_ENTITY = re.compile(
    r"(?<![a-z0-9])(?:[a-z]+[\s._-]*\d+(?:[\s._-]*[a-z0-9]+)*|"
    r"\d+[a-z]+(?:[\s._-]*[a-z0-9]+)*)(?![a-z0-9])",
    re.IGNORECASE,
)
_DATE_ONLY_CURRENT_QUERY = re.compile(
    r"^(?:請問\s*|请问\s*)?(?:"
    r"(?:今天|今日)\s*(?:"
    r"(?:是\s*)?(?:幾|几)\s*月\s*(?:幾|几)\s*(?:日|號|号)|"
    r"日期(?:\s*是\s*(?:什麼|什么))?|"
    r"(?:是\s*)?(?:幾|几)\s*(?:號|号)|"
    r"(?:是\s*)?(?:星期|禮拜|礼拜)\s*(?:幾|几)"
    r")|"
    r"what\s+date\s+is\s+it\s+today|"
    r"what(?:'s|\s+is)\s+today'?s\s+date|"
    r"today'?s\s+date"
    r")$",
    re.IGNORECASE,
)
_CHINESE_CALENDAR_DATE = re.compile(
    r"(?:20\d{2}\s*年\s*)?"
    r"(?:1[0-2]|0?[1-9])\s*月\s*"
    r"(?:3[01]|[12]\d|0?[1-9])\s*(?:日|號|号)?"
)
_ISO_CALENDAR_DATE = re.compile(
    r"20\d{2}[-/](?:1[0-2]|0?[1-9])[-/]"
    r"(?:3[01]|[12]\d|0?[1-9])"
)
_ENGLISH_CALENDAR_DATE = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december)\s+"
    r"(?:3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)
_CURRENT_DATE_REFERENCE = ("今天", "今日", "today")


class SearchPolicyEngine:
    """Select a mode from bounded keywords and explicit transport metadata."""

    def __init__(
        self, settings: SearchPolicySettings,
        image_research_settings: ImageResearchSettings | None = None,
    ) -> None:
        self._settings = settings
        self._image_research_settings = image_research_settings

    def decide_image_research(
        self, user_text: str, *, image_count: int,
        is_reply_to_assistant: bool = False,
    ) -> object | None:
        """Expose the Phase 17D deterministic image intent without an LLM call."""
        if self._image_research_settings is None:
            return None
        from .image_research_policy import ImageResearchPolicy
        return ImageResearchPolicy(self._image_research_settings).decide(
            user_text, image_count=image_count,
            is_reply_to_assistant=is_reply_to_assistant,
        )

    def decide(
        self,
        value: SearchPolicyInput,
        *,
        override: SearchOverride = SearchOverride.DEFAULT,
    ) -> SearchDecision:
        if not isinstance(value, SearchPolicyInput):
            raise TypeError("value must be a SearchPolicyInput.")
        if not isinstance(override, SearchOverride):
            raise TypeError("override must be a SearchOverride.")
        if override is SearchOverride.DISABLE_SEARCH:
            return self._decision(SearchMode.NONE, ("search_disabled_by_handler",), (), "high", False, False)
        if override is SearchOverride.FORCE_SEARCH:
            clue_required = value.has_images and self._matches(text := value.user_text.casefold(), _IMAGE_IDENTIFICATION)
            return self._decision(
                SearchMode.REQUIRED,
                ("explicit_search_command",),
                ("handler_override",),
                "high",
                clue_required,
                True,
            )
        if not self._settings.automatic_detection_enabled:
            return self._decision(SearchMode.NONE, ("automatic_detection_disabled",), (), "high", False, False)

        text = value.user_text.casefold()
        lyric_identification = detect_lyric_identification(value.user_text)
        # A lyric fragment plus a source question is intrinsically a factual
        # lookup.  Handle it before ordinary keyword and stable-knowledge
        # branches, so wording such as "是哪首歌的歌詞" never needs "幫我查".
        if lyric_identification is not None:
            return self._decision(
                SearchMode.REQUIRED,
                ("lyric_identification", "exact_phrase_lookup"),
                ("lyric_fragment",),
                "high",
                False,
                False,
            )
        matched: list[str] = []
        reasons: list[str] = []
        explicit_search = value.is_explicit_search_command or self._matches(text, _EXPLICIT_SEARCH)
        verification = value.user_requested_verification or self._matches(text, _VERIFY)
        correction = value.is_reply_to_previous_assistant and (
            value.previous_assistant_answer_exists and self._matches(text, _CORRECTION)
        )
        if explicit_search:
            reasons.append("explicit_search_command" if value.is_explicit_search_command else "explicit_search_language")
            matched.append("explicit_search")
        if verification:
            reasons.append("explicit_verify_language")
            matched.append("verification")
        if self._matches(text, _SOURCE):
            reasons.append("explicit_source_request")
            matched.append("source_request")
        if correction and self._settings.force_search_on_correction_request:
            reasons.extend(("user_correction", "previous_answer_challenged"))
            matched.append("correction")
        if reasons:
            return self._decision(SearchMode.REQUIRED, tuple(_unique(reasons)), tuple(matched), "high", False, explicit_search)

        image_clue_needed = value.has_images and self._matches(text, _IMAGE_IDENTIFICATION)
        if image_clue_needed and self._settings.image_clue_extraction_enabled:
            return self._decision(
                SearchMode.REQUIRED,
                ("image_requires_external_identification",),
                ("image_identification",),
                "medium",
                True,
                False,
            )

        if self._matches(text, _CREATIVE):
            return self._decision(SearchMode.NONE, ("creative_request",), ("creative",), "high", False, False)

        model_like_entity = self._has_model_like_entity(text)
        if self._matches(text, _INSUFFICIENT_QUERY) and not model_like_entity:
            return self._decision(
                SearchMode.INSUFFICIENT_EVIDENCE,
                ("insufficient_search_clues",),
                ("ambiguous_time_sensitive_request",),
                "low",
                False,
                False,
            )

        if model_like_entity and self._matches(text, _PRODUCT_RELEASE_TIMING):
            return self._decision(
                SearchMode.REQUIRED,
                ("product_release_timing", "current_product_question"),
                ("model_like_entity", "release_timing"),
                "medium",
                False,
                False,
            )

        if (
            self._matches(text, _HOLIDAY_OR_OBSERVANCE)
            and self._has_calendar_date_reference(text)
        ):
            return self._decision(
                SearchMode.REQUIRED,
                ("date_scoped_external_fact", "holiday_or_observance"),
                ("calendar_date", "holiday_or_observance"),
                "high",
                False,
                False,
            )

        if self._is_date_only_current_query(text):
            return self._decision(
                SearchMode.NONE,
                ("trusted_current_local_date",),
                ("date_only_current_query",),
                "high",
                False,
                False,
            )

        timed: list[tuple[tuple[str, ...], str, str, bool]] = (
            (_RECENT, "recent_time_sensitive", "recent_time", self._settings.force_search_on_recent_time_terms),
            (_PRICE, "current_price", "price", self._settings.force_search_on_price_terms),
            (_VERSION, "current_version", "version", self._settings.force_search_on_version_terms),
            (_LAW, "law_or_policy", "law_policy", self._settings.force_search_on_law_policy_terms),
            (_NEWS, "current_news", "news", self._settings.force_search_on_news_terms),
        )
        for tokens, reason, signal, enabled in timed:
            if enabled and self._matches(text, tokens):
                return self._decision(SearchMode.REQUIRED, (reason,), (signal,), "medium", False, False)

        if self._settings.auto_search_on_unknown_entity and (
            value.user_claims_information_is_new or model_like_entity
        ):
            signal = "model_like_entity" if model_like_entity else "new_entity_claim"
            return self._decision(
                SearchMode.AUTO,
                ("unknown_entity",),
                (signal,),
                "low",
                False,
                False,
            )
        return self._decision(SearchMode.NONE, ("stable_general_knowledge",), (), "medium", False, False)

    @staticmethod
    def _matches(text: str, values: tuple[str, ...]) -> bool:
        return any(token in text for token in values)

    @staticmethod
    def _is_date_only_current_query(text: str) -> bool:
        normalized = re.sub(r"[?？!！。]+$", "", text.strip()).strip()
        return _DATE_ONLY_CURRENT_QUERY.fullmatch(normalized) is not None

    @classmethod
    def _has_calendar_date_reference(cls, text: str) -> bool:
        return (
            cls._matches(text, _CURRENT_DATE_REFERENCE)
            or _CHINESE_CALENDAR_DATE.search(text) is not None
            or _ISO_CALENDAR_DATE.search(text) is not None
            or _ENGLISH_CALENDAR_DATE.search(text) is not None
        )

    @staticmethod
    def _has_model_like_entity(text: str) -> bool:
        """Recognize generic alphanumeric product/version identifiers only.

        The expression requires both letters and digits, while permitting the
        spacing and punctuation variants commonly used for product models and
        software versions.  It intentionally contains no brands or models.
        """
        return _MODEL_LIKE_ENTITY.search(text) is not None

    @staticmethod
    def _decision(
        mode: SearchMode,
        reasons: tuple[str, ...],
        signals: tuple[str, ...],
        confidence: str,
        clue_required: bool,
        explicit: bool,
    ) -> SearchDecision:
        return SearchDecision(
            mode=mode,
            reason_codes=reasons,
            matched_signals=signals,
            confidence=confidence,
            image_clue_extraction_required=clue_required,
            user_explicitly_requested_search=explicit,
            generated_at_utc=datetime.now(timezone.utc),
        )


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))
