"""Deterministic admission policy for the Phase 17D image research path."""

from __future__ import annotations

from dataclasses import dataclass

from services.config_loader import ImageResearchSettings

from .models import ImageResearchIntent, SearchMode


@dataclass(frozen=True, slots=True)
class ImageResearchDecision:
    intent: ImageResearchIntent
    search_mode: SearchMode
    requires_visual_extraction: bool
    reason_code: str


class ImageResearchPolicy:
    """Classify image questions using stable wording only, never LLM inference."""

    def __init__(self, settings: ImageResearchSettings) -> None:
        self._settings = settings

    def references_image_entity(self, user_text: str) -> bool:
        """Return whether wording needs image evidence before identity claims.

        This is used only for no-image admission. It deliberately does not
        invoke a model or inspect message history.
        """
        if not isinstance(user_text, str) or not user_text.strip():
            return False
        text = _normalized(user_text)
        return _contains(
            text,
            (
                *_REQUIRED_IMAGE_VERIFICATION,
                *_REQUIRED_IMAGE_CURRENT,
                *_REQUIRED_IMAGE_IDENTIFICATION,
                *_IMAGE_IDENTITY_FALLBACK_TERMS,
                *_TRADITIONAL_CHINESE_VERIFICATION,
                *_TRADITIONAL_CHINESE_CURRENT,
                *_TRADITIONAL_CHINESE_IDENTIFICATION,
                *_TRADITIONAL_CHINESE_IDENTITY_FALLBACK,
            ),
        )

    def decide(self, user_text: str, *, image_count: int, is_reply_to_assistant: bool = False) -> ImageResearchDecision:
        if not isinstance(user_text, str) or not user_text.strip():
            raise ValueError("user_text must be non-blank.")
        if type(image_count) is not int or image_count < 0:
            raise ValueError("image_count must be non-negative.")
        if type(is_reply_to_assistant) is not bool:
            raise TypeError("is_reply_to_assistant must be a boolean.")
        if image_count == 0:
            return ImageResearchDecision(ImageResearchIntent.INSUFFICIENT, SearchMode.NONE, False, "no_images")
        text = _normalized(user_text)
        trigger = self._settings.trigger
        # Existence, authenticity, and named-entity questions are unsafe to
        # answer from model knowledge alone when an image might carry the only
        # current evidence. Keep these checks before visible-only intents.
        if trigger.force_on_verification_language and _contains(
            text, _REQUIRED_IMAGE_VERIFICATION
        ):
            return _research(ImageResearchIntent.VERIFICATION, "explicit_image_verification")
        if trigger.force_on_verification_language and _contains(
            text, _TRADITIONAL_CHINESE_VERIFICATION
        ):
            return _research(
                ImageResearchIntent.VERIFICATION,
                "traditional_chinese_verification",
            )
        if trigger.force_on_verification_language and _contains(text, _VERIFICATION):
            return _research(ImageResearchIntent.VERIFICATION, "verification_language")
        if trigger.force_on_current_product_questions and _contains(
            text, _REQUIRED_IMAGE_CURRENT
        ):
            return _research(
                ImageResearchIntent.CURRENT_ENTITY_RESEARCH,
                "explicit_current_image_entity",
            )
        if trigger.force_on_current_product_questions and _contains(
            text, _TRADITIONAL_CHINESE_CURRENT
        ):
            return _research(
                ImageResearchIntent.CURRENT_ENTITY_RESEARCH,
                "traditional_chinese_current_entity",
            )
        if trigger.force_on_current_product_questions and _contains(text, _CURRENT):
            return _research(ImageResearchIntent.CURRENT_ENTITY_RESEARCH, "current_entity_language")
        if trigger.force_on_explicit_new_entity_language and _contains(text, _NEW_ENTITY):
            return _research(ImageResearchIntent.CURRENT_ENTITY_RESEARCH, "new_entity_language")
        if trigger.force_on_news_screenshot_questions and _contains(text, _NEWS_SCREENSHOT):
            return _research(ImageResearchIntent.CURRENT_ENTITY_RESEARCH, "news_screenshot_language")
        if _contains(text, _REQUIRED_IMAGE_IDENTIFICATION):
            return _research(
                ImageResearchIntent.EXTERNAL_IDENTIFICATION,
                "explicit_image_entity_identification",
            )
        if _contains(text, _TRADITIONAL_CHINESE_IDENTIFICATION):
            return _research(
                ImageResearchIntent.EXTERNAL_IDENTIFICATION,
                "traditional_chinese_entity_identification",
            )
        if _comparison_question(text, image_count):
            return ImageResearchDecision(ImageResearchIntent.COMPARISON, SearchMode.AUTO, False, "multi_image_comparison")
        if trigger.allow_visible_only_questions_without_search and _contains(text, _TEXT_READING):
            return ImageResearchDecision(ImageResearchIntent.TEXT_READING, SearchMode.NONE, False, "visible_text_question")
        if trigger.allow_visible_only_questions_without_search and _contains(
            text, _TRADITIONAL_CHINESE_TEXT_READING
        ):
            return ImageResearchDecision(
                ImageResearchIntent.TEXT_READING,
                SearchMode.NONE,
                False,
                "traditional_chinese_visible_text",
            )
        if trigger.allow_visible_only_questions_without_search and _contains(text, _VISIBLE):
            return ImageResearchDecision(ImageResearchIntent.VISIBLE_DESCRIPTION, SearchMode.NONE, False, "visible_description_question")
        if trigger.allow_visible_only_questions_without_search and _contains(
            text, _TRADITIONAL_CHINESE_VISIBLE_DESCRIPTION
        ):
            return ImageResearchDecision(
                ImageResearchIntent.VISIBLE_DESCRIPTION,
                SearchMode.NONE,
                False,
                "traditional_chinese_visible_description",
            )
        if trigger.allow_visible_only_questions_without_search and _contains(text, _COMPONENT):
            return ImageResearchDecision(ImageResearchIntent.COMPONENT_INSPECTION, SearchMode.NONE, False, "visible_component_question")
        if trigger.force_on_software_ui_identification and _contains(text, _SOFTWARE_UI):
            return _research(ImageResearchIntent.EXTERNAL_IDENTIFICATION, "software_ui_identification")
        if trigger.force_on_model_or_version_identification and _contains(text, _MODEL_OR_VERSION):
            return _research(ImageResearchIntent.EXTERNAL_IDENTIFICATION, "model_or_version_identification")
        if _contains(text, _IDENTIFICATION):
            return _research(ImageResearchIntent.EXTERNAL_IDENTIFICATION, "external_identification")
        if _contains(text, _IMAGE_IDENTITY_FALLBACK_TERMS) or _contains(
            text, _TRADITIONAL_CHINESE_IDENTITY_FALLBACK
        ):
            return _research(
                ImageResearchIntent.EXTERNAL_IDENTIFICATION,
                "image_identity_fallback",
            )
        # With an actual image, leave unclassified wording on the safe visual
        # description path. ``INSUFFICIENT`` is reserved for no image or for a
        # later failed visual-evidence extraction, never as a route to a free
        # existence/authenticity judgement by the ordinary Qwen answer path.
        return ImageResearchDecision(
            ImageResearchIntent.VISIBLE_DESCRIPTION,
            SearchMode.NONE,
            False,
            "unclassified_image_question",
        )


def _research(intent: ImageResearchIntent, reason: str) -> ImageResearchDecision:
    return ImageResearchDecision(intent, SearchMode.REQUIRED, True, reason)


def _normalized(value: str) -> str:
    return " ".join(value.casefold().split())


def _contains(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


# Keep these phrases explicit and deterministic. They are evaluated only when
# ``image_count > 0``, so normal text-only questions retain their current route.
_REQUIRED_IMAGE_VERIFICATION = (
    "這是真的假的",
    "這是真的嗎",
    "這是假新聞嗎",
    "這個型號存在嗎",
    "真的有推出嗎",
    "幫我確認",
    "有這個東西嗎",
    "真的嗎",
    "假的嗎",
    "假新聞",
    "存在嗎",
    "有推出",
    "有這個",
    "是假的",
    "is this real",
    "is this fake",
    "fake news",
    "does this model exist",
    "does it exist",
    "was this released",
    "please confirm",
)
_REQUIRED_IMAGE_CURRENT = (
    "新出的",
    "新角色",
    "新推出",
    "最新推出",
    "剛推出",
    "剛發布",
    "最近出的",
    "最新版本",
    "新產品",
    "最新角色",
    "new character",
    "newly released",
    "latest version",
)
_REQUIRED_IMAGE_IDENTIFICATION = (
    "這是哪個型號",
    "這是什麼產品",
    "這是哪個遊戲角色",
    "來自哪個遊戲",
    "幫我查查看",
    "這是什麼顯卡",
    "哪個型號",
    "什麼型號",
    "什麼產品",
    "遊戲角色",
    "哪個遊戲",
    "來自哪個",
    "查查看",
    "顯卡",
    "which model is this",
    "what product is this",
    "which game character",
    "which game is this from",
    "please look it up",
    "what graphics card is this",
)
_IMAGE_IDENTITY_FALLBACK_TERMS = (
    "這是什麼",
    "這是誰",
    "這是哪個",
    "哪個遊戲",
    "哪款遊戲",
    "哪個角色",
    "什麼角色",
    "角色叫什麼",
    "來自什麼遊戲",
    "出自哪個遊戲",
    "幫我辨識",
    "幫我認一下",
    "幫我找看看",
    "查查看是哪個",
    "這是哪款顯卡",
    "這是哪張顯卡",
)

# These precise UTF-8 Traditional Chinese rules define the Phase 17D safety
# boundary.  They remain separate from legacy compatibility phrases above so
# the user-facing policy is easy to audit.
_TRADITIONAL_CHINESE_VERIFICATION = (
    "這是真的假的",
    "這是真的嗎",
    "這是假新聞嗎",
    "這個型號存在嗎",
    "真的有推出嗎",
    "查證",
    "確認一下",
    "重新查",
    "重新辨識",
    "你剛才認錯",
    "之前辨識錯",
    "你確定嗎",
    "幫我確認",
    "有這個東西嗎",
)
_TRADITIONAL_CHINESE_CURRENT = (
    "新出的",
    "新角色",
    "新推出",
    "最新推出",
    "剛推出",
    "剛發布",
    "最近出的",
    "最新版本",
    "新產品",
    "最新角色",
)
_TRADITIONAL_CHINESE_IDENTIFICATION = (
    "這是什麼",
    "這是誰",
    "這是哪個",
    "哪個遊戲",
    "哪款遊戲",
    "哪個角色",
    "什麼角色",
    "角色叫什麼",
    "來自什麼遊戲",
    "出自哪個遊戲",
    "幫我辨識",
    "幫我認一下",
    "幫我找看看",
    "幫我查查看",
    "查查看是哪個",
    "查看看是哪個",
    "什麼型號",
    "哪個型號",
    "這是哪款顯卡",
    "這是哪張顯卡",
)
_TRADITIONAL_CHINESE_IDENTITY_FALLBACK = (
    "遊戲角色",
    "顯卡",
    "型號",
    "產品",
    "角色",
    "遊戲",
)
_TRADITIONAL_CHINESE_TEXT_READING = (
    "幫我看圖片上寫什麼",
    "圖片上寫什麼",
    "看圖片上寫什麼",
)
_TRADITIONAL_CHINESE_VISIBLE_DESCRIPTION = (
    "描述一下這張圖",
    "描述這張圖",
)


def _comparison_question(text: str, image_count: int) -> bool:
    return image_count >= 2 and _contains(text, ("比較", "差別", "是否同一", "是不是同一", "compare", "same model", "difference"))


_VERIFICATION = ("重新查證", "重新驗證", "辨識錯", "你剛才", "verify", "re-check", "check again")
_CURRENT = ("剛發布", "新發布", "最新", "現行", "當前價格", "current price", "latest", "just released", "newly released")
_NEW_ENTITY = ("新產品", "新型號", "新 ui", "新介面", "new product", "new model", "new ui")
_NEWS_SCREENSHOT = ("新聞截圖", "這則新聞", "news screenshot", "news headline")
_TEXT_READING = ("寫什麼", "文字", "讀取", "不要搜尋", "only read", "read the text", "what does it say")
_COMPONENT = ("零件", "接線", "接口", "位置", "數量", "哪裡", "component", "port", "connector", "wire")
_VISIBLE = ("有什麼", "看得到", "可見", "描述這張", "what is in", "describe this image", "visible")
_SOFTWARE_UI = ("軟體", "介面", "app", "software", "ui", "畫面")
_MODEL_OR_VERSION = ("哪個型號", "型號", "版本", "model", "version")
_IDENTIFICATION = ("這是什麼", "辨識", "產品", "品牌", "地點", "活動", "identify", "what is this", "which product")
