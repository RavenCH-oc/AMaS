"""Immutable public-safe metadata for non-command AMaS capabilities."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class UserHelpTopic(str, Enum):
    GETTING_STARTED = "getting-started"
    COMMANDS = "commands"
    CHAT = "chat"
    IMAGES = "images"
    SEARCH = "search"
    MEMORY = "memory"
    RESONANCE = "resonance"
    LIMITS_PRIVACY = "limits-privacy"


@dataclass(frozen=True, slots=True)
class UserFeatureMetadata:
    """One documentation-only, outcome-level public capability record."""

    feature_id: str
    topic: UserHelpTopic
    title: str
    summary: str
    details: tuple[str, ...]
    limitations: tuple[str, ...]
    privacy_note: str
    related_command_paths: tuple[str, ...] = ()


SAFE_USER_FEATURE_IDS = frozenset(
    {
        "name_triggered_invocation",
        "reply_to_bot",
        "ambient_context_loading",
        "current_message_image_understanding",
        "reply_image_attachment_loading",
        "ordinary_text_chat",
        "character_experience",
        "web_text_search",
        "image_research_search",
        "citations_source_synthesis",
        "durable_memory_context",
        "conversation_summarization",
        "prompt_context_budget",
        "self_resonance",
        "usage_quota_rate_limits",
    }
)


USER_FEATURE_METADATA: tuple[UserFeatureMetadata, ...] = (
    UserFeatureMetadata(
        "name_triggered_invocation",
        UserHelpTopic.GETTING_STARTED,
        "用名稱開始對話",
        "在訊息中叫 AMaS 或 @ 她，即可開始對話。",
        ("請直接說明你想討論、整理或詢問的內容。",),
        ("可用性與回覆內容會依當下服務狀況而異。",),
        "你的對話會依記憶設定處理；詳見「記憶」。",
    ),
    UserFeatureMetadata(
        "reply_to_bot",
        UserHelpTopic.GETTING_STARTED,
        "直接回覆 AMaS",
        "直接回覆 AMaS 的訊息，也可以延續對話。",
        ("回覆時請保留足夠上下文，讓 AMaS 理解你的問題。",),
        ("若原訊息或附件已不可取得，部分參考內容可能無法使用。",),
        "回覆內容會作為本次對話的上下文使用。",
    ),
    UserFeatureMetadata(
        "ambient_context_loading",
        UserHelpTopic.CHAT,
        "近期對話脈絡",
        "AMaS 可在本次回覆時參考近期公開對話脈絡。",
        ("這有助於減少重複說明與維持話題連續性。",),
        ("脈絡是否可用會依對話情況與設定而異。",),
        "近期脈絡是本次提示用的暫時資訊，不會獨立成為對話歷史。",
    ),
    UserFeatureMetadata(
        "current_message_image_understanding",
        UserHelpTopic.IMAGES,
        "理解目前上傳的圖片",
        "可在目前訊息附上符合限制的圖片，讓 AMaS 協助理解可見內容。",
        ("可搭配文字說明你希望辨識、比較或解釋的重點。",),
        ("圖片格式、大小與可用性限制可能使請求無法完成。",),
        "目前上傳的圖片位元組不會寫入正式對話記憶。",
    ),
    UserFeatureMetadata(
        "reply_image_attachment_loading",
        UserHelpTopic.IMAGES,
        "參考回覆中的圖片",
        "回覆含有圖片的訊息時，AMaS 可在圖片仍可取得時參考它。",
        ("重新上傳圖片可提供最穩定的辨識結果。",),
        ("若原始圖片已無法取得，請重新上傳。",),
        "回覆圖片僅用於當前請求，不會成為正式對話記憶。",
    ),
    UserFeatureMetadata(
        "ordinary_text_chat",
        UserHelpTopic.CHAT,
        "一般文字對話",
        "AMaS 可協助日常對話、整理想法與回答問題。",
        ("清楚說明目標、背景與期待格式通常會得到更合適的回覆。",),
        ("服務可用性與請求限制可能影響是否能立即回覆。",),
        "正式對話文字可能依設定保留為記憶。",
    ),
    UserFeatureMetadata(
        "character_experience",
        UserHelpTopic.CHAT,
        "Character 體驗",
        "AMaS 會以目前可用的角色互動方式回應你。",
        ("你可以自然地說明想要的語氣、情境或協助方式。",),
        ("實際回覆會依當下可用能力與請求內容而異。",),
        "角色互動不會要求你提供額外私人資料。",
    ),
    UserFeatureMetadata(
        "web_text_search",
        UserHelpTopic.SEARCH,
        "網路文字搜尋",
        "使用 /search 可明確要求進行網路搜尋並整理可用證據。",
        ("可提供具體問題、關鍵字與你在意的時間或地區範圍。",),
        ("搜尋服務或證據不足時，AMaS 可能無法完成或會保留不確定性。",),
        "搜尋請求會依一般對話與使用量規則處理。",
        ("/search",),
    ),
    UserFeatureMetadata(
        "image_research_search",
        UserHelpTopic.SEARCH,
        "圖片研究與搜尋",
        "在支援且可用時，AMaS 可結合圖片線索協助研究與搜尋。",
        ("搭配可見特徵、地點或想確認的問題會更有幫助。",),
        ("圖片品質、可用來源與證據強度可能限制結果。",),
        "圖片本身不會寫入正式對話記憶。",
        ("/search",),
    ),
    UserFeatureMetadata(
        "citations_source_synthesis",
        UserHelpTopic.SEARCH,
        "來源與證據整理",
        "AMaS 可在有足夠證據時整理來源並說明結論的限制。",
        ("你可以要求比較來源、區分已知與不確定部分。",),
        ("沒有足夠可靠證據時，不會保證給出確定結論。",),
        "來源整理不會公開你的私人對話內容。",
        ("/search",),
    ),
    UserFeatureMetadata(
        "durable_memory_context",
        UserHelpTopic.MEMORY,
        "對話記憶",
        "正式對話文字與摘要可依設定保留，協助後續對話延續。",
        ("你可以在對話中補充或更正先前的資訊。",),
        ("記憶是否啟用與可用性會依服務設定而異。",),
        "上傳圖片位元組不會寫入正式對話記憶。",
    ),
    UserFeatureMetadata(
        "conversation_summarization",
        UserHelpTopic.MEMORY,
        "對話摘要",
        "較長的正式對話可使用摘要保留重要脈絡。",
        ("摘要用於協助延續話題與降低重複說明。",),
        ("摘要可能不包含每一個細節；重要內容可再次說明。",),
        "摘要與正式對話文字遵循相同的記憶處理方式。",
    ),
    UserFeatureMetadata(
        "prompt_context_budget",
        UserHelpTopic.MEMORY,
        "脈絡長度管理",
        "AMaS 會優先保留較新的相關對話脈絡。",
        ("若對話很長，請重新說明最重要的目標或限制。",),
        ("過長脈絡可能無法完整帶入本次回覆。",),
        "脈絡管理不會另外公開你的對話內容。",
    ),
    UserFeatureMetadata(
        "self_resonance",
        UserHelpTopic.RESONANCE,
        "查看自己的共鳴",
        "使用 /resonance 可查看你自己在目前伺服器的共鳴狀態。",
        ("此功能僅供自我查看。",),
        ("在不支援的情境或服務不可用時，可能無法顯示。",),
        "不會讓你查看其他人的共鳴資訊。",
        ("/resonance",),
    ),
    UserFeatureMetadata(
        "usage_quota_rate_limits",
        UserHelpTopic.LIMITS_PRIVACY,
        "使用量與請求限制",
        "使用 /quota 可查看你自己的使用量狀態。",
        ("請求可能受可用性與使用限制影響。",),
        ("不保證每次請求都能立即完成。",),
        "不會公開其他使用者的使用量資訊。",
        ("/quota",),
    ),
)


def feature_ids() -> frozenset[str]:
    """Return the immutable public feature coverage set for focused tests."""

    return frozenset(record.feature_id for record in USER_FEATURE_METADATA)


def features_for_topic(topic: UserHelpTopic) -> tuple[UserFeatureMetadata, ...]:
    """Return deterministic metadata for a public topic."""

    return tuple(record for record in USER_FEATURE_METADATA if record.topic is topic)
