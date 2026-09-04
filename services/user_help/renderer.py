"""Pure Traditional-Chinese user help, docs, and announcement rendering."""

from __future__ import annotations

from services.admin_help import chunk_help_message_lines
from services.command_metadata import CommandMetadata, HelpVisibility, records_with_visibility

from .metadata import USER_FEATURE_METADATA, UserFeatureMetadata, UserHelpTopic, features_for_topic


USER_HELP_TOPIC_ORDER: tuple[UserHelpTopic, ...] = (
    UserHelpTopic.GETTING_STARTED,
    UserHelpTopic.COMMANDS,
    UserHelpTopic.CHAT,
    UserHelpTopic.IMAGES,
    UserHelpTopic.SEARCH,
    UserHelpTopic.MEMORY,
    UserHelpTopic.RESONANCE,
    UserHelpTopic.LIMITS_PRIVACY,
)

USER_HELP_TOPIC_LABELS: dict[UserHelpTopic, str] = {
    UserHelpTopic.GETTING_STARTED: "開始使用",
    UserHelpTopic.COMMANDS: "公開指令",
    UserHelpTopic.CHAT: "對話",
    UserHelpTopic.IMAGES: "圖片",
    UserHelpTopic.SEARCH: "搜尋與來源",
    UserHelpTopic.MEMORY: "記憶與脈絡",
    UserHelpTopic.RESONANCE: "共鳴",
    UserHelpTopic.LIMITS_PRIVACY: "限制與隱私",
}

_GUIDE_HEADINGS: dict[UserHelpTopic, str] = {
    UserHelpTopic.GETTING_STARTED: "Getting Started",
    UserHelpTopic.CHAT: "Chat",
    UserHelpTopic.IMAGES: "Images",
    UserHelpTopic.SEARCH: "Search & Sources",
    UserHelpTopic.MEMORY: "Memory",
    UserHelpTopic.RESONANCE: "Resonance",
    UserHelpTopic.LIMITS_PRIVACY: "Limits & Privacy",
}


def user_help_command_records() -> tuple[CommandMetadata, ...]:
    """Return public command records only from the shared command registry."""

    return records_with_visibility(HelpVisibility.USER_HELP)


def parse_user_help_topic(value: str | None) -> UserHelpTopic | None:
    """Parse only the fixed Discord choice values; unknown input is not coerced."""

    if value is None:
        return None
    try:
        return UserHelpTopic(value)
    except ValueError:
        return None


def _public_command_lines() -> tuple[str, ...]:
    return tuple(
        f"`{record.path}`：{record.user_help_summary or record.summary}"
        for record in user_help_command_records()
    )


def _feature_entry(feature: UserFeatureMetadata) -> str:
    lines = [f"**{feature.title}**", feature.summary]
    lines.extend(feature.details)
    lines.extend(f"注意：{item}" for item in feature.limitations)
    lines.append(f"隱私：{feature.privacy_note}")
    return "\n".join(lines)


def render_user_help_overview() -> tuple[str, ...]:
    """Render a compact public overview without dumping every feature detail."""

    topics = "、".join(USER_HELP_TOPIC_LABELS[topic] for topic in USER_HELP_TOPIC_ORDER)
    lines = (
        "在訊息中叫 AMaS、@ 她，或直接回覆她的訊息即可開始對話。",
        "AMaS 可協助文字對話、圖片理解、搜尋與來源整理，以及自我查看功能。",
        "公開指令：" + "、".join(record.path for record in user_help_command_records()),
        "可用主題：" + topics,
        "可用性、圖片限制與證據強度可能影響結果；請使用 /help topic:<主題> 查看詳情。",
        "正式對話文字與摘要可依設定保留；圖片位元組不會寫入正式對話記憶。",
    )
    return chunk_help_message_lines("**AMaS 使用說明**", lines)


def render_user_help_topic(topic: UserHelpTopic) -> tuple[str, ...]:
    """Render one fixed public-safe help topic in deterministic metadata order."""

    heading = f"**AMaS 使用說明：{USER_HELP_TOPIC_LABELS[topic]}**"
    if topic is UserHelpTopic.COMMANDS:
        return chunk_help_message_lines(heading, _public_command_lines())
    return chunk_help_message_lines(heading, (_feature_entry(item) for item in features_for_topic(topic)))


def render_user_help_messages(*, topic_value: str | None = None) -> tuple[str, ...]:
    """Render either overview or one exact fixed user-help topic."""

    if topic_value is None:
        return render_user_help_overview()
    topic = parse_user_help_topic(topic_value)
    if topic is None:
        return ("找不到指定的使用說明主題。",)
    return render_user_help_topic(topic)


def render_user_help_announcement() -> str:
    """Render the compact, static official User Features & Commands announcement."""

    command_list = "、".join(record.path for record in user_help_command_records())
    return "\n".join(
        (
            "AMaS — User Features & Commands",
            "",
            "在訊息中叫 AMaS、@ 她，或直接回覆她的訊息即可開始對話。",
            f"公開指令：{command_list}",
            "可協助理解符合限制的圖片，並在可用時進行搜尋、整理來源與說明不確定性。",
            "正式對話文字與摘要可依設定保留；上傳圖片位元組不會寫入正式對話記憶。",
            "可用性、圖片限制與證據強度可能影響結果；使用 /help 查看完整說明。",
        )
    )


def render_user_guide_markdown() -> str:
    """Render docs/USER_GUIDE.md from shared command and feature metadata only."""

    lines = [
        "# AMaS User Guide",
        "",
        "## What is AMaS?",
        "",
        "AMaS 是可透過名稱、@ 提及或回覆她的訊息開始互動的對話夥伴。",
        "以下內容由公開 command metadata 與 public-safe feature metadata 產生。",
        "",
    ]
    for topic in USER_HELP_TOPIC_ORDER:
        if topic is UserHelpTopic.COMMANDS:
            lines.extend(("## Public Commands", ""))
            for command_line in _public_command_lines():
                lines.append(f"- {command_line}")
            lines.append("")
            continue
        lines.extend((f"## {_GUIDE_HEADINGS[topic]}", ""))
        for feature in features_for_topic(topic):
            lines.extend(
                (
                    f"### {feature.title}",
                    "",
                    feature.summary,
                    "",
                    *feature.details,
                    *(f"- 注意：{item}" for item in feature.limitations),
                    f"- 隱私：{feature.privacy_note}",
                    "",
                )
            )
    lines.extend(
        (
            "## Availability and uncertainty",
            "",
            "服務可用性、圖片限制、使用限制與證據強度可能影響結果。搜尋或圖片研究在證據不足時可能保留不確定性。",
        )
    )
    return "\n".join(lines) + "\n"


def user_feature_count() -> int:
    """Expose the metadata count without creating a second feature authority."""

    return len(USER_FEATURE_METADATA)
