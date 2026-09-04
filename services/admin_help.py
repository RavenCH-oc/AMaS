"""Pure renderers for the access-controlled ``/admin help`` surface and docs."""

from __future__ import annotations

from collections.abc import Iterable

from services.command_metadata import (
    COMMAND_METADATA,
    CommandAudience,
    CommandCategory,
    CommandMetadata,
    HelpVisibility,
    MutationKind,
    WarningLevel,
    records_with_visibility,
)


MAX_EPHEMERAL_HELP_LENGTH = 1_800

CATEGORY_ORDER: tuple[CommandCategory, ...] = (
    CommandCategory.PERSONA_CHARACTER,
    CommandCategory.RESONANCE,
    CommandCategory.SEARCH,
    CommandCategory.MEMORY_CONTEXT,
    CommandCategory.MAINTENANCE,
    CommandCategory.DIAGNOSTICS_OBSERVABILITY,
    CommandCategory.RUNTIME_STATUS,
    CommandCategory.USAGE_QUOTA,
    CommandCategory.GPT_PROVIDER,
    CommandCategory.OTHER,
)

CATEGORY_LABELS: dict[CommandCategory, str] = {
    CommandCategory.PERSONA_CHARACTER: "Persona / Character",
    CommandCategory.RESONANCE: "Resonance",
    CommandCategory.SEARCH: "Search",
    CommandCategory.MEMORY_CONTEXT: "Memory / Context",
    CommandCategory.MAINTENANCE: "Maintenance",
    CommandCategory.DIAGNOSTICS_OBSERVABILITY: "Diagnostics / Observability",
    CommandCategory.RUNTIME_STATUS: "Runtime / Status",
    CommandCategory.USAGE_QUOTA: "Usage / Quota",
    CommandCategory.GPT_PROVIDER: "GPT / Provider",
    CommandCategory.OTHER: "Other",
}

_AUDIENCE_LABELS: dict[CommandAudience, str] = {
    CommandAudience.PUBLIC: "Public",
    CommandAudience.OWNER_ADMIN: "Owner in admin channel",
    CommandAudience.CREATOR_ADMIN: "Creator in admin channel",
    CommandAudience.OWNER_CREATOR_ADMIN: "Owner + Creator in admin channel",
}

_MUTATION_LABELS: dict[MutationKind, str] = {
    MutationKind.READ_ONLY: "Read-only",
    MutationKind.MUTATING: "Mutating",
    MutationKind.READ_WITH_BOUNDED_CLEANUP: "Read with bounded cleanup",
}

_WARNING_LABELS: dict[WarningLevel, str] = {
    WarningLevel.NONE: "None",
    WarningLevel.CAUTION: "Caution",
    WarningLevel.STRONG: "Strong warning",
}

_ADMIN_HELP_RECORDS = records_with_visibility(HelpVisibility.ADMIN_HELP)
_REGISTRY_BY_PATH = {record.path: record for record in COMMAND_METADATA}


def admin_help_records() -> tuple[CommandMetadata, ...]:
    """Return the deterministic normal Admin Help subset."""

    return _ADMIN_HELP_RECORDS


def normalize_slash_path(value: str) -> str:
    """Normalize one exact lookup path without fuzzy matching."""

    normalized = " ".join(value.strip().split())
    if normalized and not normalized.startswith("/"):
        normalized = f"/{normalized}"
    return normalized


def parse_category(value: str | None) -> CommandCategory | None:
    """Parse a Discord choice value; unknown values are not coerced."""

    if value is None:
        return None
    try:
        return CommandCategory(value)
    except ValueError:
        return None


def chunk_help_message_lines(
    heading: str,
    lines: Iterable[str],
    *,
    maximum_length: int = MAX_EPHEMERAL_HELP_LENGTH,
) -> tuple[str, ...]:
    """Split deterministic help blocks below Discord's message limit."""

    if maximum_length < 64:
        raise ValueError("maximum_length must leave room for a useful help heading")

    chunks: list[str] = []
    current = heading
    continuation_heading = f"{heading}\n（續）"
    for line in lines:
        if not line:
            continue
        separator = "\n\n" if current else ""
        candidate = f"{current}{separator}{line}"
        if len(candidate) <= maximum_length:
            current = candidate
            continue

        if current:
            chunks.append(current)
            current = continuation_heading

        remaining = line
        while remaining:
            separator = "\n\n" if current else ""
            available = maximum_length - len(current) - len(separator)
            if available <= 0:
                chunks.append(current)
                current = continuation_heading
                continue
            if len(remaining) <= available:
                current = f"{current}{separator}{remaining}"
                remaining = ""
                continue
            current = f"{current}{separator}{remaining[:available]}"
            chunks.append(current)
            current = continuation_heading
            remaining = remaining[available:]

    if current:
        chunks.append(current)
    return tuple(chunks)


def _category_records(category: CommandCategory) -> tuple[CommandMetadata, ...]:
    return tuple(record for record in _ADMIN_HELP_RECORDS if record.category is category)


def _warning_marker(record: CommandMetadata) -> str:
    if record.warning_level is WarningLevel.NONE:
        return ""
    return f"⚠ {_WARNING_LABELS[record.warning_level]}"


def _category_entry(record: CommandMetadata) -> str:
    details = [f"`{record.syntax}` — {record.summary}"]
    warning = _warning_marker(record)
    if warning:
        details.append(warning)
    if record.feature_gate_label:
        details.append(f"Feature gate: {record.feature_gate_label}")
    return "\n".join(details)


def _detail_lines(record: CommandMetadata) -> tuple[str, ...]:
    lines = (
        f"**{record.syntax}**",
        f"Purpose: {record.summary}",
        f"Access: {_AUDIENCE_LABELS[record.audience]}",
        f"Operation: {_MUTATION_LABELS[record.mutation_kind]}",
        f"Persistence: {record.persistence_summary}",
        f"Reversal: {record.reversal_summary}",
        f"Confirmation: {record.confirmation_summary}",
    )
    optional = []
    if record.feature_gate_label:
        optional.append(f"Feature dependency: {record.feature_gate_label}")
    if record.warning_level is not WarningLevel.NONE:
        optional.append(f"Warning: {_WARNING_LABELS[record.warning_level]}")
    return lines + tuple(optional)


def render_admin_help_index() -> tuple[str, ...]:
    """Render the compact default index without listing all commands."""

    category_lines = [
        f"- {CATEGORY_LABELS[category]}: {len(_category_records(category))}"
        for category in CATEGORY_ORDER
        if _category_records(category)
    ]
    lines = [
        f"支援的管理指令：{len(_ADMIN_HELP_RECORDS)}",
        "分類：",
        *category_lines,
        "篩選範例：/admin help category:usage-quota",
        "查詢範例：/admin help command:/ask",
    ]
    return chunk_help_message_lines("**AMaS 管理指令說明**", lines)


def render_admin_help_category(category: CommandCategory) -> tuple[str, ...]:
    """Render one visible category in deterministic path order."""

    records = _category_records(category)
    heading = f"**AMaS 管理指令：{CATEGORY_LABELS[category]}（{len(records)}）**"
    return chunk_help_message_lines(heading, (_category_entry(record) for record in records))


def render_admin_help_detail(record: CommandMetadata) -> tuple[str, ...]:
    """Render one access-controlled command detail from metadata only."""

    return chunk_help_message_lines("**AMaS 管理指令詳情**", _detail_lines(record))


def render_admin_help_messages(
    *, category_value: str | None = None, command_value: str | None = None
) -> tuple[str, ...]:
    """Render the exact requested Admin Help response without runtime access."""

    category = parse_category(category_value)
    if category_value is not None and category is None:
        return ("找不到指定的管理指令分類。",)

    if command_value is not None and command_value.strip():
        path = normalize_slash_path(command_value)
        record = _REGISTRY_BY_PATH.get(path)
        if record is None or record.help_visibility is not HelpVisibility.ADMIN_HELP:
            return ("此指令不提供於管理說明中。",)
        if category is not None and record.category is not category:
            return ("此指令不屬於所選分類。",)
        return render_admin_help_detail(record)

    if category is not None:
        return render_admin_help_category(category)
    return render_admin_help_index()


def render_admin_commands_markdown() -> str:
    """Render the checked-in Admin Commands reference from the same registry."""

    lines = [
        "# AMaS Admin Commands",
        "",
        "This reference is generated from the command metadata registry and lists only supported admin commands.",
        "It is documentation data and does not alter Discord registration, authorization, execution, or feature gates.",
        "",
        "## Access legend",
        "",
        "- Owner in admin channel: configured owner in a configured admin channel.",
        "- Creator in admin channel: configured Creator in a configured admin channel.",
        "- Owner + Creator in admin channel: both access conditions are required.",
        "",
        "## Warning legend",
        "",
        "- None: read-only or no extra operational warning.",
        "- Caution: confirm the output scope and feature condition first.",
        "- Strong warning: may change state or expose sensitive administrative data; confirm the impact first.",
    ]
    for category in CATEGORY_ORDER:
        records = _category_records(category)
        if not records:
            continue
        lines.extend(("", f"## {CATEGORY_LABELS[category]}"))
        for record in records:
            lines.extend(
                (
                    "",
                    f"### `{record.syntax}`",
                    "",
                    record.summary,
                    "",
                    f"- Access: {_AUDIENCE_LABELS[record.audience]}",
                    f"- Warning: {_WARNING_LABELS[record.warning_level]}",
                    f"- Operation: {_MUTATION_LABELS[record.mutation_kind]}",
                    f"- Persistence: {record.persistence_summary}",
                    f"- Reversal: {record.reversal_summary}",
                    f"- Confirmation: {record.confirmation_summary}",
                )
            )
            if record.feature_gate_label:
                lines.append(f"- Feature dependency: {record.feature_gate_label}")
    return "\n".join(lines) + "\n"
