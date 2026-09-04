"""Declarative, non-authoritative metadata for registered Discord commands.

This module is intentionally documentation-only.  Discord registration,
authorization, dispatch, feature gates, and state changes remain in their
existing callbacks, guards, handlers, and services.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CommandAudience(str, Enum):
    """Effective access classes characterized from the existing callbacks."""

    PUBLIC = "public"
    OWNER_ADMIN = "owner_admin"
    CREATOR_ADMIN = "creator_admin"
    OWNER_CREATOR_ADMIN = "owner_creator_admin"


class HelpVisibility(str, Enum):
    """Documentation visibility only; it never controls command availability."""

    ADMIN_HELP = "admin_help"
    INTERNAL_ONLY = "internal_only"
    LEGACY_RETIRED = "legacy_retired"
    USER_HELP = "user_help"


class CommandCategory(str, Enum):
    PERSONA_CHARACTER = "persona-character"
    RESONANCE = "resonance"
    SEARCH = "search"
    MEMORY_CONTEXT = "memory-context"
    MAINTENANCE = "maintenance"
    DIAGNOSTICS_OBSERVABILITY = "diagnostics-observability"
    RUNTIME_STATUS = "runtime-status"
    USAGE_QUOTA = "usage-quota"
    GPT_PROVIDER = "gpt-provider"
    OTHER = "other"


class WarningLevel(str, Enum):
    NONE = "none"
    CAUTION = "caution"
    STRONG = "strong"


class MutationKind(str, Enum):
    READ_ONLY = "read_only"
    MUTATING = "mutating"
    READ_WITH_BOUNDED_CLEANUP = "read_with_bounded_cleanup"


@dataclass(frozen=True, slots=True)
class CommandMetadata:
    """One value-like documentation record for one executable slash command."""

    path: str
    syntax: str
    category: CommandCategory
    audience: CommandAudience
    help_visibility: HelpVisibility
    summary: str
    warning_level: WarningLevel
    mutation_kind: MutationKind
    persistence_summary: str
    reversal_summary: str
    confirmation_summary: str
    feature_gate_label: str | None
    notes: tuple[str, ...] = ()
    user_help_summary: str | None = None


def _command(
    path: str,
    syntax: str,
    category: CommandCategory,
    audience: CommandAudience,
    visibility: HelpVisibility,
    summary: str,
    warning: WarningLevel,
    mutation: MutationKind,
    persistence: str,
    reversal: str,
    confirmation: str,
    feature_gate: str | None = None,
    *notes: str,
    user_help_summary: str | None = None,
) -> CommandMetadata:
    return CommandMetadata(
        path=path,
        syntax=syntax,
        category=category,
        audience=audience,
        help_visibility=visibility,
        summary=summary,
        warning_level=warning,
        mutation_kind=mutation,
        persistence_summary=persistence,
        reversal_summary=reversal,
        confirmation_summary=confirmation,
        feature_gate_label=feature_gate,
        notes=notes,
        user_help_summary=user_help_summary,
    )


# This tuple is the sole command-help/documentation source for executable commands.
# It deliberately does not participate in runtime registration or authorization.
COMMAND_METADATA: tuple[CommandMetadata, ...] = (
    _command(
        "/ping", "/ping", CommandCategory.OTHER, CommandAudience.PUBLIC,
        HelpVisibility.USER_HELP, "Check the bot gateway latency.",
        WarningLevel.NONE, MutationKind.READ_ONLY, "No persistent state.",
        "Not applicable.", "Not required.",
        user_help_summary="查看 AMaS 目前的連線延遲。",
    ),
    _command(
        "/search", "/search query:<text> [image:<attachment>]", CommandCategory.SEARCH,
        CommandAudience.PUBLIC, HelpVisibility.USER_HELP,
        "Request a web-search-backed answer when the search capability is available.",
        WarningLevel.CAUTION, MutationKind.MUTATING,
        "A successful request can retain conversation and usage records; diagnostic retention is bounded.",
        "Context can be managed by the existing context administration commands.",
        "Not required.", "Search must be enabled and available.",
        user_help_summary="主動要求進行網路搜尋；若證據不足或服務暫不可用，回答可能保留不確定性。",
    ),
    _command(
        "/resonance", "/resonance", CommandCategory.RESONANCE,
        CommandAudience.PUBLIC, HelpVisibility.USER_HELP,
        "Show the requester's own guild-scoped resonance view.", WarningLevel.NONE,
        MutationKind.READ_ONLY, "Reads the existing persona record without creating one.",
        "Not applicable.", "Not required.", "Resonance service must be available.",
        user_help_summary="只查看你自己在目前伺服器的共鳴狀態。",
    ),
    _command(
        "/quota", "/quota", CommandCategory.USAGE_QUOTA, CommandAudience.PUBLIC,
        HelpVisibility.USER_HELP, "Show the requester's current daily usage quota.",
        WarningLevel.NONE, MutationKind.READ_ONLY, "Reads existing usage accounting data.",
        "Not applicable.", "Not required.", "Usage accounting must be available.",
        user_help_summary="只查看你自己的每日使用量狀態。",
    ),
    _command(
        "/ask", "/ask message:<text>", CommandCategory.PERSONA_CHARACTER,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Send a routed chat request to AMaS from the admin channel.", WarningLevel.CAUTION,
        MutationKind.MUTATING,
        "A successful request can retain conversation and usage records.",
        "Context can be managed by the existing context administration commands.",
        "Not required.", "Admin slash chat must be enabled",
    ),
    _command(
        "/ami-debug chat-mode-assistant", "/ami-debug chat-mode-assistant",
        CommandCategory.PERSONA_CHARACTER, CommandAudience.OWNER_CREATOR_ADMIN,
        HelpVisibility.ADMIN_HELP, "Select the Assistant fallback chat mode.",
        WarningLevel.CAUTION, MutationKind.MUTATING,
        "The global requested chat mode is retained across restarts.",
        "Use /ami-debug chat-mode-character when the Character mode is available.",
        "Not required.", "Chat runtime mode service must be available.", "Guild only.",
    ),
    _command(
        "/ami-debug chat-mode-character", "/ami-debug chat-mode-character",
        CommandCategory.PERSONA_CHARACTER, CommandAudience.OWNER_CREATOR_ADMIN,
        HelpVisibility.ADMIN_HELP, "Select the Character chat mode.",
        WarningLevel.CAUTION, MutationKind.MUTATING,
        "The global requested chat mode is retained across restarts.",
        "Use /ami-debug chat-mode-assistant to select the fallback mode.",
        "Not required.", "Character chat mode must be available.", "Guild only.",
    ),
    _command(
        "/ami-debug chat-mode-status", "/ami-debug chat-mode-status",
        CommandCategory.PERSONA_CHARACTER, CommandAudience.OWNER_CREATOR_ADMIN,
        HelpVisibility.ADMIN_HELP, "Show the requested and effective chat mode.",
        WarningLevel.NONE, MutationKind.READ_ONLY,
        "Reads the retained global chat-mode preference.", "Not applicable.",
        "Not required.", "Chat runtime mode service must be available.", "Guild only.",
    ),
    _command(
        "/ami-debug resonance-show", "/ami-debug resonance-show target:<member>",
        CommandCategory.RESONANCE, CommandAudience.OWNER_CREATOR_ADMIN,
        HelpVisibility.ADMIN_HELP, "Inspect one guild member's resonance profile.",
        WarningLevel.CAUTION, MutationKind.READ_ONLY,
        "Reads the existing guild-scoped persona record.", "Not applicable.",
        "Not required.", "Resonance administration must be available.", "Guild only.",
    ),
    _command(
        "/ami-debug resonance-show-id", "/ami-debug resonance-show-id user_id:<decimal-id>",
        CommandCategory.RESONANCE, CommandAudience.OWNER_CREATOR_ADMIN,
        HelpVisibility.ADMIN_HELP, "Inspect one current guild member's resonance profile.",
        WarningLevel.CAUTION, MutationKind.READ_ONLY,
        "Reads the existing guild-scoped persona record.", "Not applicable.",
        "Not required.", "Resonance administration must be available.", "Guild only.",
    ),
    _command(
        "/ami-debug resonance-set",
        "/ami-debug resonance-set target:<member> value:<15..80> expected_revision:<number> reason:<choice>",
        CommandCategory.RESONANCE, CommandAudience.OWNER_CREATOR_ADMIN,
        HelpVisibility.ADMIN_HELP, "Set one guild member's resonance revision.",
        WarningLevel.STRONG, MutationKind.MUTATING,
        "Appends a retained guild-scoped persona revision.",
        "Apply a later valid revision; there is no generic undo.",
        "The current revision is required.", "Resonance administration must be available.",
        "Guild only.",
    ),
    _command(
        "/ami-debug resonance-set-id",
        "/ami-debug resonance-set-id user_id:<decimal-id> value:<15..80> expected_revision:<number> reason:<choice>",
        CommandCategory.RESONANCE, CommandAudience.OWNER_CREATOR_ADMIN,
        HelpVisibility.ADMIN_HELP, "Set one current guild member's resonance revision.",
        WarningLevel.STRONG, MutationKind.MUTATING,
        "Appends a retained guild-scoped persona revision.",
        "Apply a later valid revision; there is no generic undo.",
        "The current revision is required.", "Resonance administration must be available.",
        "Guild only.",
    ),
    _command(
        "/ami-debug resonance-history",
        "/ami-debug resonance-history target:<member> [limit:1..20]",
        CommandCategory.RESONANCE, CommandAudience.OWNER_CREATOR_ADMIN,
        HelpVisibility.ADMIN_HELP, "Show bounded resonance audit history for one member.",
        WarningLevel.CAUTION, MutationKind.READ_ONLY,
        "Reads retained guild-scoped persona history.", "Not applicable.",
        "Not required.", "Resonance administration must be available.", "Guild only.",
    ),
    _command(
        "/ami-debug resonance-history-id",
        "/ami-debug resonance-history-id user_id:<decimal-id> [limit:1..20]",
        CommandCategory.RESONANCE, CommandAudience.OWNER_CREATOR_ADMIN,
        HelpVisibility.ADMIN_HELP, "Show bounded resonance audit history for one current member.",
        WarningLevel.CAUTION, MutationKind.READ_ONLY,
        "Reads retained guild-scoped persona history.", "Not applicable.",
        "Not required.", "Resonance administration must be available.", "Guild only.",
    ),
    _command(
        "/ami-debug resonance-freeze-on", "/ami-debug resonance-freeze-on",
        CommandCategory.RESONANCE, CommandAudience.OWNER_CREATOR_ADMIN,
        HelpVisibility.ADMIN_HELP, "Pause automatic resonance mutations.", WarningLevel.CAUTION,
        MutationKind.MUTATING, "The global freeze setting is retained across restarts.",
        "Use /ami-debug resonance-freeze-off to resume automatic mutations.",
        "Not required.", "Resonance administration must be available.", "Guild only.",
    ),
    _command(
        "/ami-debug resonance-freeze-off", "/ami-debug resonance-freeze-off",
        CommandCategory.RESONANCE, CommandAudience.OWNER_CREATOR_ADMIN,
        HelpVisibility.ADMIN_HELP, "Resume automatic resonance mutations.", WarningLevel.CAUTION,
        MutationKind.MUTATING, "The global freeze setting is retained across restarts.",
        "Use /ami-debug resonance-freeze-on to pause automatic mutations.",
        "Not required.", "Resonance administration must be available.", "Guild only.",
    ),
    _command(
        "/ami-debug resonance-freeze-status", "/ami-debug resonance-freeze-status",
        CommandCategory.RESONANCE, CommandAudience.OWNER_CREATOR_ADMIN,
        HelpVisibility.ADMIN_HELP, "Show whether automatic resonance mutations are paused.",
        WarningLevel.NONE, MutationKind.READ_ONLY,
        "Reads the retained global freeze setting.", "Not applicable.", "Not required.",
        "Resonance administration must be available.", "Guild only.",
    ),
    _command(
        "/admin_clear", "/admin_clear channel:<text-channel>", CommandCategory.MEMORY_CONTEXT,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Clear retained conversation context for a selected channel.", WarningLevel.STRONG,
        MutationKind.MUTATING,
        "Deletes the selected retained context when persistence is enabled.",
        "Cannot be undone.", "Not required.", "Context administration must be available.",
    ),
    _command(
        "/context_status", "/context_status channel:<text-channel>", CommandCategory.MEMORY_CONTEXT,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show safe context statistics for a selected channel.", WarningLevel.CAUTION,
        MutationKind.READ_ONLY, "Reads existing context metadata.", "Not applicable.",
        "Not required.", "Context administration must be available.",
    ),
    _command(
        "/context_inspect", "/context_inspect channel:<text-channel> [limit:1..20]",
        CommandCategory.MEMORY_CONTEXT, CommandAudience.OWNER_ADMIN,
        HelpVisibility.ADMIN_HELP, "Inspect bounded context metadata for a selected channel.",
        WarningLevel.CAUTION, MutationKind.READ_ONLY, "Reads existing context metadata.",
        "Not applicable.", "Not required.", "Context administration must be available.",
        "Guild only.",
    ),
    _command(
        "/context_preview", "/context_preview channel:<text-channel> [limit:1..5]",
        CommandCategory.MEMORY_CONTEXT, CommandAudience.OWNER_ADMIN,
        HelpVisibility.ADMIN_HELP, "Preview bounded retained conversation text.",
        WarningLevel.STRONG, MutationKind.READ_ONLY, "Reads retained conversation context.",
        "Not applicable.", "Not required.", "Context administration must be available.",
        "Guild only.",
    ),
    _command(
        "/context_export", "/context_export channel:<text-channel>", CommandCategory.MEMORY_CONTEXT,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Export retained conversation context as an ephemeral attachment.",
        WarningLevel.STRONG, MutationKind.READ_ONLY,
        "Reads retained conversation context; the export is not durably stored.",
        "Not applicable.", "Not required.", "Context administration must be available.",
        "Guild only.",
    ),
    _command(
        "/context_remove_last",
        "/context_remove_last channel:<text-channel> [confirmation_code:<text>] [confirm:<true|false>]",
        CommandCategory.MEMORY_CONTEXT, CommandAudience.OWNER_ADMIN,
        HelpVisibility.ADMIN_HELP, "Prepare or remove the last retained formal exchange.",
        WarningLevel.STRONG, MutationKind.MUTATING,
        "A confirmed operation removes the last retained exchange.", "Cannot be undone.",
        "A matching short-lived confirmation code and confirm=true are required to apply.",
        "Context administration must be available.", "Guild only.",
    ),
    _command(
        "/memory_status", "/memory_status", CommandCategory.MEMORY_CONTEXT,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show aggregate durable-memory status.", WarningLevel.NONE, MutationKind.READ_ONLY,
        "Reads existing durable-memory metadata.", "Not applicable.", "Not required.",
        "Durable memory must be available.",
    ),
    _command(
        "/search_status", "/search_status", CommandCategory.SEARCH,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show the guarded Search subsystem status.", WarningLevel.CAUTION,
        MutationKind.READ_ONLY, "Reads current search status metadata.", "Not applicable.",
        "Not required.", "Search subsystem must be initialized.",
    ),
    _command(
        "/ami-debug maintenance-on", "/ami-debug maintenance-on", CommandCategory.MAINTENANCE,
        CommandAudience.CREATOR_ADMIN, HelpVisibility.ADMIN_HELP,
        "Enable maintenance mode for eligible chat and search requests.", WarningLevel.STRONG,
        MutationKind.MUTATING, "The global maintenance state is retained across restarts.",
        "Use /ami-debug maintenance-off.", "Not required.",
        "Maintenance service must be available.", "Guild only.",
    ),
    _command(
        "/ami-debug maintenance-off", "/ami-debug maintenance-off", CommandCategory.MAINTENANCE,
        CommandAudience.CREATOR_ADMIN, HelpVisibility.ADMIN_HELP,
        "Disable normal maintenance mode.", WarningLevel.STRONG,
        MutationKind.MUTATING, "The global maintenance state is retained across restarts.",
        "Use /ami-debug maintenance-on.", "Not required.",
        "Maintenance service must be available.", "Guild only.",
    ),
    _command(
        "/ami-debug maintenance-status", "/ami-debug maintenance-status",
        CommandCategory.MAINTENANCE, CommandAudience.CREATOR_ADMIN,
        HelpVisibility.ADMIN_HELP, "Show the current maintenance mode state.", WarningLevel.NONE,
        MutationKind.READ_ONLY, "Reads the retained global maintenance state.",
        "Not applicable.", "Not required.", "Maintenance service must be available.", "Guild only.",
    ),
    _command(
        "/health", "/health", CommandCategory.DIAGNOSTICS_OBSERVABILITY,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show guarded application health metadata.", WarningLevel.CAUTION,
        MutationKind.READ_ONLY, "Reads current runtime health metadata.", "Not applicable.",
        "Not required.", "Observability must be initialized.",
    ),
    _command(
        "/version", "/version", CommandCategory.DIAGNOSTICS_OBSERVABILITY,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show guarded runtime version metadata.", WarningLevel.CAUTION,
        MutationKind.READ_ONLY, "Reads current runtime version metadata.", "Not applicable.",
        "Not required.", "Observability must be initialized.",
    ),
    _command(
        "/recent_errors", "/recent_errors [hours:1..24]", CommandCategory.DIAGNOSTICS_OBSERVABILITY,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show bounded aggregate recent error categories.", WarningLevel.CAUTION,
        MutationKind.READ_ONLY, "Reads bounded observability records.", "Not applicable.",
        "Not required.", "Observability must be initialized.",
    ),
    _command(
        "/ami-debug status admin", "/ami-debug status admin", CommandCategory.RUNTIME_STATUS,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show a compact admin-safe runtime status summary.", WarningLevel.NONE,
        MutationKind.READ_ONLY, "No persistent state is changed.", "Not applicable.",
        "Not required.", "Admin status service must be available.",
    ),
    _command(
        "/ami-debug status preview", "/ami-debug status preview", CommandCategory.RUNTIME_STATUS,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Preview the safe public status message without publishing it.", WarningLevel.NONE,
        MutationKind.READ_ONLY, "No persistent state is changed.", "Not applicable.",
        "Not required.", "Public status service must be available.",
    ),
    _command(
        "/ami-debug status publish", "/ami-debug status publish", CommandCategory.RUNTIME_STATUS,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Create or update the safe public status message.", WarningLevel.CAUTION,
        MutationKind.MUTATING,
        "Retains the approved announcement reference for later updates.",
        "A later publish replaces the current announcement.", "Not required.",
        "Public status service must be available.",
    ),
    _command(
        "/usage today", "/usage today", CommandCategory.USAGE_QUOTA,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show today's aggregate usage totals.", WarningLevel.CAUTION, MutationKind.READ_ONLY,
        "Reads existing usage accounting data.", "Not applicable.", "Not required.",
        "Usage reporting must be available.",
    ),
    _command(
        "/usage user", "/usage user user:<user> [days:1..30]", CommandCategory.USAGE_QUOTA,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show one user's bounded usage totals.", WarningLevel.CAUTION, MutationKind.READ_ONLY,
        "Reads existing usage accounting data.", "Not applicable.", "Not required.",
        "Usage reporting must be available.",
    ),
    _command(
        "/usage guild", "/usage guild", CommandCategory.USAGE_QUOTA,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show this server's aggregate usage totals.", WarningLevel.CAUTION,
        MutationKind.READ_ONLY, "Reads existing usage accounting data.", "Not applicable.",
        "Not required.", "Usage reporting must be available.",
    ),
    _command(
        "/usage providers", "/usage providers", CommandCategory.USAGE_QUOTA,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show aggregate usage totals by configured route.", WarningLevel.CAUTION,
        MutationKind.READ_ONLY, "Reads existing usage accounting data.", "Not applicable.",
        "Not required.", "Usage reporting must be available.",
    ),
    _command(
        "/usage failures", "/usage failures", CommandCategory.USAGE_QUOTA,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show aggregate usage failure categories.", WarningLevel.CAUTION,
        MutationKind.READ_ONLY, "Reads existing usage accounting data.", "Not applicable.",
        "Not required.", "Usage reporting must be available.",
    ),
    _command(
        "/usage limits", "/usage limits", CommandCategory.USAGE_QUOTA,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show configured quota limits.", WarningLevel.CAUTION, MutationKind.READ_ONLY,
        "Reads existing usage configuration metadata.", "Not applicable.", "Not required.",
        "Usage reporting must be available.",
    ),
    _command(
        "/usage_today", "/usage_today [provider:<choice>] [guild:<true|false>]",
        CommandCategory.USAGE_QUOTA, CommandAudience.OWNER_ADMIN,
        HelpVisibility.ADMIN_HELP, "Show a richer daily usage report.", WarningLevel.CAUTION,
        MutationKind.READ_ONLY, "Reads existing usage accounting data.", "Not applicable.",
        "Not required.", "Usage reporting must be available.",
    ),
    _command(
        "/usage_user", "/usage_user user:<user> [days:1..30]", CommandCategory.USAGE_QUOTA,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show one user's recent usage report.", WarningLevel.CAUTION, MutationKind.READ_ONLY,
        "Reads existing usage accounting data.", "Not applicable.", "Not required.",
        "Usage reporting must be available.",
    ),
    _command(
        "/quota_status", "/quota_status", CommandCategory.USAGE_QUOTA,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show guarded quota and concurrency settings.", WarningLevel.CAUTION,
        MutationKind.READ_ONLY, "Reads existing usage configuration metadata.",
        "Not applicable.", "Not required.", "Usage reporting must be available.",
    ),
    _command(
        "/usage_cleanup", "/usage_cleanup [confirm:<true|false>]", CommandCategory.USAGE_QUOTA,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Preview or remove expired usage records according to configured retention.",
        WarningLevel.STRONG, MutationKind.READ_WITH_BOUNDED_CLEANUP,
        "A confirmed operation removes expired retained usage records.", "Cannot be undone.",
        "confirm=true is required to remove records.", "Usage reporting must be available.",
    ),
    _command(
        "/gpt", "/gpt prompt:<text> [image:<attachment>] [image2:<attachment>] [image3:<attachment>] [image4:<attachment>] [target_message_id:<integer>]",
        CommandCategory.GPT_PROVIDER, CommandAudience.OWNER_ADMIN,
        HelpVisibility.ADMIN_HELP, "Use the optional premium chat route.", WarningLevel.CAUTION,
        MutationKind.MUTATING, "A successful request can retain conversation and usage records.",
        "Context can be managed by the existing context administration commands.",
        "Not required.", "GPT Premium must be enabled",
    ),
    _command(
        "/gpt_status", "/gpt_status", CommandCategory.GPT_PROVIDER,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show guarded optional premium-route status.", WarningLevel.NONE, MutationKind.READ_ONLY,
        "Reads current optional-route status metadata.", "Not applicable.", "Not required.",
        "GPT Premium status must be initialized.",
    ),
    _command(
        "/admin help", "/admin help [category:<choice>] [command:<text>]",
        CommandCategory.OTHER, CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Show the deterministic administrative command index or one command's help.",
        WarningLevel.NONE, MutationKind.READ_ONLY, "No persistent state is changed.",
        "Not applicable.", "Not required.",
    ),
    _command(
        "/help", "/help [topic:<choice>]", CommandCategory.OTHER,
        CommandAudience.PUBLIC, HelpVisibility.USER_HELP,
        "Show public AMaS commands, features, privacy, and availability guidance.",
        WarningLevel.NONE, MutationKind.READ_ONLY, "No persistent state.",
        "Not applicable.", "Not required.",
        user_help_summary="查看公開指令、使用方式、隱私與可用性說明。",
    ),
    _command(
        "/admin user-help preview", "/admin user-help preview", CommandCategory.OTHER,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Preview the public User Features & Commands announcement.", WarningLevel.NONE,
        MutationKind.READ_ONLY, "No persistent state is changed.", "Not applicable.",
        "Not required.",
    ),
    _command(
        "/admin user-help publish", "/admin user-help publish", CommandCategory.OTHER,
        CommandAudience.OWNER_ADMIN, HelpVisibility.ADMIN_HELP,
        "Create or update the public User Features & Commands announcement.",
        WarningLevel.CAUTION, MutationKind.MUTATING,
        "Retains the approved announcement reference for later updates.",
        "A later publish replaces the current announcement.", "Not required.",
    ),
    _command(
        "/ami-debug image-trace recent", "/ami-debug image-trace recent",
        CommandCategory.SEARCH, CommandAudience.OWNER_ADMIN, HelpVisibility.INTERNAL_ONLY,
        "Internal diagnostic command.", WarningLevel.CAUTION,
        MutationKind.READ_WITH_BOUNDED_CLEANUP, "May remove expired diagnostic records.",
        "Expired records are not restored.", "Not required.",
    ),
    _command(
        "/ami-debug image-trace message", "/ami-debug image-trace message message_id:<integer>",
        CommandCategory.SEARCH, CommandAudience.OWNER_ADMIN, HelpVisibility.INTERNAL_ONLY,
        "Internal diagnostic command.", WarningLevel.CAUTION,
        MutationKind.READ_WITH_BOUNDED_CLEANUP, "May remove expired diagnostic records.",
        "Expired records are not restored.", "Not required.",
    ),
    _command(
        "/ami-debug image-trace search", "/ami-debug image-trace search text:<text>",
        CommandCategory.SEARCH, CommandAudience.OWNER_ADMIN, HelpVisibility.INTERNAL_ONLY,
        "Internal diagnostic command.", WarningLevel.CAUTION,
        MutationKind.READ_WITH_BOUNDED_CLEANUP, "May remove expired diagnostic records.",
        "Expired records are not restored.", "Not required.",
    ),
    _command(
        "/ami-debug image-trace trace", "/ami-debug image-trace trace trace_id:<text>",
        CommandCategory.SEARCH, CommandAudience.OWNER_ADMIN, HelpVisibility.INTERNAL_ONLY,
        "Internal diagnostic command.", WarningLevel.CAUTION,
        MutationKind.READ_WITH_BOUNDED_CLEANUP, "May remove expired diagnostic records.",
        "Expired records are not restored.", "Not required.",
    ),
    _command(
        "/ami-debug search-trace recent", "/ami-debug search-trace recent",
        CommandCategory.SEARCH, CommandAudience.OWNER_ADMIN, HelpVisibility.INTERNAL_ONLY,
        "Internal diagnostic command.", WarningLevel.CAUTION,
        MutationKind.READ_WITH_BOUNDED_CLEANUP, "May remove expired diagnostic records.",
        "Expired records are not restored.", "Not required.",
    ),
    _command(
        "/ami-debug search-trace message", "/ami-debug search-trace message message_id:<integer>",
        CommandCategory.SEARCH, CommandAudience.OWNER_ADMIN, HelpVisibility.INTERNAL_ONLY,
        "Internal diagnostic command.", WarningLevel.CAUTION,
        MutationKind.READ_WITH_BOUNDED_CLEANUP, "May remove expired diagnostic records.",
        "Expired records are not restored.", "Not required.",
    ),
    _command(
        "/ami-debug search-trace search", "/ami-debug search-trace search text:<text>",
        CommandCategory.SEARCH, CommandAudience.OWNER_ADMIN, HelpVisibility.INTERNAL_ONLY,
        "Internal diagnostic command.", WarningLevel.CAUTION,
        MutationKind.READ_WITH_BOUNDED_CLEANUP, "May remove expired diagnostic records.",
        "Expired records are not restored.", "Not required.",
    ),
)


def registry_paths() -> frozenset[str]:
    """Return the registered executable paths represented by this registry."""

    return frozenset(record.path for record in COMMAND_METADATA)


def duplicate_registry_paths() -> frozenset[str]:
    """Return any duplicate metadata paths for focused consistency tests."""

    seen: set[str] = set()
    duplicates: set[str] = set()
    for record in COMMAND_METADATA:
        if record.path in seen:
            duplicates.add(record.path)
        seen.add(record.path)
    return frozenset(duplicates)


def records_with_visibility(visibility: HelpVisibility) -> tuple[CommandMetadata, ...]:
    """Return a deterministic path-sorted subset for pure renderers."""

    return tuple(
        sorted(
            (record for record in COMMAND_METADATA if record.help_visibility is visibility),
            key=lambda record: record.path,
        )
    )
