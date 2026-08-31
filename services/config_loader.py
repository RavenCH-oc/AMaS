"""Load and validate the bot's UTF-8 JSON configuration once at startup."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from unicodedata import category
from urllib.parse import urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from services.context_scope import ContextScope
from services.message_trigger import ContextTriggerMode
from services.usage.cost_calculator import ProviderPricing


SUPPORTED_CONFIG_SCHEMA_VERSION = 1
DEEPSEEK_FLASH_MODEL = "deepseek-v4-flash"
QWEN_TEXT_INITIAL_MODEL = "qwen3.7-flash"
QWEN_TEXT_DEFAULT_TIMEOUT_SECONDS = 45.0
QWEN_TEXT_DEFAULT_MAX_RETRIES = 0
QWEN_TEXT_DEFAULT_ENABLE_THINKING = False
QWEN_TEXT_DEFAULT_MAX_OUTPUT_TOKENS = 1200
QWEN_CHARACTER_MODEL = "qwen-plus-character"
QWEN_CHARACTER_DEFAULT_TEMPERATURE = 0.70
QWEN_CHARACTER_DEFAULT_TIMEOUT_SECONDS = 45.0
QWEN_CHARACTER_DEFAULT_MAX_RETRIES = 0
QWEN_CHARACTER_DEFAULT_MAX_OUTPUT_TOKENS = 1200


class ConfigError(RuntimeError):
    """Base error raised when bot configuration cannot be loaded."""


class ConfigFileNotFoundError(ConfigError):
    """Raised when the configuration file does not exist."""


class ConfigFileReadError(ConfigError):
    """Raised when the configuration file cannot be read as UTF-8."""


class ConfigJSONError(ConfigError):
    """Raised when the configuration file contains invalid JSON."""


class ConfigValidationError(ConfigError):
    """Raised when configuration fields are missing or invalid."""


@dataclass(frozen=True, slots=True)
class MaintenanceSettings:
    """Immutable configuration for the process-wide maintenance mode."""

    state_path: Path
    public_message: str

    def __post_init__(self) -> None:
        _validate_maintenance_state_path(self.state_path)
        if not isinstance(self.public_message, str) or not self.public_message.strip():
            raise ValueError("Maintenance public_message must be non-blank.")
        if len(self.public_message) > 500:
            raise ValueError("Maintenance public_message is too long.")
        if "@" in self.public_message or re.search(r"<@!?\d+>", self.public_message):
            raise ValueError("Maintenance public_message must not contain mentions.")


@dataclass(frozen=True, slots=True)
class LauncherSettings:
    """Bounded timing settings for the stable launcher supervisor."""

    boot_confirmation_timeout_seconds: int = 120
    graceful_shutdown_timeout_seconds: int = 30
    terminate_timeout_seconds: int = 10
    restart_delay_seconds: int = 1
    bootstrap_timeout_seconds: int = 60

    def __post_init__(self) -> None:
        bounds = {
            "boot_confirmation_timeout_seconds": (30, 600),
            "graceful_shutdown_timeout_seconds": (5, 120),
            "terminate_timeout_seconds": (1, 60),
            "restart_delay_seconds": (0, 30),
            "bootstrap_timeout_seconds": (5, 180),
        }
        for name, (minimum, maximum) in bounds.items():
            value = getattr(self, name)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"Launcher {name} is outside the safe range.")


@dataclass(frozen=True, slots=True)
class UpdaterSettings:
    """Immutable, bounded settings for candidate update validation."""

    workspace_path: Path
    max_archive_bytes: int = 25 * 1024 * 1024
    max_uncompressed_bytes: int = 100 * 1024 * 1024
    max_file_count: int = 2000
    max_single_file_bytes: int = 10 * 1024 * 1024
    test_timeout_seconds: int = 600
    launcher: LauncherSettings = field(default_factory=LauncherSettings)

    def __post_init__(self) -> None:
        if not isinstance(self.workspace_path, Path):
            raise TypeError("Updater workspace_path must be a pathlib.Path.")
        if self.workspace_path.is_absolute():
            raise ValueError("Updater workspace_path must be relative to project data.")
        if ".." in self.workspace_path.parts:
            raise ValueError("Updater workspace_path must not contain traversal.")
        project_root = _project_root().resolve()
        data_root = (project_root / "data").resolve()
        workspace = (project_root / self.workspace_path).resolve()
        if workspace == data_root or data_root not in workspace.parents:
            raise ValueError("Updater workspace_path must be a child of project data.")
        object.__setattr__(self, "workspace_path", workspace)
        for name, value in (
            ("max_archive_bytes", self.max_archive_bytes),
            ("max_uncompressed_bytes", self.max_uncompressed_bytes),
            ("max_file_count", self.max_file_count),
            ("max_single_file_bytes", self.max_single_file_bytes),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"Updater {name} must be a positive integer.")
        if self.max_archive_bytes > 100 * 1024 * 1024:
            raise ValueError("Updater max_archive_bytes exceeds the safety limit.")
        if self.max_uncompressed_bytes > 500 * 1024 * 1024:
            raise ValueError("Updater max_uncompressed_bytes exceeds the safety limit.")
        if self.max_file_count > 10_000:
            raise ValueError("Updater max_file_count exceeds the safety limit.")
        if self.max_single_file_bytes > self.max_uncompressed_bytes:
            raise ValueError("Updater max_single_file_bytes exceeds max_uncompressed_bytes.")
        if type(self.test_timeout_seconds) is not int or not 30 <= self.test_timeout_seconds <= 1800:
            raise ValueError("Updater test_timeout_seconds must be between 30 and 1800.")
        if not isinstance(self.launcher, LauncherSettings):
            raise TypeError("Updater launcher settings are invalid.")


@dataclass(frozen=True, slots=True)
class ContextSettings:
    """Validated settings controlling context retention and prompt size."""

    max_messages: int
    max_prompt_tokens: int
    reserved_output_tokens: int
    max_user_input_tokens: int
    summary_trigger_tokens: int
    summary_target_tokens: int
    summary_min_messages: int
    scope: ContextScope = ContextScope.CHANNEL


@dataclass(frozen=True, slots=True)
class AdminSettings:
    """Validated owner and dedicated admin-channel identifiers."""

    owner_user_ids: frozenset[int]
    admin_channel_ids: frozenset[int]


@dataclass(frozen=True, slots=True)
class PersonaIdentityResponseSettings:
    """Immutable, local-only responses for AMaS identity questions."""

    protected_model_identity: str
    self_introduction: str


@dataclass(frozen=True, slots=True)
class ResonancePersistenceSettings:
    """Optional, dedicated storage for guild-scoped persona resonance only."""

    enabled: bool = False
    database_path: Path | None = None


@dataclass(frozen=True, slots=True)
class ResonancePolicySettings:
    """Immutable fixed limits for deterministic resonance policy evaluation."""

    enabled: bool = False
    mode: str = "dry_run"
    positive_daily_cap: int = 1
    negative_daily_cap: int = 8
    positive_cooldown_seconds: int = 259_200
    negative_cooldown_seconds: int = 3_600

    def __post_init__(self) -> None:
        """Keep every direct construction inside the fixed policy contract."""
        if type(self.enabled) is not bool:
            raise TypeError("Resonance policy enabled must be a boolean.")
        if not isinstance(self.mode, str) or self.mode not in {"disabled", "dry_run", "apply"}:
            raise ValueError("Resonance policy mode must be disabled, dry_run, or apply.")
        self._validate_bounded_int(
            self.positive_daily_cap,
            field_name="positive_daily_cap",
            minimum=0,
            maximum=5,
        )
        self._validate_bounded_int(
            self.negative_daily_cap,
            field_name="negative_daily_cap",
            minimum=0,
            maximum=10,
        )
        self._validate_bounded_int(
            self.positive_cooldown_seconds,
            field_name="positive_cooldown_seconds",
            minimum=3_600,
        )
        self._validate_bounded_int(
            self.negative_cooldown_seconds,
            field_name="negative_cooldown_seconds",
            minimum=300,
        )

    @staticmethod
    def _validate_bounded_int(
        value: int,
        *,
        field_name: str,
        minimum: int,
        maximum: int | None = None,
    ) -> None:
        if type(value) is not int:
            raise TypeError(f"Resonance policy {field_name} must be an integer.")
        if value < minimum or (maximum is not None and value > maximum):
            raise ValueError(f"Resonance policy {field_name} is outside its fixed range.")


@dataclass(frozen=True, slots=True)
class ResonanceSignalDetectionSettings:
    """Immutable switch for the bounded deterministic message detector."""

    enabled: bool = False

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("Resonance signal detection enabled must be a boolean.")


@dataclass(frozen=True, slots=True)
class ResonanceWarningStateSettings:
    """Immutable bounds for the optional content-free warning state machine."""

    enabled: bool = False
    active_window_seconds: int = 86_400

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("Resonance warning state enabled must be a boolean.")
        if type(self.active_window_seconds) is not int:
            raise TypeError("Resonance warning state active_window_seconds must be an integer.")
        if not 300 <= self.active_window_seconds <= 604_800:
            raise ValueError(
                "Resonance warning state active_window_seconds is outside its fixed range."
            )


@dataclass(frozen=True, slots=True)
class ResonanceRelationshipEvaluationSettings:
    """Bounded, opt-in settings for isolated positive relationship evaluation."""

    enabled: bool = False
    minimum_new_exchanges: int = 4
    minimum_interval_seconds: int = 21_600
    window_max_exchanges: int = 8
    confidence_threshold: float = 0.90

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("Relationship evaluation enabled must be a boolean.")
        for field_name, value, minimum, maximum in (
            ("minimum_new_exchanges", self.minimum_new_exchanges, 4, 8),
            ("minimum_interval_seconds", self.minimum_interval_seconds, 21_600, 604_800),
            ("window_max_exchanges", self.window_max_exchanges, 4, 8),
        ):
            if type(value) is not int:
                raise TypeError(f"Relationship evaluation {field_name} must be an integer.")
            if not minimum <= value <= maximum:
                raise ValueError(
                    f"Relationship evaluation {field_name} is outside its fixed range."
                )
        if self.window_max_exchanges < self.minimum_new_exchanges:
            raise ValueError(
                "Relationship evaluation window_max_exchanges cannot be below minimum_new_exchanges."
            )
        if type(self.confidence_threshold) not in (int, float):
            raise TypeError("Relationship evaluation confidence_threshold must be numeric.")
        if not 0.90 <= float(self.confidence_threshold) <= 1.0:
            raise ValueError(
                "Relationship evaluation confidence_threshold is outside its fixed range."
            )


@dataclass(frozen=True, slots=True)
class ResonanceInterpersonalShadowSettings:
    """Opt-in switch for non-authoritative interpersonal shadow observation."""

    enabled: bool = False

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("Interpersonal shadow enabled must be a boolean.")


@dataclass(frozen=True, slots=True)
class ResonanceInterpersonalMutationSettings:
    """Opt-in switch for applying eligible interpersonal policy signals."""

    enabled: bool = False

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("Interpersonal mutation enabled must be a boolean.")


@dataclass(frozen=True, slots=True)
class RelationshipBehaviorV2Settings:
    """Default-disabled gate for deterministic relationship prompt guidance."""

    enabled: bool = False

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError("Relationship behavior V2 enabled must be a boolean.")


@dataclass(frozen=True, slots=True)
class PersonaSettings:
    """Validated startup-only AMaS persona settings with no runtime user data."""

    enabled: bool
    prompt_path: Path | None
    prompt_version: str | None
    creator_user_id: int | None
    default_human_resonance: int
    canonical_name: str = ""
    nicknames: tuple[str, ...] = ()
    identity_responses: PersonaIdentityResponseSettings | None = None
    resonance_persistence: ResonancePersistenceSettings = field(
        default_factory=ResonancePersistenceSettings
    )
    resonance_policy: ResonancePolicySettings = field(
        default_factory=ResonancePolicySettings
    )
    resonance_signal_detection: ResonanceSignalDetectionSettings = field(
        default_factory=ResonanceSignalDetectionSettings
    )
    resonance_warning_state: ResonanceWarningStateSettings = field(
        default_factory=ResonanceWarningStateSettings
    )
    resonance_relationship_evaluation: ResonanceRelationshipEvaluationSettings = field(
        default_factory=ResonanceRelationshipEvaluationSettings
    )
    resonance_interpersonal_shadow: ResonanceInterpersonalShadowSettings = field(
        default_factory=ResonanceInterpersonalShadowSettings
    )
    resonance_interpersonal_mutation: ResonanceInterpersonalMutationSettings = field(
        default_factory=ResonanceInterpersonalMutationSettings
    )
    relationship_behavior_v2: RelationshipBehaviorV2Settings = field(
        default_factory=RelationshipBehaviorV2Settings
    )


@dataclass(frozen=True, slots=True)
class TriggerSettings:
    """Validated, startup-only configuration for natural message triggers."""

    names: tuple[str, ...]
    mode: ContextTriggerMode
    case_sensitive: bool
    ignore_bots: bool
    allow_reply_to_bot: bool
    ambient_message_count: int
    allow_slash_ask_in_admin: bool


@dataclass(frozen=True, slots=True)
class ImageSettings:
    """Validated limits for RAM-only Discord attachment image intake."""

    enabled: bool
    max_images_per_message: int
    max_image_bytes: int
    max_total_image_bytes: int
    download_timeout_seconds: float
    allowed_media_types: frozenset[str]


@dataclass(frozen=True, slots=True)
class QwenVisionSettings:
    """Validated non-secret limits for the Qwen vision provider."""

    model: str
    timeout_seconds: float
    max_retries: int
    enable_thinking: bool
    thinking_budget: int
    max_output_tokens: int
    max_images_per_request: int
    max_raw_image_bytes: int
    max_total_raw_image_bytes: int


@dataclass(frozen=True, slots=True)
class QwenTextSettings:
    """Validated non-secret contract for the inactive MM1 Qwen text provider."""

    model: str
    timeout_seconds: float
    max_retries: int
    enable_thinking: bool
    max_output_tokens: int


@dataclass(frozen=True, slots=True)
class QwenCharacterSettings:
    """Validated opt-in contract for the isolated Qwen Character provider."""

    enabled: bool = False
    model: str = QWEN_CHARACTER_MODEL
    temperature: float = QWEN_CHARACTER_DEFAULT_TEMPERATURE
    timeout_seconds: float = QWEN_CHARACTER_DEFAULT_TIMEOUT_SECONDS
    max_retries: int = QWEN_CHARACTER_DEFAULT_MAX_RETRIES
    max_output_tokens: int = QWEN_CHARACTER_DEFAULT_MAX_OUTPUT_TOKENS


@dataclass(frozen=True, slots=True)
class DeepSeekSettings:
    """Validated non-secret DeepSeek text-provider settings."""

    model: str
    base_url: str
    timeout_seconds: float
    max_output_tokens: int = 1200


@dataclass(frozen=True, slots=True)
class OpenAIGPTSettings:
    """Non-secret, opt-in settings for the isolated GPT Premium provider."""

    enabled: bool
    model: str
    base_url: str
    timeout_seconds: float
    max_retries: int
    max_output_tokens: int
    reasoning_effort: str
    max_images_per_request: int
    max_raw_image_bytes: int
    max_total_raw_image_bytes: int


@dataclass(frozen=True, slots=True)
class ProviderSettings:
    """All configured provider-specific non-secret settings."""

    deepseek: DeepSeekSettings
    qwen_vision: QwenVisionSettings
    openai_gpt: OpenAIGPTSettings
    qwen_text: QwenTextSettings | None = None
    qwen_character: QwenCharacterSettings = field(
        default_factory=QwenCharacterSettings
    )


@dataclass(frozen=True, slots=True)
class GPTPremiumSettings:
    """Durable admission limits for explicit `/gpt` requests only."""

    cooldown_hours: int
    user_requests_per_day: int
    guild_requests_per_day: int
    ambient_message_count: int
    allow_images: bool


@dataclass(frozen=True, slots=True)
class ToolSettings:
    """Static, startup-only limits for the restricted Tool Calling subsystem."""

    enabled: bool
    max_tool_rounds: int
    max_tool_calls_per_round: int
    max_total_tool_calls: int
    tool_timeout_seconds: float
    max_tool_result_characters: int
    parallel_read_only_tools: bool
    allow_tools_in_default_chat: bool
    allow_tools_in_gpt_mode: bool


@dataclass(frozen=True, slots=True)
class SearchPolicySettings:
    """Static deterministic-search policy controls; never holds credentials."""

    automatic_detection_enabled: bool
    explicit_command_enabled: bool
    image_clue_extraction_enabled: bool
    force_search_on_correction_request: bool
    force_search_on_verification_request: bool
    force_search_on_recent_time_terms: bool
    force_search_on_price_terms: bool
    force_search_on_version_terms: bool
    force_search_on_law_policy_terms: bool
    force_search_on_news_terms: bool
    auto_search_on_unknown_entity: bool
    max_query_count: int
    max_query_characters: int
    max_clue_characters: int


@dataclass(frozen=True, slots=True)
class LyricsSecondaryProviderSettings:
    """Optional SerpApi Google fallback used only for lyric identification."""

    enabled: bool = False
    provider: str = "serpapi_google"
    max_queries: int = 3
    daily_user_limit: int = 20
    daily_global_limit: int = 200
    country: str = "US"
    language: str = "en"
    safe: str = "active"
    timeout_seconds: float = 20.0
    max_retries: int = 1


@dataclass(frozen=True, slots=True)
class LyricsYouTubeDescriptionFallbackSettings:
    """Bounded YouTube Data API fallback for unresolved lyric lookups."""

    enabled: bool = False
    max_search_queries: int = 5
    max_candidate_videos: int = 20
    max_official_channel_videos: int = 50
    timeout_seconds: float = 10.0
    cache_ttl_minutes: int = 1_440
    # Kept separate from the first-pass query control so the bounded
    # work-hint second pass cannot silently consume general Web Search limits.
    max_total_search_queries: int = 8


@dataclass(frozen=True, slots=True)
class SearchSettings:
    """Validated, non-secret controls for the Brave Web Search integration."""

    enabled: bool
    policy: SearchPolicySettings
    fake_provider_enabled_in_production: bool
    external_text_research_enabled: bool = False
    external_research_max_evidence_chars: int = 12_000
    provider: "BraveSearchProviderSettings" | None = None
    execution: "SearchExecutionSettings" | None = None
    source_preferences: "SearchSourcePreferences" = field(
        default_factory=lambda: SearchSourcePreferences()
    )
    limits: "SearchLimitSettings" = field(
        default_factory=lambda: SearchLimitSettings(3, 30, 200)
    )
    page_fetch: "PageFetchSettings" | None = None
    image_research: "ImageResearchSettings" | None = None
    diagnostic_trace: "TextSearchDiagnosticTraceSettings" = field(
        default_factory=lambda: TextSearchDiagnosticTraceSettings()
    )
    lyrics_secondary_provider: LyricsSecondaryProviderSettings = field(
        default_factory=LyricsSecondaryProviderSettings
    )
    lyrics_youtube_description_fallback: LyricsYouTubeDescriptionFallbackSettings = field(
        default_factory=LyricsYouTubeDescriptionFallbackSettings
    )


@dataclass(frozen=True, slots=True)
class TextSearchDiagnosticTraceSettings:
    """Bounded, owner-only text-search diagnostic trace retention."""

    enabled: bool = True
    retention_minutes: int = 60
    max_records: int = 500
    owner_lookup_enabled: bool = True


@dataclass(frozen=True, slots=True)
class BraveSearchProviderSettings:
    """Brave Web Search transport settings; the API key is never configured here."""

    provider_type: str
    enabled: bool
    base_url: str
    timeout_seconds: float
    max_retries: int
    result_count: int
    max_total_results: int
    country: str | None
    search_lang: str
    ui_lang: str
    safe_search: str
    extra_snippets: bool


@dataclass(frozen=True, slots=True)
class SearchExecutionSettings:
    max_concurrent: int
    queue_timeout_seconds: float
    max_queries_per_request: int
    require_results_for_required_mode: bool
    minimum_usable_results: int
    max_evidence_characters: int
    max_snippet_characters_per_result: int
    max_sources_in_final_answer: int


@dataclass(frozen=True, slots=True)
class SearchSourcePreferences:
    official_domains: tuple[str, ...] = ()
    blocked_domains: tuple[str, ...] = ()
    low_quality_domains: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SearchLimitSettings:
    user_requests_per_minute: int
    user_requests_per_day: int
    guild_requests_per_day: int


@dataclass(frozen=True, slots=True)
class PageFetchSettings:
    """Static, non-secret limits for the Phase 17C HTML/text page fetcher."""

    enabled: bool
    timeout_seconds: float
    connect_timeout_seconds: float
    max_retries: int
    max_redirects: int
    max_concurrent: int
    queue_timeout_seconds: float
    max_pages_per_request: int
    max_response_bytes_per_page: int
    max_total_response_bytes: int
    max_html_characters: int
    max_extracted_characters_per_page: int
    max_total_extracted_characters: int
    max_passages_per_page: int
    max_total_passages: int
    max_passage_characters: int
    min_passage_characters: int
    max_evidence_characters: int
    allowed_content_types: frozenset[str]
    user_agent: str
    trust_environment_proxy: bool
    allow_cross_domain_redirects: bool
    allow_subdomain_redirects: bool
    reject_url_credentials: bool
    reject_non_standard_ports: bool
    enable_prompt_injection_detection: bool


@dataclass(frozen=True, slots=True)
class ImageResearchTriggerSettings:
    """Deterministic opt-in predicates for the Phase 17D image research flow."""

    force_on_explicit_new_entity_language: bool
    force_on_verification_language: bool
    force_on_current_product_questions: bool
    force_on_news_screenshot_questions: bool
    force_on_software_ui_identification: bool
    force_on_model_or_version_identification: bool
    allow_visible_only_questions_without_search: bool


@dataclass(frozen=True, slots=True)
class VisualExtractionSettings:
    max_output_tokens: int
    timeout_seconds: float
    max_retries: int
    max_visible_text_items: int
    max_object_clues: int
    max_distinctive_features: int
    max_candidate_hints: int
    minimum_searchable_confidence: float
    minimum_direct_text_confidence: float


@dataclass(frozen=True, slots=True)
class EntityResolutionSettings:
    enabled: bool
    max_candidates: int
    max_queries_per_candidate: int
    minimum_candidate_score: float
    minimum_confirmed_score: float
    minimum_score_margin: float
    require_page_evidence_for_confirmation: bool
    require_multiple_sources_for_recent_entities: bool


@dataclass(frozen=True, slots=True)
class ImageResearchFinalAnswerSettings:
    max_sources: int
    max_passages: int
    require_visual_evidence_section: bool
    require_external_evidence_section: bool
    show_uncertainty_when_unresolved: bool


@dataclass(frozen=True, slots=True)
class ReverseImageSearchSettings:
    """Non-secret admission controls for an optional reverse-image provider."""

    enabled: bool
    provider: str
    api_key_env: str
    max_results: int
    daily_user_limit: int
    daily_global_limit: int
    fallback_on_insufficient_text_search: bool
    timeout_seconds: float
    max_retries: int
    privacy_notice_enabled: bool


@dataclass(frozen=True, slots=True)
class SerpApiLensConsensusSettings:
    """Bounded scoring controls for request-local Lens title consensus."""

    winner_score_margin_ratio: float = 0.30
    minimum_supporting_results: int = 3
    minimum_supporting_domains: int = 2
    required_top_position: int = 5
    maximum_results_per_domain: int = 2


@dataclass(frozen=True, slots=True)
class SerpApiLensSettings:
    """Non-secret, opt-in limits for SerpApi Google Lens normalization only."""

    enabled: bool
    api_key_env: str
    search_type: str
    country: str
    auto_crop: bool
    safe: str
    max_visual_matches: int
    max_related_content: int
    max_results_per_domain: int
    timeout_seconds: float
    max_retries: int
    daily_user_limit: int
    daily_global_limit: int
    consensus: SerpApiLensConsensusSettings = field(
        default_factory=SerpApiLensConsensusSettings
    )


def _disabled_reverse_image_search_settings() -> ReverseImageSearchSettings:
    """Keep older valid configurations offline until a provider is configured."""
    return ReverseImageSearchSettings(
        enabled=False,
        provider="unavailable",
        api_key_env="GOOGLE_CLOUD_VISION_API_KEY",
        max_results=5,
        daily_user_limit=10,
        daily_global_limit=100,
        fallback_on_insufficient_text_search=True,
        timeout_seconds=15.0,
        max_retries=1,
        privacy_notice_enabled=True,
    )


def _disabled_serpapi_lens_settings() -> SerpApiLensSettings:
    """Keep SerpApi disabled until a later routing phase explicitly opts in."""
    return SerpApiLensSettings(
        enabled=False,
        api_key_env="SERPAPI_API_KEY",
        search_type="all",
        country="TW",
        auto_crop=True,
        safe="active",
        max_visual_matches=15,
        max_related_content=3,
        max_results_per_domain=2,
        timeout_seconds=20.0,
        max_retries=1,
        daily_user_limit=20,
        daily_global_limit=100,
        consensus=SerpApiLensConsensusSettings(),
    )


@dataclass(frozen=True, slots=True)
class ImageResearchSettings:
    """Static, non-secret controls.  This section never holds prompts or keys."""

    enabled: bool
    trigger: ImageResearchTriggerSettings
    visual_extraction: VisualExtractionSettings
    entity_resolution: EntityResolutionSettings
    final_answer: ImageResearchFinalAnswerSettings
    reverse_image_search: ReverseImageSearchSettings = field(
        default_factory=_disabled_reverse_image_search_settings
    )
    serpapi_lens: SerpApiLensSettings = field(
        default_factory=_disabled_serpapi_lens_settings
    )
    diagnostic_trace: "ImageResearchDiagnosticTraceSettings" = field(
        default_factory=lambda: ImageResearchDiagnosticTraceSettings()
    )
    # ``gemini_grounded`` and ``hybrid`` are recognized reserved selections.
    # They remain unavailable until a backend is implemented, at which point
    # the backend router will select them without changing this config shape.
    backend: str = "serpapi_lens"


@dataclass(frozen=True, slots=True)
class ImageResearchDiagnosticTraceSettings:
    """Short-lived diagnostic storage; it never stores images or secrets."""

    enabled: bool = True
    retention_minutes: int = 60
    max_records: int = 500
    owner_lookup_enabled: bool = True


@dataclass(frozen=True, slots=True)
class RoutingSettings:
    """Deterministic modality-to-provider route names."""

    text_provider: str
    image_provider: str


@dataclass(frozen=True, slots=True)
class RateLimitSettings:
    """Validated request, image, and provider-concurrency limits."""

    enabled: bool
    user_requests_per_minute: int
    user_images_per_minute: int
    user_images_per_day: int
    guild_images_per_day: int
    deepseek_max_concurrent: int
    qwen_max_concurrent: int
    gpt_max_concurrent: int = 1
    user_gpt_requests_per_minute: int = 1
    qwen_text_max_concurrent: int = 4


@dataclass(frozen=True, slots=True)
class UsagePricingSettings:
    """Non-secret manual price configuration for usage estimates."""

    currency: str
    deepseek: ProviderPricing
    qwen_vision: ProviderPricing
    qwen_text: ProviderPricing = field(
        default_factory=lambda: ProviderPricing(
            input_per_million_tokens=Decimal("0"),
            output_per_million_tokens=Decimal("0"),
            cached_input_per_million_tokens=None,
        )
    )
    openai_gpt: ProviderPricing = field(
        default_factory=lambda: ProviderPricing(
            input_per_million_tokens=Decimal("0"),
            output_per_million_tokens=Decimal("0"),
            cached_input_per_million_tokens=None,
        )
    )
    brave_search_per_1000_requests: Decimal = Decimal("0")

    @property
    def configured(self) -> bool:
        """A price must be configured for every production provider."""
        return self.deepseek.configured and self.qwen_vision.configured


@dataclass(frozen=True, slots=True)
class CostLimitSettings:
    """Optional soft daily ceilings over already-settled estimated cost."""

    enabled: bool
    global_daily_cost: Decimal | None
    guild_daily_cost: Decimal | None
    user_daily_cost: Decimal | None


@dataclass(frozen=True, slots=True)
class OwnerBypassSettings:
    """Explicit owner-only user-scope usage exemptions."""

    enabled: bool = True
    bypass_user_rate_limits: bool = True
    bypass_user_daily_limits: bool = True
    bypass_user_token_limits: bool = True
    bypass_user_cost_limits: bool = True
    bypass_gpt_cooldown: bool = True


@dataclass(frozen=True, slots=True)
class DailyUsageLimitSettings:
    """Per-user daily limits settled and reserved in the usage ledger."""

    chat_requests_per_user: int = 100
    chat_input_tokens_per_user: int = 300_000
    chat_output_tokens_per_user: int = 60_000
    tool_calls_per_user: int = 40


@dataclass(frozen=True, slots=True)
class GlobalUsageLimitSettings:
    """Optional non-bypassable emergency limits for provider spend protection."""

    chat_requests_per_day: int | None = None
    deepseek_input_tokens_per_day: int | None = None
    deepseek_output_tokens_per_day: int | None = None
    qwen_requests_per_day: int | None = None
    qwen_text_input_tokens_per_day: int | None = None
    qwen_text_output_tokens_per_day: int | None = None


@dataclass(frozen=True, slots=True)
class RuntimeSettings:
    """Model-facing temporal configuration, separate from usage accounting."""

    timezone: ZoneInfo

    def __post_init__(self) -> None:
        if not isinstance(self.timezone, ZoneInfo):
            raise TypeError("Runtime timezone must be a ZoneInfo instance.")


@dataclass(frozen=True, slots=True)
class UsageSettings:
    """Validated persistence, rate, quota, and cost-accounting settings."""

    database_path: Path
    timezone: ZoneInfo
    retention_days: int
    rate_limits: RateLimitSettings
    pricing: UsagePricingSettings
    cost_limits: CostLimitSettings
    owner_bypass: OwnerBypassSettings = field(default_factory=OwnerBypassSettings)
    daily_limits: DailyUsageLimitSettings = field(default_factory=DailyUsageLimitSettings)
    global_limits: GlobalUsageLimitSettings = field(default_factory=GlobalUsageLimitSettings)


@dataclass(frozen=True, slots=True)
class MemoryPersistenceSettings:
    """Validated optional durable text-context settings; no secrets are stored here."""

    enabled: bool
    database_path: Path
    retention_days: int
    max_recent_messages_per_context: int
    cleanup_on_startup: bool
    lazy_load: bool


@dataclass(frozen=True, slots=True)
class MemorySettings:
    """Top-level durable-memory settings reserved for future extensions."""

    persistence: MemoryPersistenceSettings


@dataclass(frozen=True, slots=True)
class OperationsSettings:
    """Validated process-lifecycle settings independent of the host OS."""

    debug: bool
    log_level: str
    shutdown_grace_seconds: float
    health_recent_error_capacity: int


@dataclass(frozen=True, slots=True)
class SafetyClassifierSettings:
    """Closed runtime mode for the non-authoritative safety classifier."""

    mode: str = "off"

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or self.mode not in {"off", "shadow"}:
            raise ValueError("Safety classifier mode must be off or shadow.")


@dataclass(frozen=True, slots=True)
class BotSettings:
    """All immutable settings loaded together for one bot process."""

    context: ContextSettings
    admin: AdminSettings
    persona: PersonaSettings
    trigger: TriggerSettings
    images: ImageSettings
    providers: ProviderSettings
    gpt_premium: GPTPremiumSettings
    tools: ToolSettings
    search: SearchSettings
    routing: RoutingSettings
    runtime: RuntimeSettings
    usage: UsageSettings
    memory: MemorySettings
    operations: OperationsSettings
    safety_classifier: SafetyClassifierSettings
    maintenance: MaintenanceSettings
    updater: UpdaterSettings
    config_schema_version: int


def load_bot_settings(config_path: Path | None = None) -> BotSettings:
    """Load and validate all bot settings from one JSON read."""
    path = config_path or _default_config_path()
    config = _load_json_object(path)
    schema_version = _parse_schema_version(config)
    context = _parse_context_settings(config)
    usage = _parse_usage_settings(config)
    runtime = _parse_runtime_settings(config)
    persona = _parse_persona_settings(config)
    trigger = _parse_trigger_settings(config, persona=persona)
    return BotSettings(
        context=context,
        admin=_parse_admin_settings(config),
        persona=persona,
        trigger=trigger,
        images=_parse_image_settings(config),
        providers=_parse_provider_settings(config),
        gpt_premium=_parse_gpt_premium_settings(config),
        tools=_parse_tool_settings(config),
        search=_parse_search_settings(config),
        routing=_parse_routing_settings(config),
        runtime=runtime,
        usage=usage,
        memory=_parse_memory_settings(config, context=context, usage=usage),
        operations=_parse_operations_settings(config),
        safety_classifier=_parse_safety_classifier_settings(config),
        maintenance=_parse_maintenance_settings(config),
        updater=_parse_updater_settings(config),
        config_schema_version=schema_version,
    )


def load_context_settings(config_path: Path | None = None) -> ContextSettings:
    """Compatibility helper returning the context section from full settings."""
    return load_bot_settings(config_path).context


def _load_json_object(path: Path) -> dict[str, object]:
    try:
        contents = path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ConfigFileNotFoundError(f"Config file not found: {path}") from error
    except (OSError, UnicodeError) as error:
        raise ConfigFileReadError(f"Could not read config file: {path}") from error

    try:
        config = json.loads(contents)
    except json.JSONDecodeError as error:
        raise ConfigJSONError(f"Config file contains invalid JSON: {path}") from error

    if not isinstance(config, dict):
        raise ConfigValidationError("Config root must be a JSON object.")
    return config


def _parse_schema_version(config: dict[str, object]) -> int:
    """Reject unknown schemas instead of guessing a configuration migration."""
    version = config.get("config_schema_version")
    if type(version) is not int or version <= 0:
        raise ConfigValidationError(
            "Config field 'config_schema_version' must be a positive integer."
        )
    if version > SUPPORTED_CONFIG_SCHEMA_VERSION:
        raise ConfigValidationError(
            "Config schema version is newer than this bot supports; upgrade the bot."
        )
    if version < SUPPORTED_CONFIG_SCHEMA_VERSION:
        raise ConfigValidationError(
            "Config schema version is older than this bot supports; migrate the config."
        )
    return version


def _parse_context_settings(config: dict[str, object]) -> ContextSettings:
    context = config.get("context")
    if not isinstance(context, dict):
        raise ConfigValidationError("Config must contain a 'context' object.")

    field_names = (
        "max_messages",
        "max_prompt_tokens",
        "reserved_output_tokens",
        "max_user_input_tokens",
        "summary_trigger_tokens",
        "summary_target_tokens",
        "summary_min_messages",
    )
    values: dict[str, int] = {}
    for field_name in field_names:
        if field_name not in context:
            raise ConfigValidationError(
                f"Config context is missing required field: {field_name}"
            )
        value = context[field_name]
        if type(value) is not int:
            raise ConfigValidationError(
                f"Config field '{field_name}' must be an integer."
            )
        if value <= 0:
            raise ConfigValidationError(
                f"Config field '{field_name}' must be a positive integer."
            )
        values[field_name] = value

    scope_value = context.get("scope", ContextScope.CHANNEL.value)
    if type(scope_value) is not str:
        raise ConfigValidationError("Config field 'scope' must be a string.")
    try:
        scope = ContextScope(scope_value)
    except ValueError as error:
        allowed_scopes = ", ".join(scope.value for scope in ContextScope)
        raise ConfigValidationError(
            "Config field 'scope' must exactly match one of: " f"{allowed_scopes}."
        ) from error

    if values["max_messages"] < 2:
        raise ConfigValidationError("Config field 'max_messages' must be at least 2.")
    if values["reserved_output_tokens"] >= values["max_prompt_tokens"]:
        raise ConfigValidationError(
            "Config field 'reserved_output_tokens' must be less than "
            "'max_prompt_tokens'."
        )
    available_input_tokens = (
        values["max_prompt_tokens"] - values["reserved_output_tokens"]
    )
    if values["summary_trigger_tokens"] >= available_input_tokens:
        raise ConfigValidationError(
            "Config field 'summary_trigger_tokens' must be less than the "
            "available input-token budget."
        )
    if values["summary_target_tokens"] >= values["summary_trigger_tokens"]:
        raise ConfigValidationError(
            "Config field 'summary_target_tokens' must be less than "
            "'summary_trigger_tokens'."
        )
    if values["summary_min_messages"] < 2:
        raise ConfigValidationError(
            "Config field 'summary_min_messages' must be at least 2."
        )

    return ContextSettings(**values, scope=scope)


def _parse_admin_settings(config: dict[str, object]) -> AdminSettings:
    admin = config.get("admin")
    if not isinstance(admin, dict):
        raise ConfigValidationError("Config must contain an 'admin' object.")

    return AdminSettings(
        owner_user_ids=_parse_id_set(admin, "owner_user_ids"),
        admin_channel_ids=_parse_id_set(admin, "admin_channel_ids"),
    )


def _parse_persona_settings(config: dict[str, object]) -> PersonaSettings:
    """Validate persona metadata while deferring prompt I/O to ``PromptBuilder``."""
    raw = config.get("persona", {"enabled": False})
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config persona must be an object.")
    enabled = raw.get("enabled", False)
    if type(enabled) is not bool:
        raise ConfigValidationError("Config persona field 'enabled' must be a boolean.")
    if not enabled:
        raw_detection = raw.get("resonance_signal_detection")
        detection = (
            ResonanceSignalDetectionSettings()
            if raw_detection is None
            else _parse_resonance_signal_detection_settings(raw_detection)
        )
        raw_warning_state = raw.get("resonance_warning_state")
        warning_state = (
            ResonanceWarningStateSettings()
            if raw_warning_state is None
            else _parse_resonance_warning_state_settings(raw_warning_state)
        )
        raw_relationship = raw.get("resonance_relationship_evaluation")
        relationship_evaluation = (
            ResonanceRelationshipEvaluationSettings()
            if "resonance_relationship_evaluation" not in raw
            else _parse_resonance_relationship_evaluation_settings(raw_relationship)
        )
        raw_interpersonal_shadow = raw.get("resonance_interpersonal_shadow")
        interpersonal_shadow = (
            ResonanceInterpersonalShadowSettings()
            if "resonance_interpersonal_shadow" not in raw
            else _parse_resonance_interpersonal_shadow_settings(
                raw_interpersonal_shadow
            )
        )
        raw_interpersonal_mutation = raw.get("resonance_interpersonal_mutation")
        interpersonal_mutation = (
            ResonanceInterpersonalMutationSettings()
            if "resonance_interpersonal_mutation" not in raw
            else _parse_resonance_interpersonal_mutation_settings(
                raw_interpersonal_mutation
            )
        )
        raw_relationship_behavior = raw.get("relationship_behavior_v2")
        relationship_behavior = (
            RelationshipBehaviorV2Settings()
            if "relationship_behavior_v2" not in raw
            else _parse_relationship_behavior_v2_settings(raw_relationship_behavior)
        )
        if interpersonal_mutation.enabled and not interpersonal_shadow.enabled:
            raise ConfigValidationError(
                "Enabled interpersonal mutation requires enabled interpersonal shadow."
            )
        return PersonaSettings(
            enabled=False,
            prompt_path=None,
            prompt_version=None,
            creator_user_id=None,
            default_human_resonance=50,
            resonance_signal_detection=detection,
            resonance_warning_state=warning_state,
            resonance_relationship_evaluation=relationship_evaluation,
            resonance_interpersonal_shadow=interpersonal_shadow,
            resonance_interpersonal_mutation=interpersonal_mutation,
            relationship_behavior_v2=relationship_behavior,
        )

    prompt_path = raw.get("prompt_path")
    prompt_version = raw.get("prompt_version")
    creator_user_id = raw.get("creator_user_id")
    default_human_resonance = raw.get("default_human_resonance", 50)
    canonical_name = _parse_persona_name(raw.get("canonical_name"), "canonical_name")
    raw_nicknames = raw.get("nicknames")
    if not isinstance(raw_nicknames, list) or not raw_nicknames:
        raise ConfigValidationError("Enabled persona requires a non-empty nicknames list.")
    nicknames = tuple(
        _parse_persona_name(raw_nickname, "nicknames")
        for raw_nickname in raw_nicknames
    )
    normalized_persona_names = [canonical_name.casefold(), *(name.casefold() for name in nicknames)]
    if len(normalized_persona_names) != len(set(normalized_persona_names)):
        raise ConfigValidationError(
            "Persona canonical_name and nicknames must be unique under Unicode casefold."
        )
    if not isinstance(prompt_path, str) or not prompt_path.strip():
        raise ConfigValidationError("Enabled persona requires non-blank prompt_path.")
    if not isinstance(prompt_version, str) or not prompt_version.strip():
        raise ConfigValidationError("Enabled persona requires non-blank prompt_version.")
    if type(creator_user_id) is not int or creator_user_id <= 0:
        raise ConfigValidationError("Enabled persona requires positive creator_user_id.")
    if (
        type(default_human_resonance) is not int
        or not 15 <= default_human_resonance <= 80
    ):
        raise ConfigValidationError(
            "Persona default_human_resonance must be an integer from 15 through 80."
        )
    configured_path = Path(prompt_path.strip())
    identity_responses = _parse_persona_identity_responses(
        raw.get("identity_responses")
    )
    resonance_persistence = _parse_resonance_persistence_settings(
        raw.get("resonance_persistence")
    )
    resonance_policy = _parse_resonance_policy_settings(raw.get("resonance_policy"))
    resonance_signal_detection = _parse_resonance_signal_detection_settings(
        raw.get("resonance_signal_detection")
    )
    resonance_warning_state = _parse_resonance_warning_state_settings(
        raw.get("resonance_warning_state")
    )
    raw_relationship = raw.get("resonance_relationship_evaluation")
    relationship_evaluation = (
        ResonanceRelationshipEvaluationSettings()
        if "resonance_relationship_evaluation" not in raw
        else _parse_resonance_relationship_evaluation_settings(raw_relationship)
    )
    raw_interpersonal_shadow = raw.get("resonance_interpersonal_shadow")
    interpersonal_shadow = (
        ResonanceInterpersonalShadowSettings()
        if "resonance_interpersonal_shadow" not in raw
        else _parse_resonance_interpersonal_shadow_settings(raw_interpersonal_shadow)
    )
    raw_interpersonal_mutation = raw.get("resonance_interpersonal_mutation")
    interpersonal_mutation = (
        ResonanceInterpersonalMutationSettings()
        if "resonance_interpersonal_mutation" not in raw
        else _parse_resonance_interpersonal_mutation_settings(raw_interpersonal_mutation)
    )
    raw_relationship_behavior = raw.get("relationship_behavior_v2")
    relationship_behavior = (
        RelationshipBehaviorV2Settings()
        if "relationship_behavior_v2" not in raw
        else _parse_relationship_behavior_v2_settings(raw_relationship_behavior)
    )
    if interpersonal_mutation.enabled and not interpersonal_shadow.enabled:
        raise ConfigValidationError(
            "Enabled interpersonal mutation requires enabled interpersonal shadow."
        )
    return PersonaSettings(
        enabled=True,
        prompt_path=(
            configured_path
            if configured_path.is_absolute()
            else _project_root() / configured_path
        ),
        prompt_version=prompt_version.strip(),
        creator_user_id=creator_user_id,
        default_human_resonance=default_human_resonance,
        canonical_name=canonical_name,
        nicknames=nicknames,
        identity_responses=identity_responses,
        resonance_persistence=resonance_persistence,
        resonance_policy=resonance_policy,
        resonance_signal_detection=resonance_signal_detection,
        resonance_warning_state=resonance_warning_state,
        resonance_relationship_evaluation=relationship_evaluation,
        resonance_interpersonal_shadow=interpersonal_shadow,
        resonance_interpersonal_mutation=interpersonal_mutation,
        relationship_behavior_v2=relationship_behavior,
    )


def _parse_resonance_persistence_settings(
    raw: object,
) -> ResonancePersistenceSettings:
    """Validate dedicated, optional persona resonance persistence configuration."""
    if raw is None:
        return ResonancePersistenceSettings()
    if not isinstance(raw, dict):
        raise ConfigValidationError("Persona resonance_persistence must be an object.")
    enabled = raw.get("enabled", False)
    if type(enabled) is not bool:
        raise ConfigValidationError(
            "Persona resonance_persistence enabled must be a boolean."
        )
    if not enabled:
        return ResonancePersistenceSettings(enabled=False, database_path=None)
    database_path = raw.get("database_path")
    if not isinstance(database_path, str) or not database_path.strip():
        raise ConfigValidationError(
            "Enabled persona resonance_persistence requires non-blank database_path."
        )
    configured_path = Path(database_path.strip())
    return ResonancePersistenceSettings(
        enabled=True,
        database_path=(
            configured_path
            if configured_path.is_absolute()
            else _project_root() / configured_path
        ),
    )


def _parse_resonance_policy_settings(raw: object) -> ResonancePolicySettings:
    """Validate the fixed, non-mutating resonance policy configuration."""
    if not isinstance(raw, dict):
        raise ConfigValidationError("Enabled persona requires a resonance_policy object.")

    required_fields = {
        "enabled",
        "mode",
        "positive_daily_cap",
        "negative_daily_cap",
        "positive_cooldown_seconds",
        "negative_cooldown_seconds",
    }
    missing_fields = required_fields.difference(raw)
    unsupported_fields = set(raw).difference(required_fields)
    if missing_fields or unsupported_fields:
        raise ConfigValidationError(
            "Persona resonance_policy must contain exactly the supported fixed policy settings."
        )

    enabled = raw["enabled"]
    mode = raw["mode"]
    positive_daily_cap = raw["positive_daily_cap"]
    negative_daily_cap = raw["negative_daily_cap"]
    positive_cooldown_seconds = raw["positive_cooldown_seconds"]
    negative_cooldown_seconds = raw["negative_cooldown_seconds"]

    try:
        return ResonancePolicySettings(
            enabled=enabled,
            mode=mode,
            positive_daily_cap=positive_daily_cap,
            negative_daily_cap=negative_daily_cap,
            positive_cooldown_seconds=positive_cooldown_seconds,
            negative_cooldown_seconds=negative_cooldown_seconds,
        )
    except (TypeError, ValueError) as error:
        raise ConfigValidationError(
            "Persona resonance_policy has an invalid fixed policy value."
        ) from error


def _parse_resonance_signal_detection_settings(
    raw: object,
) -> ResonanceSignalDetectionSettings:
    """Validate the fixed, content-free trusted signal detector switch."""
    if not isinstance(raw, dict):
        raise ConfigValidationError(
            "Enabled persona requires a resonance_signal_detection object."
        )
    required_fields = {"enabled"}
    if set(raw) != required_fields:
        raise ConfigValidationError(
            "Persona resonance_signal_detection must contain only enabled."
        )
    try:
        return ResonanceSignalDetectionSettings(enabled=raw["enabled"])
    except (TypeError, ValueError) as error:
        raise ConfigValidationError(
            "Persona resonance_signal_detection has an invalid fixed value."
        ) from error


def _parse_resonance_warning_state_settings(
    raw: object,
) -> ResonanceWarningStateSettings:
    """Validate the small, fixed warning-state settings object without free-form policy."""
    if not isinstance(raw, dict):
        raise ConfigValidationError(
            "Enabled persona requires a resonance_warning_state object."
        )
    required_fields = {"enabled", "active_window_seconds"}
    if set(raw) != required_fields:
        raise ConfigValidationError(
            "Persona resonance_warning_state must contain only its fixed settings."
        )
    try:
        return ResonanceWarningStateSettings(
            enabled=raw["enabled"],
            active_window_seconds=raw["active_window_seconds"],
        )
    except (TypeError, ValueError) as error:
        raise ConfigValidationError(
            "Persona resonance_warning_state has an invalid fixed value."
        ) from error


def _parse_resonance_relationship_evaluation_settings(
    raw: object,
) -> ResonanceRelationshipEvaluationSettings:
    """Validate the fixed, opt-in relationship evaluator cadence contract."""
    if not isinstance(raw, dict):
        raise ConfigValidationError(
            "Enabled persona requires a resonance_relationship_evaluation object."
        )
    required_fields = {
        "enabled",
        "minimum_new_exchanges",
        "minimum_interval_seconds",
        "window_max_exchanges",
        "confidence_threshold",
    }
    if set(raw) != required_fields:
        raise ConfigValidationError(
            "Persona resonance_relationship_evaluation must contain only its fixed settings."
        )
    try:
        return ResonanceRelationshipEvaluationSettings(
            enabled=raw["enabled"],
            minimum_new_exchanges=raw["minimum_new_exchanges"],
            minimum_interval_seconds=raw["minimum_interval_seconds"],
            window_max_exchanges=raw["window_max_exchanges"],
            confidence_threshold=raw["confidence_threshold"],
        )
    except (TypeError, ValueError) as error:
        raise ConfigValidationError(
            "Persona resonance_relationship_evaluation has an invalid fixed value."
        ) from error


def _parse_resonance_interpersonal_shadow_settings(
    raw: object,
) -> ResonanceInterpersonalShadowSettings:
    """Validate the single shadow-only interpersonal runtime gate."""
    if not isinstance(raw, dict) or set(raw) != {"enabled"}:
        raise ConfigValidationError(
            "Persona resonance_interpersonal_shadow must contain only enabled."
        )
    try:
        return ResonanceInterpersonalShadowSettings(enabled=raw["enabled"])
    except (TypeError, ValueError) as error:
        raise ConfigValidationError(
            "Persona resonance_interpersonal_shadow has an invalid enabled value."
        ) from error


def _parse_resonance_interpersonal_mutation_settings(
    raw: object,
) -> ResonanceInterpersonalMutationSettings:
    """Validate the separate, default-disabled interpersonal mutation gate."""
    if not isinstance(raw, dict) or set(raw) != {"enabled"}:
        raise ConfigValidationError(
            "Persona resonance_interpersonal_mutation must contain only enabled."
        )
    try:
        return ResonanceInterpersonalMutationSettings(enabled=raw["enabled"])
    except (TypeError, ValueError) as error:
        raise ConfigValidationError(
            "Persona resonance_interpersonal_mutation has an invalid enabled value."
        ) from error


def _parse_relationship_behavior_v2_settings(
    raw: object,
) -> RelationshipBehaviorV2Settings:
    """Validate the separate, backward-compatible descriptor injection gate."""
    if not isinstance(raw, dict) or set(raw) != {"enabled"}:
        raise ConfigValidationError(
            "Persona relationship_behavior_v2 must contain only enabled."
        )
    try:
        return RelationshipBehaviorV2Settings(enabled=raw["enabled"])
    except (TypeError, ValueError) as error:
        raise ConfigValidationError(
            "Persona relationship_behavior_v2 has an invalid enabled value."
        ) from error


def _parse_persona_name(value: object, field_name: str) -> str:
    """Accept one safe, single-token AMaS display name without rewriting it."""
    if not isinstance(value, str) or not value:
        raise ConfigValidationError(f"Enabled persona requires non-blank {field_name}.")
    if any(
        character.isspace() or category(character).startswith("C")
        for character in value
    ):
        raise ConfigValidationError(
            f"Persona field '{field_name}' must not contain whitespace or control characters."
        )
    return value


def _parse_persona_identity_responses(
    value: object,
) -> PersonaIdentityResponseSettings:
    """Validate bounded literal replies without logging their sensitive wording."""
    if not isinstance(value, dict):
        raise ConfigValidationError("Enabled persona requires identity_responses object.")
    return PersonaIdentityResponseSettings(
        protected_model_identity=_parse_persona_identity_response(
            value.get("protected_model_identity"), "protected_model_identity"
        ),
        self_introduction=_parse_persona_identity_response(
            value.get("self_introduction"), "self_introduction"
        ),
    )


def _parse_persona_identity_response(value: object, field_name: str) -> str:
    """Accept only a short, printable multiline local response."""
    if not isinstance(value, str) or not value.strip():
        raise ConfigValidationError(
            f"Persona identity response '{field_name}' must be non-blank."
        )
    if len(value) > 2_000:
        raise ConfigValidationError(
            f"Persona identity response '{field_name}' exceeds 2000 characters."
        )
    if "\r" in value or any(
        category(character).startswith("C") and character != "\n"
        for character in value
    ):
        raise ConfigValidationError(
            f"Persona identity response '{field_name}' contains an unsupported control character."
        )
    return value


def _parse_id_set(admin: dict[str, object], field_name: str) -> frozenset[int]:
    value = admin.get(field_name)
    if not isinstance(value, list):
        raise ConfigValidationError(
            f"Config admin field '{field_name}' must be a non-empty list of IDs."
        )
    if not value:
        raise ConfigValidationError(
            f"Config admin field '{field_name}' must not be empty."
        )

    identifiers: set[int] = set()
    for identifier in value:
        if type(identifier) is not int or identifier <= 0:
            raise ConfigValidationError(
                f"Config admin field '{field_name}' must contain positive integer IDs."
            )
        identifiers.add(identifier)

    # Duplicate IDs are deliberately normalized to one immutable membership set.
    return frozenset(identifiers)


def _parse_trigger_settings(
    config: dict[str, object], *, persona: PersonaSettings | None = None
) -> TriggerSettings:
    trigger = config.get("trigger")
    if not isinstance(trigger, dict):
        raise ConfigValidationError("Config must contain a 'trigger' object.")

    raw_names = trigger.get("names")
    if not isinstance(raw_names, list) or not raw_names:
        raise ConfigValidationError(
            "Config trigger field 'names' must be a non-empty list of names."
        )
    names: list[str] = []
    for raw_name in raw_names:
        if type(raw_name) is not str:
            raise ConfigValidationError(
                "Config trigger field 'names' must contain strings."
            )
        name = raw_name.strip()
        if not name:
            raise ConfigValidationError(
                "Config trigger field 'names' must not contain blank names."
            )
        if name not in names:
            names.append(name)

    mode_value = trigger.get("mode", ContextTriggerMode.CONTAINS.value)
    if type(mode_value) is not str:
        raise ConfigValidationError("Config trigger field 'mode' must be a string.")
    try:
        mode = ContextTriggerMode(mode_value)
    except ValueError as error:
        allowed_modes = ", ".join(mode.value for mode in ContextTriggerMode)
        raise ConfigValidationError(
            "Config trigger field 'mode' must exactly match one of: "
            f"{allowed_modes}."
        ) from error

    boolean_fields = (
        ("case_sensitive", False),
        ("ignore_bots", True),
        ("allow_reply_to_bot", True),
        ("allow_slash_ask_in_admin", True),
    )
    booleans: dict[str, bool] = {}
    for field_name, default in boolean_fields:
        value = trigger.get(field_name, default)
        if type(value) is not bool:
            raise ConfigValidationError(
                f"Config trigger field '{field_name}' must be a boolean."
            )
        booleans[field_name] = value

    if not booleans["ignore_bots"]:
        raise ConfigValidationError(
            "Config trigger field 'ignore_bots' must remain true for safe message handling."
        )

    if not booleans["case_sensitive"]:
        casefolded_names: set[str] = set()
        casefolded_unique_names: list[str] = []
        for name in names:
            casefolded_name = name.casefold()
            if casefolded_name not in casefolded_names:
                casefolded_names.add(casefolded_name)
                casefolded_unique_names.append(name)
        names = casefolded_unique_names

    ambient_message_count = trigger.get("ambient_message_count", 5)
    if type(ambient_message_count) is not int or ambient_message_count < 0:
        raise ConfigValidationError(
            "Config trigger field 'ambient_message_count' must be a non-negative integer."
        )

    settings = TriggerSettings(
        names=tuple(names),
        mode=mode,
        case_sensitive=booleans["case_sensitive"],
        ignore_bots=booleans["ignore_bots"],
        allow_reply_to_bot=booleans["allow_reply_to_bot"],
        ambient_message_count=ambient_message_count,
        allow_slash_ask_in_admin=booleans["allow_slash_ask_in_admin"],
    )
    if persona is not None and persona.enabled:
        settings = TriggerSettings(
            names=_validated_persona_trigger_names(settings, persona),
            mode=settings.mode,
            case_sensitive=settings.case_sensitive,
            ignore_bots=settings.ignore_bots,
            allow_reply_to_bot=settings.allow_reply_to_bot,
            ambient_message_count=settings.ambient_message_count,
            allow_slash_ask_in_admin=settings.allow_slash_ask_in_admin,
        )
    return settings


def _validated_persona_trigger_names(
    trigger: TriggerSettings, persona: PersonaSettings
) -> tuple[str, ...]:
    """Require natural-message triggers to be exactly the configured persona names."""
    expected_names = (persona.canonical_name, *persona.nicknames)
    normalize = (lambda value: value) if trigger.case_sensitive else str.casefold
    if tuple(normalize(name) for name in trigger.names) != tuple(
        normalize(name) for name in expected_names
    ):
        raise ConfigValidationError(
            "Enabled persona trigger.names must exactly match canonical_name followed by nicknames."
        )
    # The persona contract owns display casing.  This keeps trigger telemetry
    # stable even when an equivalent case-insensitive JSON spelling was used.
    return expected_names


def _parse_image_settings(config: dict[str, object]) -> ImageSettings:
    images = config.get("images")
    if not isinstance(images, dict):
        raise ConfigValidationError("Config must contain an 'images' object.")

    enabled = images.get("enabled")
    if type(enabled) is not bool:
        raise ConfigValidationError("Config images field 'enabled' must be a boolean.")

    positive_integer_fields = (
        "max_images_per_message",
        "max_image_bytes",
        "max_total_image_bytes",
    )
    integer_values: dict[str, int] = {}
    for field_name in positive_integer_fields:
        value = images.get(field_name)
        if type(value) is not int or value <= 0:
            raise ConfigValidationError(
                f"Config images field '{field_name}' must be a positive integer."
            )
        integer_values[field_name] = value

    if integer_values["max_images_per_message"] > 4:
        raise ConfigValidationError(
            "Config images field 'max_images_per_message' must not exceed 4."
        )
    if integer_values["max_image_bytes"] > 8_388_608:
        raise ConfigValidationError(
            "Config images field 'max_image_bytes' must not exceed 8388608."
        )
    if integer_values["max_total_image_bytes"] > 16_777_216:
        raise ConfigValidationError(
            "Config images field 'max_total_image_bytes' must not exceed 16777216."
        )
    if integer_values["max_total_image_bytes"] < integer_values["max_image_bytes"]:
        raise ConfigValidationError(
            "Config images field 'max_total_image_bytes' must be at least "
            "'max_image_bytes'."
        )

    timeout = images.get("download_timeout_seconds")
    if type(timeout) not in (int, float) or timeout <= 0:
        raise ConfigValidationError(
            "Config images field 'download_timeout_seconds' must be a positive number."
        )
    if timeout > 15:
        raise ConfigValidationError(
            "Config images field 'download_timeout_seconds' must not exceed 15."
        )

    raw_media_types = images.get("allowed_media_types")
    if not isinstance(raw_media_types, list) or not raw_media_types:
        raise ConfigValidationError(
            "Config images field 'allowed_media_types' must be a non-empty list."
        )
    supported_media_types = frozenset({"image/jpeg", "image/png", "image/webp"})
    normalized_media_types: set[str] = set()
    for raw_media_type in raw_media_types:
        if type(raw_media_type) is not str:
            raise ConfigValidationError(
                "Config images field 'allowed_media_types' must contain strings."
            )
        media_type = raw_media_type.split(";", 1)[0].strip().lower()
        if not media_type or media_type not in supported_media_types:
            raise ConfigValidationError(
                "Config images field 'allowed_media_types' may only contain JPEG, PNG, "
                "or WEBP media types."
            )
        normalized_media_types.add(media_type)

    return ImageSettings(
        enabled=enabled,
        max_images_per_message=integer_values["max_images_per_message"],
        max_image_bytes=integer_values["max_image_bytes"],
        max_total_image_bytes=integer_values["max_total_image_bytes"],
        download_timeout_seconds=float(timeout),
        allowed_media_types=frozenset(normalized_media_types),
    )


def _parse_provider_settings(config: dict[str, object]) -> ProviderSettings:
    providers = config.get("providers")
    if not isinstance(providers, dict):
        raise ConfigValidationError("Config must contain a 'providers' object.")
    deepseek = providers.get("deepseek")
    if not isinstance(deepseek, dict):
        raise ConfigValidationError("Config providers must contain a 'deepseek' object.")
    deepseek_model = deepseek.get("model")
    if deepseek_model != DEEPSEEK_FLASH_MODEL:
        raise ConfigValidationError(
            "Config deepseek field 'model' must be 'deepseek-v4-flash'."
        )
    deepseek_base_url = deepseek.get("base_url")
    if not isinstance(deepseek_base_url, str) or not deepseek_base_url.strip():
        raise ConfigValidationError(
            "Config deepseek field 'base_url' must be a non-blank HTTPS URL."
        )
    parsed_deepseek_base_url = urlparse(deepseek_base_url.strip())
    if (
        parsed_deepseek_base_url.scheme != "https"
        or not parsed_deepseek_base_url.netloc
    ):
        raise ConfigValidationError(
            "Config deepseek field 'base_url' must be a valid HTTPS URL."
        )
    deepseek_timeout = deepseek.get("timeout_seconds")
    if type(deepseek_timeout) not in (int, float) or deepseek_timeout <= 0:
        raise ConfigValidationError(
            "Config deepseek field 'timeout_seconds' must be a positive number."
        )

    qwen_text_settings: QwenTextSettings | None = None
    qwen_text = providers.get("qwen_text")
    if qwen_text is None:
        qwen_text_settings = QwenTextSettings(
            model=QWEN_TEXT_INITIAL_MODEL,
            timeout_seconds=QWEN_TEXT_DEFAULT_TIMEOUT_SECONDS,
            max_retries=QWEN_TEXT_DEFAULT_MAX_RETRIES,
            enable_thinking=QWEN_TEXT_DEFAULT_ENABLE_THINKING,
            max_output_tokens=QWEN_TEXT_DEFAULT_MAX_OUTPUT_TOKENS,
        )
    else:
        if not isinstance(qwen_text, dict):
            raise ConfigValidationError(
                "Config qwen_text provider must be an object when present."
            )
        qwen_text_model = qwen_text.get("model")
        if qwen_text_model != QWEN_TEXT_INITIAL_MODEL:
            raise ConfigValidationError(
                f"Config qwen_text field 'model' must be '{QWEN_TEXT_INITIAL_MODEL}'."
            )
        qwen_text_timeout = qwen_text.get("timeout_seconds")
        if (
            type(qwen_text_timeout) not in (int, float)
            or qwen_text_timeout <= 0
        ):
            raise ConfigValidationError(
                "Config qwen_text field 'timeout_seconds' must be a positive number."
            )
        qwen_text_retries = qwen_text.get("max_retries")
        if type(qwen_text_retries) is not int or qwen_text_retries != 0:
            raise ConfigValidationError(
                "Config qwen_text field 'max_retries' must be 0."
            )
        qwen_text_thinking = qwen_text.get("enable_thinking")
        if qwen_text_thinking is not False:
            raise ConfigValidationError(
                "Config qwen_text field 'enable_thinking' must be false."
            )
        qwen_text_max_output = qwen_text.get("max_output_tokens")
        if (
            type(qwen_text_max_output) is not int
            or not 128 <= qwen_text_max_output <= 4096
        ):
            raise ConfigValidationError(
                "Config qwen_text field 'max_output_tokens' must be between 128 and 4096."
            )
        qwen_text_settings = QwenTextSettings(
            model=qwen_text_model,
            timeout_seconds=float(qwen_text_timeout),
            max_retries=qwen_text_retries,
            enable_thinking=qwen_text_thinking,
            max_output_tokens=qwen_text_max_output,
        )

    qwen_character = providers.get("qwen_character")
    if qwen_character is None:
        qwen_character_settings = QwenCharacterSettings()
    else:
        if not isinstance(qwen_character, dict):
            raise ConfigValidationError(
                "Config qwen_character provider must be an object when present."
            )
        expected_character_fields = {
            "enabled",
            "model",
            "temperature",
            "timeout_seconds",
            "max_retries",
            "max_output_tokens",
        }
        if set(qwen_character) != expected_character_fields:
            raise ConfigValidationError(
                "Config qwen_character provider must contain only enabled, model, "
                "temperature, timeout_seconds, max_retries, and max_output_tokens."
            )
        qwen_character_enabled = qwen_character.get("enabled")
        if type(qwen_character_enabled) is not bool:
            raise ConfigValidationError(
                "Config qwen_character field 'enabled' must be a boolean."
            )
        qwen_character_model = qwen_character.get("model")
        if qwen_character_model != QWEN_CHARACTER_MODEL:
            raise ConfigValidationError(
                "Config qwen_character field 'model' must be "
                f"'{QWEN_CHARACTER_MODEL}'."
            )
        qwen_character_temperature = qwen_character.get("temperature")
        if (
            type(qwen_character_temperature) not in (int, float)
            or not 0 <= qwen_character_temperature < 2
        ):
            raise ConfigValidationError(
                "Config qwen_character field 'temperature' must be a finite number "
                "greater than or equal to 0 and less than 2."
            )
        qwen_character_timeout = qwen_character.get("timeout_seconds")
        if (
            type(qwen_character_timeout) not in (int, float)
            or qwen_character_timeout <= 0
        ):
            raise ConfigValidationError(
                "Config qwen_character field 'timeout_seconds' must be a positive number."
            )
        qwen_character_retries = qwen_character.get("max_retries")
        if type(qwen_character_retries) is not int or qwen_character_retries != 0:
            raise ConfigValidationError(
                "Config qwen_character field 'max_retries' must be 0."
            )
        qwen_character_max_output = qwen_character.get("max_output_tokens")
        if (
            type(qwen_character_max_output) is not int
            or not 128 <= qwen_character_max_output <= 4096
        ):
            raise ConfigValidationError(
                "Config qwen_character field 'max_output_tokens' must be between 128 and 4096."
            )
        qwen_character_settings = QwenCharacterSettings(
            enabled=qwen_character_enabled,
            model=qwen_character_model,
            temperature=float(qwen_character_temperature),
            timeout_seconds=float(qwen_character_timeout),
            max_retries=qwen_character_retries,
            max_output_tokens=qwen_character_max_output,
        )

    qwen_vision = providers.get("qwen_vision")
    if not isinstance(qwen_vision, dict):
        raise ConfigValidationError(
            "Config providers must contain a 'qwen_vision' object."
        )

    model = qwen_vision.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ConfigValidationError(
            "Config qwen_vision field 'model' must be a non-blank string."
        )

    timeout_seconds = qwen_vision.get("timeout_seconds")
    if type(timeout_seconds) not in (int, float) or timeout_seconds <= 0:
        raise ConfigValidationError(
            "Config qwen_vision field 'timeout_seconds' must be a positive number."
        )

    max_retries = qwen_vision.get("max_retries")
    if type(max_retries) is not int or max_retries < 0:
        raise ConfigValidationError(
            "Config qwen_vision field 'max_retries' must be a non-negative integer."
        )

    enable_thinking = qwen_vision.get("enable_thinking")
    if type(enable_thinking) is not bool:
        raise ConfigValidationError(
            "Config qwen_vision field 'enable_thinking' must be a boolean."
        )

    positive_integer_fields = (
        "thinking_budget",
        "max_output_tokens",
        "max_images_per_request",
        "max_raw_image_bytes",
        "max_total_raw_image_bytes",
    )
    integer_values: dict[str, int] = {}
    for field_name in positive_integer_fields:
        value = qwen_vision.get(field_name)
        if type(value) is not int or value <= 0:
            raise ConfigValidationError(
                f"Config qwen_vision field '{field_name}' must be a positive integer."
            )
        integer_values[field_name] = value

    if integer_values["max_images_per_request"] > 4:
        raise ConfigValidationError(
            "Config qwen_vision field 'max_images_per_request' must not exceed 4."
        )
    if not 128 <= integer_values["max_output_tokens"] <= 4096:
        raise ConfigValidationError(
            "Config qwen_vision field 'max_output_tokens' must be between 128 and 4096."
        )
    if integer_values["max_raw_image_bytes"] > 7_000_000:
        raise ConfigValidationError(
            "Config qwen_vision field 'max_raw_image_bytes' must not exceed 7000000."
        )
    if integer_values["max_total_raw_image_bytes"] > 16_000_000:
        raise ConfigValidationError(
            "Config qwen_vision field 'max_total_raw_image_bytes' must not exceed 16000000."
        )
    if (
        integer_values["max_total_raw_image_bytes"]
        < integer_values["max_raw_image_bytes"]
    ):
        raise ConfigValidationError(
            "Config qwen_vision field 'max_total_raw_image_bytes' must be at least "
            "'max_raw_image_bytes'."
        )

    openai_gpt = providers.get("openai_gpt")
    if not isinstance(openai_gpt, dict):
        raise ConfigValidationError(
            "Config providers must contain an 'openai_gpt' object."
        )
    enabled = openai_gpt.get("enabled")
    if type(enabled) is not bool:
        raise ConfigValidationError("Config openai_gpt field 'enabled' must be a boolean.")
    if openai_gpt.get("model") != "gpt-5.5":
        raise ConfigValidationError("Config openai_gpt field 'model' must be 'gpt-5.5'.")
    base_url = openai_gpt.get("base_url")
    if base_url != "https://api.openai.com/v1":
        raise ConfigValidationError(
            "Config openai_gpt field 'base_url' must be 'https://api.openai.com/v1'."
        )
    timeout = openai_gpt.get("timeout_seconds")
    if type(timeout) not in (int, float) or timeout <= 0:
        raise ConfigValidationError("Config openai_gpt field 'timeout_seconds' must be positive.")
    max_retries = openai_gpt.get("max_retries")
    if type(max_retries) is not int or max_retries != 0:
        raise ConfigValidationError("Config openai_gpt field 'max_retries' must be 0.")
    max_output = openai_gpt.get("max_output_tokens")
    if type(max_output) is not int or not 128 <= max_output <= 4096:
        raise ConfigValidationError(
            "Config openai_gpt field 'max_output_tokens' must be between 128 and 4096."
        )
    effort = openai_gpt.get("reasoning_effort")
    if effort not in {"none", "low", "medium", "high", "xhigh"}:
        raise ConfigValidationError("Config openai_gpt field 'reasoning_effort' is invalid.")
    image_values: dict[str, int] = {}
    for field_name in (
        "max_images_per_request",
        "max_raw_image_bytes",
        "max_total_raw_image_bytes",
    ):
        value = openai_gpt.get(field_name)
        if type(value) is not int or value <= 0:
            raise ConfigValidationError(
                f"Config openai_gpt field '{field_name}' must be a positive integer."
            )
        image_values[field_name] = value
    if image_values["max_images_per_request"] > 4:
        raise ConfigValidationError("Config openai_gpt field 'max_images_per_request' must not exceed 4.")
    if image_values["max_raw_image_bytes"] > 7_000_000:
        raise ConfigValidationError("Config openai_gpt field 'max_raw_image_bytes' must not exceed 7000000.")
    if image_values["max_total_raw_image_bytes"] > 16_000_000:
        raise ConfigValidationError("Config openai_gpt field 'max_total_raw_image_bytes' must not exceed 16000000.")
    if image_values["max_total_raw_image_bytes"] < image_values["max_raw_image_bytes"]:
        raise ConfigValidationError(
            "Config openai_gpt field 'max_total_raw_image_bytes' must be at least 'max_raw_image_bytes'."
        )

    deepseek_max_output = deepseek.get("max_output_tokens", 1200)
    if type(deepseek_max_output) is not int or not 128 <= deepseek_max_output <= 4096:
        raise ConfigValidationError(
            "Config deepseek field 'max_output_tokens' must be between 128 and 4096."
        )
    return ProviderSettings(
        deepseek=DeepSeekSettings(
            model=deepseek_model,
            base_url=deepseek_base_url.strip(),
            timeout_seconds=float(deepseek_timeout),
            max_output_tokens=deepseek_max_output,
        ),
        qwen_vision=QwenVisionSettings(
            model=model.strip(),
            timeout_seconds=float(timeout_seconds),
            max_retries=max_retries,
            enable_thinking=enable_thinking,
            thinking_budget=integer_values["thinking_budget"],
            max_output_tokens=integer_values["max_output_tokens"],
            max_images_per_request=integer_values["max_images_per_request"],
            max_raw_image_bytes=integer_values["max_raw_image_bytes"],
            max_total_raw_image_bytes=integer_values["max_total_raw_image_bytes"],
        ),
        openai_gpt=OpenAIGPTSettings(
            enabled=enabled,
            model="gpt-5.5",
            base_url=base_url,
            timeout_seconds=float(timeout),
            max_retries=max_retries,
            max_output_tokens=max_output,
            reasoning_effort=effort,
            max_images_per_request=image_values["max_images_per_request"],
            max_raw_image_bytes=image_values["max_raw_image_bytes"],
            max_total_raw_image_bytes=image_values["max_total_raw_image_bytes"],
        ),
        qwen_text=qwen_text_settings,
        qwen_character=qwen_character_settings,
    )


def _parse_gpt_premium_settings(config: dict[str, object]) -> GPTPremiumSettings:
    premium = config.get("gpt_premium")
    if not isinstance(premium, dict):
        raise ConfigValidationError("Config must contain a 'gpt_premium' object.")
    values = {
        name: _positive_integer(premium, name, section="gpt_premium")
        for name in ("cooldown_hours", "user_requests_per_day", "guild_requests_per_day")
    }
    ambient_count = premium.get("ambient_message_count")
    if type(ambient_count) is not int or ambient_count < 0:
        raise ConfigValidationError(
            "Config gpt_premium field 'ambient_message_count' must be a non-negative integer."
        )
    allow_images = premium.get("allow_images")
    if type(allow_images) is not bool:
        raise ConfigValidationError("Config gpt_premium field 'allow_images' must be a boolean.")
    return GPTPremiumSettings(
        **values,
        ambient_message_count=ambient_count,
        allow_images=allow_images,
    )


def _parse_tool_settings(config: dict[str, object]) -> ToolSettings:
    tools = config.get("tools")
    if not isinstance(tools, dict):
        raise ConfigValidationError("Config must contain a 'tools' object.")
    booleans: dict[str, bool] = {}
    for name in (
        "enabled", "parallel_read_only_tools", "allow_tools_in_default_chat",
        "allow_tools_in_gpt_mode",
    ):
        value = tools.get(name)
        if type(value) is not bool:
            raise ConfigValidationError(f"Config tools field '{name}' must be a boolean.")
        booleans[name] = value
    integer_values = {
        name: _positive_integer(tools, name, section="tools")
        for name in (
            "max_tool_rounds", "max_tool_calls_per_round", "max_total_tool_calls",
            "max_tool_result_characters",
        )
    }
    if integer_values["max_total_tool_calls"] < integer_values["max_tool_calls_per_round"]:
        raise ConfigValidationError(
            "Config tools max_total_tool_calls must cover one complete round."
        )
    timeout = tools.get("tool_timeout_seconds")
    if type(timeout) not in (int, float) or timeout <= 0:
        raise ConfigValidationError("Config tools tool_timeout_seconds must be positive.")
    if booleans["allow_tools_in_default_chat"]:
        raise ConfigValidationError("Production default chat tool calls must remain disabled.")
    if not booleans["allow_tools_in_gpt_mode"]:
        raise ConfigValidationError("Production GPT tool mode must be enabled when tools exist.")
    return ToolSettings(
        **booleans,
        **integer_values,
        tool_timeout_seconds=float(timeout),
    )


def _parse_search_settings(config: dict[str, object]) -> SearchSettings:
    """Validate bounded Phase 17B search controls without reading credentials."""
    search = config.get("search")
    if not isinstance(search, dict):
        raise ConfigValidationError("Config must contain a 'search' object.")
    enabled = search.get("enabled")
    if type(enabled) is not bool:
        raise ConfigValidationError("Config search field 'enabled' must be a boolean.")
    external_text_research_enabled = search.get(
        "external_text_research_enabled", False
    )
    if type(external_text_research_enabled) is not bool:
        raise ConfigValidationError(
            "Config search field 'external_text_research_enabled' must be a boolean."
        )
    external_research_max_evidence_chars = search.get(
        "external_research_max_evidence_chars", 12_000
    )
    if (
        type(external_research_max_evidence_chars) is not int
        or not 1_000 <= external_research_max_evidence_chars <= 100_000
    ):
        raise ConfigValidationError(
            "Config search field 'external_research_max_evidence_chars' must be "
            "an integer from 1000 through 100000."
        )

    policy = search.get("policy")
    if not isinstance(policy, dict):
        raise ConfigValidationError("Config search must contain a 'policy' object.")
    boolean_names = (
        "automatic_detection_enabled",
        "explicit_command_enabled",
        "image_clue_extraction_enabled",
        "force_search_on_correction_request",
        "force_search_on_verification_request",
        "force_search_on_recent_time_terms",
        "force_search_on_price_terms",
        "force_search_on_version_terms",
        "force_search_on_law_policy_terms",
        "force_search_on_news_terms",
        "auto_search_on_unknown_entity",
    )
    boolean_values: dict[str, bool] = {}
    for name in boolean_names:
        value = policy.get(name)
        if type(value) is not bool:
            raise ConfigValidationError(
                f"Config search policy field '{name}' must be a boolean."
            )
        boolean_values[name] = value
    max_query_count = policy.get("max_query_count")
    if type(max_query_count) is not int or not 1 <= max_query_count <= 4:
        raise ConfigValidationError(
            "Config search policy field 'max_query_count' must be an integer from 1 through 4."
        )
    max_query_characters = policy.get("max_query_characters")
    if type(max_query_characters) is not int or not 32 <= max_query_characters <= 500:
        raise ConfigValidationError(
            "Config search policy field 'max_query_characters' must be an integer from 32 through 500."
        )
    max_clue_characters = policy.get("max_clue_characters")
    if type(max_clue_characters) is not int or not 64 <= max_clue_characters <= 10_000:
        raise ConfigValidationError(
            "Config search policy field 'max_clue_characters' must be an integer from 64 through 10000."
        )

    fake_provider = search.get("fake_provider")
    if not isinstance(fake_provider, dict):
        raise ConfigValidationError("Config search must contain a 'fake_provider' object.")
    fake_enabled = fake_provider.get("enabled_in_production")
    if type(fake_enabled) is not bool:
        raise ConfigValidationError(
            "Config search fake_provider field 'enabled_in_production' must be a boolean."
        )
    # The fixture is deliberately unavailable to normal production composition.
    if fake_enabled:
        raise ConfigValidationError(
            "Config search fake_provider.enabled_in_production must remain false."
        )
    provider = _parse_brave_search_provider(search)
    execution = _parse_search_execution(search, policy_max_queries=max_query_count)
    source_preferences = _parse_search_source_preferences(search)
    limits = _parse_search_limits(search)
    page_fetch = _parse_page_fetch_settings(search)
    image_research = _parse_image_research_settings(search)
    diagnostic_trace = _parse_text_search_diagnostic_trace(search)
    lyrics_secondary_provider = _parse_lyrics_secondary_provider(search)
    lyrics_youtube_description_fallback = _parse_lyrics_youtube_description_fallback(search)
    return SearchSettings(
        enabled=enabled,
        policy=SearchPolicySettings(
            **boolean_values,
            max_query_count=max_query_count,
            max_query_characters=max_query_characters,
            max_clue_characters=max_clue_characters,
        ),
        fake_provider_enabled_in_production=fake_enabled,
        external_text_research_enabled=external_text_research_enabled,
        external_research_max_evidence_chars=external_research_max_evidence_chars,
        provider=provider,
        execution=execution,
        source_preferences=source_preferences,
        limits=limits,
        page_fetch=page_fetch,
        image_research=image_research,
        diagnostic_trace=diagnostic_trace,
        lyrics_secondary_provider=lyrics_secondary_provider,
        lyrics_youtube_description_fallback=lyrics_youtube_description_fallback,
    )


def _parse_text_search_diagnostic_trace(
    search: dict[str, object],
) -> TextSearchDiagnosticTraceSettings:
    raw = search.get("diagnostic_trace", {})
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config search diagnostic_trace must be an object.")
    enabled = raw.get("enabled", True)
    owner_lookup_enabled = raw.get("owner_lookup_enabled", True)
    retention_minutes = raw.get("retention_minutes", 60)
    max_records = raw.get("max_records", 500)
    if type(enabled) is not bool or type(owner_lookup_enabled) is not bool:
        raise ConfigValidationError("Config search diagnostic_trace flags must be booleans.")
    if type(retention_minutes) is not int or not 1 <= retention_minutes <= 1_440:
        raise ConfigValidationError("Config search diagnostic_trace retention_minutes must be from 1 through 1440.")
    if type(max_records) is not int or not 1 <= max_records <= 5_000:
        raise ConfigValidationError("Config search diagnostic_trace max_records must be from 1 through 5000.")
    return TextSearchDiagnosticTraceSettings(
        enabled=enabled,
        retention_minutes=retention_minutes,
        max_records=max_records,
        owner_lookup_enabled=owner_lookup_enabled,
    )


def _parse_lyrics_secondary_provider(
    search: dict[str, object],
) -> LyricsSecondaryProviderSettings:
    """Parse the bounded optional text-only SerpApi fallback without a key."""
    text_search = search.get("text_search", {})
    if not isinstance(text_search, dict):
        raise ConfigValidationError("Config search text_search must be an object.")
    raw = text_search.get("lyrics", {})
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config search text_search lyrics must be an object.")
    enabled = raw.get("secondary_provider_enabled", False)
    provider = raw.get("secondary_provider", "serpapi_google")
    max_queries = raw.get("secondary_provider_max_queries", 3)
    user_limit = raw.get("secondary_provider_user_daily_limit", 20)
    global_limit = raw.get("secondary_provider_global_daily_limit", 200)
    country = raw.get("country", "US")
    language = raw.get("language", "en")
    safe = raw.get("safe", "active")
    timeout = raw.get("timeout_seconds", 20.0)
    retries = raw.get("max_retries", 1)
    if type(enabled) is not bool:
        raise ConfigValidationError("Config lyrics secondary_provider_enabled must be a boolean.")
    if provider != "serpapi_google":
        raise ConfigValidationError("Config lyrics secondary_provider must be serpapi_google.")
    if type(max_queries) is not int or not 1 <= max_queries <= 3:
        raise ConfigValidationError("Config lyrics secondary_provider_max_queries must be from 1 through 3.")
    if type(user_limit) is not int or not 1 <= user_limit <= 100:
        raise ConfigValidationError("Config lyrics secondary_provider_user_daily_limit must be from 1 through 100.")
    if type(global_limit) is not int or not user_limit <= global_limit <= 10_000:
        raise ConfigValidationError("Config lyrics secondary_provider_global_daily_limit is invalid.")
    if not isinstance(country, str) or len(country) != 2 or not country.isalpha():
        raise ConfigValidationError("Config lyrics country must be a two-letter code.")
    if not isinstance(language, str) or len(language) != 2 or not language.isalpha():
        raise ConfigValidationError("Config lyrics language must be a two-letter code.")
    if safe != "active":
        raise ConfigValidationError("Config lyrics safe must be active.")
    if type(timeout) not in (int, float) or not 1 <= float(timeout) <= 60:
        raise ConfigValidationError("Config lyrics timeout_seconds must be from 1 through 60.")
    if type(retries) is not int or retries not in {0, 1}:
        raise ConfigValidationError("Config lyrics max_retries must be 0 or 1.")
    return LyricsSecondaryProviderSettings(
        enabled=enabled,
        provider="serpapi_google",
        max_queries=max_queries,
        daily_user_limit=user_limit,
        daily_global_limit=global_limit,
        country=country.upper(),
        language=language.casefold(),
        safe="active",
        timeout_seconds=float(timeout),
        max_retries=retries,
    )


def _parse_lyrics_youtube_description_fallback(
    search: dict[str, object],
) -> LyricsYouTubeDescriptionFallbackSettings:
    """Parse bounded, credential-free YouTube lyric fallback controls."""
    text_search = search.get("text_search", {})
    if not isinstance(text_search, dict):
        raise ConfigValidationError("Config search text_search must be an object.")
    lyrics = text_search.get("lyrics", {})
    if not isinstance(lyrics, dict):
        raise ConfigValidationError("Config search text_search lyrics must be an object.")
    raw = lyrics.get("youtube_description_fallback", {})
    if not isinstance(raw, dict):
        raise ConfigValidationError(
            "Config lyrics youtube_description_fallback must be an object."
        )
    enabled = raw.get("enabled", False)
    max_search_queries = raw.get("max_search_queries", 5)
    max_candidate_videos = raw.get("max_candidate_videos", 20)
    max_official_channel_videos = raw.get("max_official_channel_videos", 50)
    timeout_seconds = raw.get("timeout_seconds", 10.0)
    cache_ttl_minutes = raw.get("cache_ttl_minutes", 1_440)
    max_total_search_queries = raw.get("max_total_search_queries", 8)
    if type(enabled) is not bool:
        raise ConfigValidationError("Config lyrics YouTube fallback enabled must be a boolean.")
    if type(max_search_queries) is not int or not 1 <= max_search_queries <= 5:
        raise ConfigValidationError("Config lyrics YouTube max_search_queries must be from 1 through 5.")
    if (
        type(max_total_search_queries) is not int
        or not 2 <= max_total_search_queries <= 8
    ):
        raise ConfigValidationError(
            "Config lyrics YouTube max_total_search_queries must be from 2 through 8."
        )
    if type(max_candidate_videos) is not int or not 1 <= max_candidate_videos <= 20:
        raise ConfigValidationError("Config lyrics YouTube max_candidate_videos must be from 1 through 20.")
    if (
        type(max_official_channel_videos) is not int
        or not 1 <= max_official_channel_videos <= 50
    ):
        raise ConfigValidationError(
            "Config lyrics YouTube max_official_channel_videos must be from 1 through 50."
        )
    if type(timeout_seconds) not in (int, float) or not 1 <= float(timeout_seconds) <= 60:
        raise ConfigValidationError("Config lyrics YouTube timeout_seconds must be from 1 through 60.")
    if type(cache_ttl_minutes) is not int or not 1 <= cache_ttl_minutes <= 10_080:
        raise ConfigValidationError("Config lyrics YouTube cache_ttl_minutes must be from 1 through 10080.")
    return LyricsYouTubeDescriptionFallbackSettings(
        enabled=enabled,
        max_search_queries=max_search_queries,
        max_candidate_videos=max_candidate_videos,
        max_official_channel_videos=max_official_channel_videos,
        timeout_seconds=float(timeout_seconds),
        cache_ttl_minutes=cache_ttl_minutes,
        max_total_search_queries=max_total_search_queries,
    )


def _parse_image_research_settings(search: dict[str, object]) -> ImageResearchSettings | None:
    """Strictly parse Phase 17D's bounded, credential-free image research controls."""
    raw = search.get("image_research")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config search image_research must be an object.")
    enabled = raw.get("enabled")
    if type(enabled) is not bool:
        raise ConfigValidationError("Config search image_research enabled must be a boolean.")
    backend = raw.get("backend", "serpapi_lens")
    if not isinstance(backend, str) or not backend.strip():
        raise ConfigValidationError(
            "Config image_research backend must be a non-blank string."
        )
    # Backend availability is intentionally resolved by
    # ``ImageResearchBackendRouter`` at runtime.  This allows a production
    # configuration that names a backend unavailable in this build to fall
    # back safely with an observable reason instead of preventing startup.
    backend = backend.strip()

    trigger_raw = raw.get("trigger")
    if not isinstance(trigger_raw, dict):
        raise ConfigValidationError("Config search image_research trigger must be an object.")
    trigger_names = tuple(ImageResearchTriggerSettings.__dataclass_fields__)
    trigger_values: dict[str, bool] = {}
    for name in trigger_names:
        value = trigger_raw.get(name)
        if type(value) is not bool:
            raise ConfigValidationError(
                f"Config search image_research trigger {name} must be a boolean."
            )
        trigger_values[name] = value

    extraction_raw = raw.get("visual_extraction")
    if not isinstance(extraction_raw, dict):
        raise ConfigValidationError("Config search image_research visual_extraction must be an object.")
    max_output_tokens = extraction_raw.get("max_output_tokens")
    if type(max_output_tokens) is not int or not 128 <= max_output_tokens <= 1200:
        raise ConfigValidationError("Config image_research max_output_tokens must be from 128 through 1200.")
    timeout = extraction_raw.get("timeout_seconds")
    if type(timeout) not in (int, float) or timeout <= 0:
        raise ConfigValidationError("Config image_research timeout_seconds must be positive.")
    retries = extraction_raw.get("max_retries")
    if type(retries) is not int or not 0 <= retries <= 1:
        raise ConfigValidationError("Config image_research max_retries must be 0 or 1.")
    extraction_counts: dict[str, int] = {}
    for name in (
        "max_visible_text_items", "max_object_clues", "max_distinctive_features",
        "max_candidate_hints",
    ):
        value = extraction_raw.get(name)
        if type(value) is not int or value <= 0:
            raise ConfigValidationError(f"Config image_research {name} must be a positive integer.")
        extraction_counts[name] = value
    extraction_scores: dict[str, float] = {}
    for name in ("minimum_searchable_confidence", "minimum_direct_text_confidence"):
        value = extraction_raw.get(name)
        if type(value) not in (int, float) or not 0 <= float(value) <= 1:
            raise ConfigValidationError(f"Config image_research {name} must be from 0 through 1.")
        extraction_scores[name] = float(value)

    resolution_raw = raw.get("entity_resolution")
    if not isinstance(resolution_raw, dict):
        raise ConfigValidationError("Config search image_research entity_resolution must be an object.")
    resolution_enabled = resolution_raw.get("enabled")
    if type(resolution_enabled) is not bool:
        raise ConfigValidationError("Config image_research entity_resolution enabled must be a boolean.")
    max_candidates = resolution_raw.get("max_candidates")
    if type(max_candidates) is not int or not 1 <= max_candidates <= 10:
        raise ConfigValidationError("Config image_research max_candidates must be from 1 through 10.")
    max_queries = resolution_raw.get("max_queries_per_candidate")
    if type(max_queries) is not int or not 1 <= max_queries <= 4:
        raise ConfigValidationError("Config image_research max_queries_per_candidate must be from 1 through 4.")
    resolution_scores: dict[str, float] = {}
    for name in ("minimum_candidate_score", "minimum_confirmed_score", "minimum_score_margin"):
        value = resolution_raw.get(name)
        if type(value) not in (int, float) or not 0 <= float(value) <= 1:
            raise ConfigValidationError(f"Config image_research {name} must be from 0 through 1.")
        resolution_scores[name] = float(value)
    if resolution_scores["minimum_confirmed_score"] < resolution_scores["minimum_candidate_score"]:
        raise ConfigValidationError("Config image_research minimum_confirmed_score must cover minimum_candidate_score.")
    resolution_flags: dict[str, bool] = {}
    for name in ("require_page_evidence_for_confirmation", "require_multiple_sources_for_recent_entities"):
        value = resolution_raw.get(name)
        if type(value) is not bool:
            raise ConfigValidationError(f"Config image_research {name} must be a boolean.")
        resolution_flags[name] = value

    final_raw = raw.get("final_answer")
    if not isinstance(final_raw, dict):
        raise ConfigValidationError("Config search image_research final_answer must be an object.")
    final_counts: dict[str, int] = {}
    for name, upper in (("max_sources", 10), ("max_passages", None)):
        value = final_raw.get(name)
        if type(value) is not int or value <= 0 or (upper is not None and value > upper):
            range_text = "from 1 through 10" if upper is not None else "a positive integer"
            raise ConfigValidationError(f"Config image_research {name} must be {range_text}.")
        final_counts[name] = value
    final_flags: dict[str, bool] = {}
    for name in (
        "require_visual_evidence_section", "require_external_evidence_section",
        "show_uncertainty_when_unresolved",
    ):
        value = final_raw.get(name)
        if type(value) is not bool:
            raise ConfigValidationError(f"Config image_research {name} must be a boolean.")
        final_flags[name] = value

    reverse_raw = raw.get("reverse_image_search")
    if reverse_raw is None:
        reverse_image_search = _disabled_reverse_image_search_settings()
    else:
        if not isinstance(reverse_raw, dict):
            raise ConfigValidationError(
                "Config search image_research reverse_image_search must be an object."
            )
        reverse_enabled = reverse_raw.get("enabled")
        if type(reverse_enabled) is not bool:
            raise ConfigValidationError(
                "Config reverse_image_search enabled must be a boolean."
            )
        reverse_provider = reverse_raw.get("provider")
        if (
            not isinstance(reverse_provider, str)
            or not reverse_provider.strip()
            or len(reverse_provider) > 80
        ):
            raise ConfigValidationError(
                "Config reverse_image_search provider must be a bounded non-blank string."
            )
        reverse_provider = reverse_provider.strip()
        if reverse_provider not in {"google_cloud_vision", "unavailable"}:
            raise ConfigValidationError(
                "Config reverse_image_search provider is unsupported."
            )
        if reverse_enabled and reverse_provider != "google_cloud_vision":
            raise ConfigValidationError(
                "An enabled reverse_image_search provider must be google_cloud_vision."
            )
        api_key_env = reverse_raw.get("api_key_env")
        if api_key_env != "GOOGLE_CLOUD_VISION_API_KEY":
            raise ConfigValidationError(
                "Config reverse_image_search api_key_env must be GOOGLE_CLOUD_VISION_API_KEY."
            )
        reverse_max_results = reverse_raw.get("max_results")
        if type(reverse_max_results) is not int or not 1 <= reverse_max_results <= 20:
            raise ConfigValidationError(
                "Config reverse_image_search max_results must be from 1 through 20."
            )
        reverse_daily_limit = reverse_raw.get("daily_user_limit")
        if type(reverse_daily_limit) is not int or not 1 <= reverse_daily_limit <= 100:
            raise ConfigValidationError(
                "Config reverse_image_search daily_user_limit must be from 1 through 100."
            )
        reverse_global_limit = reverse_raw.get("daily_global_limit")
        if type(reverse_global_limit) is not int or not 1 <= reverse_global_limit <= 10_000:
            raise ConfigValidationError(
                "Config reverse_image_search daily_global_limit must be from 1 through 10000."
            )
        if reverse_global_limit < reverse_daily_limit:
            raise ConfigValidationError(
                "Config reverse_image_search daily_global_limit must cover daily_user_limit."
            )
        reverse_timeout = reverse_raw.get("timeout_seconds")
        if type(reverse_timeout) not in (int, float) or not 1 <= float(reverse_timeout) <= 60:
            raise ConfigValidationError(
                "Config reverse_image_search timeout_seconds must be from 1 through 60."
            )
        reverse_retries = reverse_raw.get("max_retries")
        if type(reverse_retries) is not int or not 0 <= reverse_retries <= 1:
            raise ConfigValidationError(
                "Config reverse_image_search max_retries must be 0 or 1."
            )
        reverse_flags: dict[str, bool] = {}
        for name in ("fallback_on_insufficient_text_search", "privacy_notice_enabled"):
            value = reverse_raw.get(name)
            if type(value) is not bool:
                raise ConfigValidationError(
                    f"Config reverse_image_search {name} must be a boolean."
                )
            reverse_flags[name] = value
        reverse_image_search = ReverseImageSearchSettings(
            enabled=reverse_enabled,
            provider=reverse_provider,
            api_key_env=api_key_env,
            max_results=reverse_max_results,
            daily_user_limit=reverse_daily_limit,
            daily_global_limit=reverse_global_limit,
            timeout_seconds=float(reverse_timeout),
            max_retries=reverse_retries,
            **reverse_flags,
        )

    serpapi_lens = _parse_serpapi_lens_settings(raw.get("serpapi_lens"))
    trace_raw = raw.get("diagnostic_trace", {})
    if not isinstance(trace_raw, dict):
        raise ConfigValidationError("Config image_research diagnostic_trace must be an object.")
    trace_enabled = trace_raw.get("enabled", True)
    trace_owner_lookup = trace_raw.get("owner_lookup_enabled", True)
    trace_retention = trace_raw.get("retention_minutes", 60)
    trace_max_records = trace_raw.get("max_records", 500)
    if type(trace_enabled) is not bool or type(trace_owner_lookup) is not bool:
        raise ConfigValidationError("Config image_research diagnostic_trace flags must be booleans.")
    if type(trace_retention) is not int or not 1 <= trace_retention <= 1_440:
        raise ConfigValidationError("Config image_research diagnostic_trace retention_minutes must be from 1 through 1440.")
    if type(trace_max_records) is not int or not 1 <= trace_max_records <= 5_000:
        raise ConfigValidationError("Config image_research diagnostic_trace max_records must be from 1 through 5000.")
    return ImageResearchSettings(
        enabled=enabled,
        trigger=ImageResearchTriggerSettings(**trigger_values),
        visual_extraction=VisualExtractionSettings(
            max_output_tokens=max_output_tokens, timeout_seconds=float(timeout),
            max_retries=retries, **extraction_counts, **extraction_scores,
        ),
        entity_resolution=EntityResolutionSettings(
            enabled=resolution_enabled, max_candidates=max_candidates,
            max_queries_per_candidate=max_queries, **resolution_scores,
            **resolution_flags,
        ),
        final_answer=ImageResearchFinalAnswerSettings(**final_counts, **final_flags),
        reverse_image_search=reverse_image_search,
        serpapi_lens=serpapi_lens,
        diagnostic_trace=ImageResearchDiagnosticTraceSettings(
            enabled=trace_enabled,
            retention_minutes=trace_retention,
            max_records=trace_max_records,
            owner_lookup_enabled=trace_owner_lookup,
        ),
        backend=backend,
    )


def _parse_serpapi_lens_settings(raw: object) -> SerpApiLensSettings:
    """Parse the disabled-by-default Phase 19A provider without reading a key."""
    if raw is None:
        return _disabled_serpapi_lens_settings()
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config image_research serpapi_lens must be an object.")
    enabled = raw.get("enabled")
    if type(enabled) is not bool:
        raise ConfigValidationError("Config serpapi_lens enabled must be a boolean.")
    if raw.get("api_key_env") != "SERPAPI_API_KEY":
        raise ConfigValidationError(
            "Config serpapi_lens api_key_env must be SERPAPI_API_KEY."
        )
    if raw.get("search_type") != "all":
        raise ConfigValidationError("Config serpapi_lens search_type must be all.")
    country = raw.get("country")
    if not isinstance(country, str) or len(country) != 2 or not country.isalpha():
        raise ConfigValidationError(
            "Config serpapi_lens country must be a two-letter country code."
        )
    auto_crop = raw.get("auto_crop")
    if type(auto_crop) is not bool:
        raise ConfigValidationError("Config serpapi_lens auto_crop must be a boolean.")
    if raw.get("safe") != "active":
        raise ConfigValidationError("Config serpapi_lens safe must be active.")
    integer_ranges = {
        "max_visual_matches": (1, 15),
        "max_related_content": (1, 3),
        "max_results_per_domain": (1, 5),
        "max_retries": (0, 1),
        "daily_user_limit": (1, 100),
        "daily_global_limit": (1, 10_000),
    }
    values: dict[str, int] = {}
    for name, (minimum, maximum) in integer_ranges.items():
        value = raw.get(name)
        if type(value) is not int or not minimum <= value <= maximum:
            raise ConfigValidationError(
                f"Config serpapi_lens {name} must be from {minimum} through {maximum}."
            )
        values[name] = value
    if values["daily_global_limit"] < values["daily_user_limit"]:
        raise ConfigValidationError(
            "Config serpapi_lens daily_global_limit must cover daily_user_limit."
        )
    timeout = raw.get("timeout_seconds")
    if type(timeout) not in (int, float) or not 1 <= float(timeout) <= 60:
        raise ConfigValidationError(
            "Config serpapi_lens timeout_seconds must be from 1 through 60."
        )
    consensus = _parse_serpapi_lens_consensus_settings(raw.get("consensus"))
    return SerpApiLensSettings(
        enabled=enabled,
        api_key_env="SERPAPI_API_KEY",
        search_type="all",
        country=country.upper(),
        auto_crop=auto_crop,
        safe="active",
        timeout_seconds=float(timeout),
        consensus=consensus,
        **values,
    )


def _parse_serpapi_lens_consensus_settings(
    raw: object,
) -> SerpApiLensConsensusSettings:
    """Validate deterministic cross-domain Lens consensus thresholds."""
    if raw is None:
        return SerpApiLensConsensusSettings()
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config serpapi_lens consensus must be an object.")
    ratio = raw.get("winner_score_margin_ratio")
    if type(ratio) not in (int, float) or not 0 <= float(ratio) <= 1:
        raise ConfigValidationError(
            "Config serpapi_lens consensus winner_score_margin_ratio must be from 0 through 1."
        )
    ranges = {
        "minimum_supporting_results": (1, 15),
        "minimum_supporting_domains": (1, 15),
        "required_top_position": (1, 15),
        "maximum_results_per_domain": (1, 5),
    }
    values: dict[str, int] = {}
    for name, (minimum, maximum) in ranges.items():
        value = raw.get(name)
        if type(value) is not int or not minimum <= value <= maximum:
            raise ConfigValidationError(
                f"Config serpapi_lens consensus {name} must be from {minimum} through {maximum}."
            )
        values[name] = value
    return SerpApiLensConsensusSettings(
        winner_score_margin_ratio=float(ratio),
        **values,
    )


def _parse_brave_search_provider(search: dict[str, object]) -> BraveSearchProviderSettings | None:
    raw = search.get("provider")
    if raw is None:
        # Compatibility for a Phase 17A configuration.  Production composition
        # treats this exactly like a disabled provider and never reads a key.
        return None
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config search provider must be an object.")
    if raw.get("type") != "brave":
        raise ConfigValidationError("Config search provider type must be 'brave'.")
    enabled = raw.get("enabled")
    if type(enabled) is not bool:
        raise ConfigValidationError("Config search provider enabled must be a boolean.")
    base_url = raw.get("base_url")
    if not isinstance(base_url, str) or not base_url.strip():
        raise ConfigValidationError("Config search provider base_url must be a non-blank string.")
    parsed = urlparse(base_url.strip())
    if parsed.scheme != "https" or parsed.hostname != "api.search.brave.com" or parsed.path not in {"", "/"}:
        raise ConfigValidationError(
            "Config search provider base_url must be https://api.search.brave.com."
        )
    timeout = raw.get("timeout_seconds")
    if type(timeout) not in (int, float) or timeout <= 0:
        raise ConfigValidationError("Config search provider timeout_seconds must be positive.")
    retries = raw.get("max_retries")
    if type(retries) is not int or not 0 <= retries <= 2:
        raise ConfigValidationError("Config search provider max_retries must be an integer from 0 through 2.")
    result_count = raw.get("result_count")
    if type(result_count) is not int or not 1 <= result_count <= 20:
        raise ConfigValidationError("Config search provider result_count must be an integer from 1 through 20.")
    total = raw.get("max_total_results")
    if type(total) is not int or total < result_count:
        raise ConfigValidationError("Config search provider max_total_results must cover result_count.")
    country = raw.get("country")
    if country is not None and (not isinstance(country, str) or (country and (len(country) != 2 or not country.isalpha()))):
        raise ConfigValidationError("Config search provider country must be a two-letter code or null.")
    search_lang = raw.get("search_lang")
    ui_lang = raw.get("ui_lang")
    if not isinstance(search_lang, str) or not search_lang.strip():
        raise ConfigValidationError("Config search provider search_lang must be non-blank.")
    if not isinstance(ui_lang, str) or not ui_lang.strip():
        raise ConfigValidationError("Config search provider ui_lang must be non-blank.")
    safe_search = raw.get("safe_search")
    if safe_search not in {"off", "moderate", "strict"}:
        raise ConfigValidationError("Config search provider safe_search must be off, moderate, or strict.")
    extra_snippets = raw.get("extra_snippets")
    if type(extra_snippets) is not bool:
        raise ConfigValidationError("Config search provider extra_snippets must be a boolean.")
    return BraveSearchProviderSettings(
        provider_type="brave", enabled=enabled, base_url=base_url.strip().rstrip("/"),
        timeout_seconds=float(timeout), max_retries=retries, result_count=result_count,
        max_total_results=total, country=(country.upper() if isinstance(country, str) and country else None),
        search_lang=search_lang.strip(), ui_lang=ui_lang.strip(), safe_search=safe_search,
        extra_snippets=extra_snippets,
    )


def _parse_search_execution(
    search: dict[str, object], *, policy_max_queries: int
) -> SearchExecutionSettings | None:
    raw = search.get("execution")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config search execution must be an object.")
    max_concurrent = raw.get("max_concurrent")
    max_queries = raw.get("max_queries_per_request")
    minimum = raw.get("minimum_usable_results")
    max_evidence = raw.get("max_evidence_characters")
    max_snippet = raw.get("max_snippet_characters_per_result")
    max_sources = raw.get("max_sources_in_final_answer")
    for name, value in (("max_concurrent", max_concurrent), ("max_queries_per_request", max_queries),
                        ("minimum_usable_results", minimum), ("max_evidence_characters", max_evidence),
                        ("max_snippet_characters_per_result", max_snippet)):
        if type(value) is not int or value <= 0:
            raise ConfigValidationError(f"Config search execution {name} must be a positive integer.")
    if max_queries > policy_max_queries:
        raise ConfigValidationError("Config search execution max_queries_per_request exceeds search policy.")
    if type(max_sources) is not int or not 1 <= max_sources <= 10:
        raise ConfigValidationError("Config search execution max_sources_in_final_answer must be from 1 through 10.")
    timeout = raw.get("queue_timeout_seconds")
    if type(timeout) not in (int, float) or timeout <= 0:
        raise ConfigValidationError("Config search execution queue_timeout_seconds must be positive.")
    required = raw.get("require_results_for_required_mode")
    if type(required) is not bool:
        raise ConfigValidationError("Config search execution require_results_for_required_mode must be a boolean.")
    return SearchExecutionSettings(
        max_concurrent=max_concurrent, queue_timeout_seconds=float(timeout),
        max_queries_per_request=max_queries,
        require_results_for_required_mode=required, minimum_usable_results=minimum,
        max_evidence_characters=max_evidence,
        max_snippet_characters_per_result=max_snippet,
        max_sources_in_final_answer=max_sources,
    )


def _parse_search_source_preferences(search: dict[str, object]) -> SearchSourcePreferences:
    raw = search.get("source_preferences", {})
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config search source_preferences must be an object.")
    values: dict[str, tuple[str, ...]] = {}
    for name in ("official_domains", "blocked_domains", "low_quality_domains"):
        items = raw.get(name, [])
        if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
            raise ConfigValidationError(f"Config search source_preferences {name} must be a string list.")
        normalized: list[str] = []
        for item in items:
            domain = item.strip().casefold().rstrip(".")
            if not domain or "*" in domain or "/" in domain or ":" in domain or "@" in domain:
                raise ConfigValidationError(f"Config search source_preferences {name} contains an invalid domain.")
            if domain not in normalized:
                normalized.append(domain)
        values[name] = tuple(normalized)
    return SearchSourcePreferences(**values)


def _parse_search_limits(search: dict[str, object]) -> SearchLimitSettings:
    raw = search.get("search_limits", {
        "user_requests_per_minute": 3, "user_requests_per_day": 30, "guild_requests_per_day": 200,
    })
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config search search_limits must be an object.")
    values: dict[str, int] = {}
    for name in ("user_requests_per_minute", "user_requests_per_day", "guild_requests_per_day"):
        value = raw.get(name)
        if type(value) is not int or value <= 0:
            raise ConfigValidationError(f"Config search search_limits {name} must be a positive integer.")
        values[name] = value
    return SearchLimitSettings(**values)


def _parse_page_fetch_settings(search: dict[str, object]) -> PageFetchSettings | None:
    """Validate Phase 17C page fetching without constructing an HTTP client."""
    raw = search.get("page_fetch")
    if raw is None:
        # Existing Phase 17B deployments retain snippet-only behaviour.
        return None
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config search page_fetch must be an object.")
    bool_names = (
        "enabled", "trust_environment_proxy", "allow_cross_domain_redirects",
        "allow_subdomain_redirects", "reject_url_credentials",
        "reject_non_standard_ports", "enable_prompt_injection_detection",
    )
    booleans: dict[str, bool] = {}
    for name in bool_names:
        value = raw.get(name)
        if type(value) is not bool:
            raise ConfigValidationError(
                f"Config search page_fetch {name} must be a boolean."
            )
        booleans[name] = value
    for name in ("timeout_seconds", "connect_timeout_seconds", "queue_timeout_seconds"):
        value = raw.get(name)
        if type(value) not in (int, float) or value <= 0:
            raise ConfigValidationError(
                f"Config search page_fetch {name} must be positive."
            )
    integer_names = (
        "max_retries", "max_redirects", "max_concurrent", "max_pages_per_request",
        "max_response_bytes_per_page", "max_total_response_bytes",
        "max_html_characters", "max_extracted_characters_per_page",
        "max_total_extracted_characters", "max_passages_per_page",
        "max_total_passages", "max_passage_characters",
        "min_passage_characters", "max_evidence_characters",
    )
    integers: dict[str, int] = {}
    for name in integer_names:
        value = raw.get(name)
        if type(value) is not int or value <= 0:
            raise ConfigValidationError(
                f"Config search page_fetch {name} must be a positive integer."
            )
        integers[name] = value
    if not 0 <= integers["max_retries"] <= 2:
        raise ConfigValidationError("Config search page_fetch max_retries must be from 0 through 2.")
    if not 0 <= integers["max_redirects"] <= 5:
        raise ConfigValidationError("Config search page_fetch max_redirects must be from 0 through 5.")
    if integers["max_total_response_bytes"] < integers["max_response_bytes_per_page"]:
        raise ConfigValidationError("Config search page_fetch total response bytes must cover one page.")
    if integers["max_total_extracted_characters"] < integers["max_extracted_characters_per_page"]:
        raise ConfigValidationError("Config search page_fetch total extracted characters must cover one page.")
    if integers["max_total_passages"] < integers["max_passages_per_page"]:
        raise ConfigValidationError("Config search page_fetch total passages must cover one page.")
    if integers["max_passage_characters"] <= integers["min_passage_characters"]:
        raise ConfigValidationError("Config search page_fetch max_passage_characters must exceed min_passage_characters.")
    content_types = raw.get("allowed_content_types")
    if not isinstance(content_types, list) or not content_types:
        raise ConfigValidationError("Config search page_fetch allowed_content_types must be a non-empty list.")
    allowed = frozenset(content_types)
    if (
        not all(isinstance(value, str) for value in content_types)
        or allowed - {"text/html", "text/plain"}
        or not allowed
    ):
        raise ConfigValidationError(
            "Config search page_fetch only supports text/html and text/plain."
        )
    user_agent = raw.get("user_agent")
    if (
        not isinstance(user_agent, str)
        or not user_agent.strip()
        or len(user_agent) > 160
        or any(token in user_agent.casefold() for token in ("token", "secret", "discord id", "hostname"))
    ):
        raise ConfigValidationError("Config search page_fetch user_agent is invalid or unsafe.")
    if booleans["trust_environment_proxy"]:
        raise ConfigValidationError("Config search page_fetch trust_environment_proxy must remain false.")
    return PageFetchSettings(
        **booleans,
        **integers,
        timeout_seconds=float(raw["timeout_seconds"]),
        connect_timeout_seconds=float(raw["connect_timeout_seconds"]),
        queue_timeout_seconds=float(raw["queue_timeout_seconds"]),
        allowed_content_types=allowed,
        user_agent=user_agent.strip(),
    )


def _parse_routing_settings(config: dict[str, object]) -> RoutingSettings:
    routing = config.get("routing")
    if not isinstance(routing, dict):
        raise ConfigValidationError("Config must contain a 'routing' object.")
    text_provider = routing.get("text_provider")
    image_provider = routing.get("image_provider")
    if text_provider not in {"deepseek", "qwen_text"} or image_provider != "qwen_vision":
        raise ConfigValidationError(
            "Config routing text_provider must be 'deepseek' or 'qwen_text', and "
            "image_provider must be 'qwen_vision'."
        )
    return RoutingSettings(
        text_provider=text_provider,
        image_provider=image_provider,
    )


def _parse_runtime_settings(config: dict[str, object]) -> RuntimeSettings:
    """Parse model-facing temporal configuration without borrowing usage settings."""
    if "runtime" not in config:
        # Isolated fixture configs predate the model-facing runtime namespace.
        # Safe UTC is explicit compatibility behavior, never an alias of usage.timezone.
        return RuntimeSettings(timezone=ZoneInfo("UTC"))
    runtime = config["runtime"]
    if not isinstance(runtime, dict):
        raise ConfigValidationError("Config runtime must be an object.")
    raw_timezone = runtime.get("timezone")
    if not isinstance(raw_timezone, str) or not raw_timezone.strip():
        raise ConfigValidationError(
            "Config runtime field 'timezone' must be a non-blank string."
        )
    try:
        timezone = ZoneInfo(raw_timezone.strip())
    except ZoneInfoNotFoundError as error:
        raise ConfigValidationError(
            "Config runtime field 'timezone' is not available."
        ) from error
    return RuntimeSettings(timezone=timezone)


def _parse_usage_settings(config: dict[str, object]) -> UsageSettings:
    usage = config.get("usage")
    if not isinstance(usage, dict):
        raise ConfigValidationError("Config must contain a 'usage' object.")

    raw_database_path = usage.get("database_path")
    if not isinstance(raw_database_path, str) or not raw_database_path.strip():
        raise ConfigValidationError(
            "Config usage field 'database_path' must be a non-blank string."
        )
    configured_path = Path(raw_database_path.strip())
    database_path = (
        configured_path
        if configured_path.is_absolute()
        else _project_root() / configured_path
    )
    if database_path.exists() and database_path.is_dir():
        raise ConfigValidationError("Config usage database_path must not be a directory.")

    raw_timezone = usage.get("timezone")
    if not isinstance(raw_timezone, str) or not raw_timezone.strip():
        raise ConfigValidationError("Config usage field 'timezone' must be a non-blank string.")
    try:
        timezone = ZoneInfo(raw_timezone.strip())
    except ZoneInfoNotFoundError as error:
        raise ConfigValidationError("Config usage field 'timezone' is not available.") from error

    retention_days = _positive_integer(usage, "retention_days", section="usage")
    rate_limits = _parse_rate_limit_settings(usage)
    pricing = _parse_usage_pricing_settings(usage)
    cost_limits = _parse_cost_limit_settings(usage, pricing)
    return UsageSettings(
        database_path=database_path,
        timezone=timezone,
        retention_days=retention_days,
        rate_limits=rate_limits,
        pricing=pricing,
        cost_limits=cost_limits,
        owner_bypass=_parse_owner_bypass_settings(usage),
        daily_limits=_parse_daily_usage_limit_settings(usage),
        global_limits=_parse_global_usage_limit_settings(usage),
    )


def _parse_safety_classifier_settings(
    config: dict[str, object],
) -> SafetyClassifierSettings:
    """Parse the closed, non-enforcing safety-classifier runtime mode."""
    raw = config.get("safety_classifier", {"mode": "off"})
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config safety_classifier must be an object.")
    if set(raw) - {"mode"}:
        raise ConfigValidationError(
            "Config safety_classifier contains unsupported fields."
        )
    mode = raw.get("mode", "off")
    if not isinstance(mode, str) or mode not in {"off", "shadow"}:
        raise ConfigValidationError(
            "Config safety_classifier field 'mode' must be off or shadow."
        )
    return SafetyClassifierSettings(mode=mode)


def _parse_memory_settings(
    config: dict[str, object], *, context: ContextSettings, usage: UsageSettings
) -> MemorySettings:
    """Parse optional durable-memory settings without touching its database."""
    memory = config.get("memory")
    if not isinstance(memory, dict):
        raise ConfigValidationError("Config must contain a 'memory' object.")
    persistence = memory.get("persistence")
    if not isinstance(persistence, dict):
        raise ConfigValidationError(
            "Config memory must contain a 'persistence' object."
        )
    enabled = persistence.get("enabled")
    cleanup_on_startup = persistence.get("cleanup_on_startup")
    lazy_load = persistence.get("lazy_load")
    for field_name, value in (
        ("enabled", enabled),
        ("cleanup_on_startup", cleanup_on_startup),
        ("lazy_load", lazy_load),
    ):
        if type(value) is not bool:
            raise ConfigValidationError(
                f"Config memory persistence field '{field_name}' must be a boolean."
            )
    raw_database_path = persistence.get("database_path")
    if not isinstance(raw_database_path, str) or not raw_database_path.strip():
        raise ConfigValidationError(
            "Config memory persistence field 'database_path' must be a non-blank string."
        )
    configured_path = Path(raw_database_path.strip())
    database_path = (
        configured_path if configured_path.is_absolute() else _project_root() / configured_path
    )
    if database_path.exists() and database_path.is_dir():
        raise ConfigValidationError(
            "Config memory persistence database_path must not be a directory."
        )
    if database_path == usage.database_path:
        raise ConfigValidationError(
            "Memory persistence database_path must differ from usage database_path."
        )
    retention_days = _positive_integer(
        persistence, "retention_days", section="memory persistence"
    )
    max_recent_messages = _positive_integer(
        persistence,
        "max_recent_messages_per_context",
        section="memory persistence",
    )
    if enabled and max_recent_messages < context.max_messages:
        raise ConfigValidationError(
            "Memory persistence max_recent_messages_per_context must be at least "
            "context max_messages when persistence is enabled."
        )
    return MemorySettings(
        persistence=MemoryPersistenceSettings(
            enabled=enabled,
            database_path=database_path,
            retention_days=retention_days,
            max_recent_messages_per_context=max_recent_messages,
            cleanup_on_startup=cleanup_on_startup,
            lazy_load=lazy_load,
        )
    )


def _parse_operations_settings(config: dict[str, object]) -> OperationsSettings:
    operations = config.get("operations")
    if not isinstance(operations, dict):
        raise ConfigValidationError("Config must contain an 'operations' object.")
    debug = operations.get("debug", False)
    if type(debug) is not bool:
        raise ConfigValidationError(
            "Config operations field 'debug' must be a boolean."
        )
    log_level = operations.get("log_level", "INFO")
    if not isinstance(log_level, str) or log_level not in {
        "DEBUG", "INFO", "WARNING", "ERROR",
    }:
        raise ConfigValidationError(
            "Config operations field 'log_level' must be DEBUG, INFO, WARNING, or ERROR."
        )
    if not debug and log_level == "DEBUG":
        raise ConfigValidationError(
            "Config operations log_level DEBUG requires operations.debug to be true."
        )
    grace = operations.get("shutdown_grace_seconds")
    if type(grace) not in (int, float) or grace <= 0:
        raise ConfigValidationError(
            "Config operations field 'shutdown_grace_seconds' must be a positive number."
        )
    capacity = operations.get("health_recent_error_capacity")
    if type(capacity) is not int or capacity <= 0:
        raise ConfigValidationError(
            "Config operations field 'health_recent_error_capacity' must be a positive integer."
        )
    return OperationsSettings(
        debug=debug,
        log_level=log_level,
        shutdown_grace_seconds=float(grace),
        health_recent_error_capacity=capacity,
    )


def _parse_maintenance_settings(config: dict[str, object]) -> MaintenanceSettings:
    raw = config.get("maintenance")
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config must contain a 'maintenance' object.")
    allowed = {"state_path", "public_message"}
    if set(raw) != allowed:
        raise ConfigValidationError(
            "Config maintenance must contain only state_path and public_message."
        )
    raw_path = raw.get("state_path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ConfigValidationError(
            "Config maintenance field 'state_path' must be a non-blank relative path."
        )
    configured = Path(raw_path.strip())
    if configured.is_absolute():
        raise ConfigValidationError(
            "Config maintenance state_path must be relative to the project data directory."
        )
    project_root = _project_root().resolve()
    candidate = project_root / configured
    try:
        candidate = _validate_maintenance_state_path(candidate)
    except (TypeError, ValueError) as error:
        raise ConfigValidationError("Config maintenance state_path is not an allowed data path.") from error
    public_message = raw.get("public_message")
    try:
        return MaintenanceSettings(
            state_path=candidate,
            public_message=public_message,
        )
    except (TypeError, ValueError) as error:
        raise ConfigValidationError("Config maintenance public_message is invalid.") from error


def _parse_updater_settings(config: dict[str, object]) -> UpdaterSettings:
    raw = config.get("updater")
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config must contain an 'updater' object.")
    expected = {
        "workspace_path", "max_archive_bytes", "max_uncompressed_bytes",
        "max_file_count", "max_single_file_bytes", "test_timeout_seconds",
    }
    if set(raw) not in (expected, expected | {"launcher"}):
        raise ConfigValidationError("Config updater fields are incomplete or unsupported.")
    configured = raw["workspace_path"]
    if not isinstance(configured, str) or not configured.strip():
        raise ConfigValidationError("Config updater workspace_path must be non-blank.")
    configured_path = Path(configured.strip())
    if configured_path.is_absolute():
        raise ConfigValidationError("Config updater workspace_path must be relative.")
    project_root = _project_root().resolve()
    data_root = (project_root / "data").resolve()
    candidate = (project_root / configured_path).resolve()
    if candidate == data_root or data_root not in candidate.parents:
        raise ConfigValidationError("Config updater workspace_path must be below data.")
    try:
        launcher = _parse_launcher_settings(raw.get("launcher"))
        return UpdaterSettings(
            workspace_path=configured_path,
            max_archive_bytes=raw["max_archive_bytes"],
            max_uncompressed_bytes=raw["max_uncompressed_bytes"],
            max_file_count=raw["max_file_count"],
            max_single_file_bytes=raw["max_single_file_bytes"],
            test_timeout_seconds=raw["test_timeout_seconds"],
            launcher=launcher,
        )
    except (TypeError, ValueError) as error:
        raise ConfigValidationError("Config updater settings are invalid.") from error


def _parse_launcher_settings(raw: object) -> LauncherSettings:
    if raw is None:
        return LauncherSettings()
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config updater launcher must be an object.")
    expected = {
        "boot_confirmation_timeout_seconds",
        "graceful_shutdown_timeout_seconds",
        "terminate_timeout_seconds",
        "restart_delay_seconds",
        "bootstrap_timeout_seconds",
    }
    if set(raw) != expected:
        raise ConfigValidationError("Config updater launcher fields are incomplete or unsupported.")
    try:
        return LauncherSettings(**raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ConfigValidationError("Config updater launcher settings are invalid.") from error


def _parse_rate_limit_settings(usage: dict[str, object]) -> RateLimitSettings:
    rate_limits = usage.get("rate_limits")
    if not isinstance(rate_limits, dict):
        raise ConfigValidationError("Config usage must contain a 'rate_limits' object.")
    enabled = rate_limits.get("enabled")
    if type(enabled) is not bool:
        raise ConfigValidationError("Config usage rate_limits field 'enabled' must be a boolean.")
    integer_names = (
        "user_requests_per_minute",
        "user_images_per_minute",
        "user_images_per_day",
        "guild_images_per_day",
        "deepseek_max_concurrent",
        "qwen_max_concurrent",
        "gpt_max_concurrent",
        "user_gpt_requests_per_minute",
    )
    values = {
        name: _positive_integer(rate_limits, name, section="usage rate_limits")
        for name in integer_names
    }
    qwen_text_max_concurrent = rate_limits.get(
        "qwen_text_max_concurrent", values["deepseek_max_concurrent"]
    )
    if type(qwen_text_max_concurrent) is not int or qwen_text_max_concurrent <= 0:
        raise ConfigValidationError(
            "Config usage rate_limits field 'qwen_text_max_concurrent' must be a positive integer."
        )
    return RateLimitSettings(
        enabled=enabled,
        **values,
        qwen_text_max_concurrent=qwen_text_max_concurrent,
    )


def _parse_owner_bypass_settings(usage: dict[str, object]) -> OwnerBypassSettings:
    raw = usage.get("owner_bypass", {})
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config usage owner_bypass must be an object.")
    defaults = OwnerBypassSettings()
    values: dict[str, bool] = {}
    for name in (
        "enabled",
        "bypass_user_rate_limits",
        "bypass_user_daily_limits",
        "bypass_user_token_limits",
        "bypass_user_cost_limits",
        "bypass_gpt_cooldown",
    ):
        value = raw.get(name, getattr(defaults, name))
        if type(value) is not bool:
            raise ConfigValidationError(
                f"Config usage owner_bypass field '{name}' must be a boolean."
            )
        values[name] = value
    return OwnerBypassSettings(**values)


def _parse_daily_usage_limit_settings(usage: dict[str, object]) -> DailyUsageLimitSettings:
    raw = usage.get("daily_limits", {})
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config usage daily_limits must be an object.")
    defaults = DailyUsageLimitSettings()
    values: dict[str, int] = {}
    for name in (
        "chat_requests_per_user",
        "chat_input_tokens_per_user",
        "chat_output_tokens_per_user",
        "tool_calls_per_user",
    ):
        value = raw.get(name, getattr(defaults, name))
        if type(value) is not int or value <= 0:
            raise ConfigValidationError(
                f"Config usage daily_limits field '{name}' must be a positive integer."
            )
        values[name] = value
    return DailyUsageLimitSettings(**values)


def _parse_global_usage_limit_settings(usage: dict[str, object]) -> GlobalUsageLimitSettings:
    raw = usage.get("global_limits", {})
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config usage global_limits must be an object.")
    defaults = GlobalUsageLimitSettings()
    values: dict[str, int | None] = {}
    for name in (
        "chat_requests_per_day",
        "deepseek_input_tokens_per_day",
        "deepseek_output_tokens_per_day",
        "qwen_requests_per_day",
        "qwen_text_input_tokens_per_day",
        "qwen_text_output_tokens_per_day",
    ):
        value = raw.get(name, getattr(defaults, name))
        if value is not None and (type(value) is not int or value <= 0):
            raise ConfigValidationError(
                f"Config usage global_limits field '{name}' must be a positive integer or null."
            )
        values[name] = value
    return GlobalUsageLimitSettings(**values)


def _parse_usage_pricing_settings(usage: dict[str, object]) -> UsagePricingSettings:
    pricing = usage.get("pricing")
    if not isinstance(pricing, dict):
        raise ConfigValidationError("Config usage must contain a 'pricing' object.")
    currency = pricing.get("currency")
    if not isinstance(currency, str) or not currency.strip():
        raise ConfigValidationError("Config usage pricing field 'currency' must be a non-blank string.")
    raw_brave = pricing.get("brave_search", {"per_1000_requests": "0"})
    if not isinstance(raw_brave, dict):
        raise ConfigValidationError("Config usage pricing brave_search must be an object.")
    raw_per_thousand = raw_brave.get("per_1000_requests")
    try:
        brave_per_thousand = Decimal(str(raw_per_thousand))
    except (InvalidOperation, ValueError) as error:
        raise ConfigValidationError("Config Brave search per_1000_requests must be Decimal-compatible.") from error
    if not brave_per_thousand.is_finite() or brave_per_thousand < 0:
        raise ConfigValidationError("Config Brave search per_1000_requests must be non-negative.")
    return UsagePricingSettings(
        currency=currency.strip().upper(),
        deepseek=_parse_provider_pricing(pricing, "deepseek"),
        qwen_vision=_parse_provider_pricing(pricing, "qwen_vision"),
        qwen_text=_parse_optional_provider_pricing(pricing, "qwen_text"),
        openai_gpt=_parse_provider_pricing(pricing, "openai_gpt"),
        brave_search_per_1000_requests=brave_per_thousand,
    )


def _parse_provider_pricing(
    pricing: dict[str, object], provider_name: str
) -> ProviderPricing:
    provider = pricing.get(provider_name)
    if not isinstance(provider, dict):
        raise ConfigValidationError(
            f"Config usage pricing must contain a '{provider_name}' object."
        )
    return ProviderPricing(
        input_per_million_tokens=_decimal_value(
            provider, "input_per_million_tokens", section=f"pricing {provider_name}", nullable=False
        ),
        output_per_million_tokens=_decimal_value(
            provider, "output_per_million_tokens", section=f"pricing {provider_name}", nullable=False
        ),
        cached_input_per_million_tokens=_decimal_value(
            provider, "cached_input_per_million_tokens", section=f"pricing {provider_name}", nullable=True
        ),
    )


def _parse_optional_provider_pricing(
    pricing: dict[str, object], provider_name: str
) -> ProviderPricing:
    """Accept an unavailable price without borrowing another provider's rates."""
    if provider_name not in pricing:
        return ProviderPricing(
            input_per_million_tokens=Decimal("0"),
            output_per_million_tokens=Decimal("0"),
            cached_input_per_million_tokens=None,
        )
    return _parse_provider_pricing(pricing, provider_name)


def _parse_cost_limit_settings(
    usage: dict[str, object], pricing: UsagePricingSettings
) -> CostLimitSettings:
    cost_limits = usage.get("cost_limits")
    if not isinstance(cost_limits, dict):
        raise ConfigValidationError("Config usage must contain a 'cost_limits' object.")
    enabled = cost_limits.get("enabled")
    if type(enabled) is not bool:
        raise ConfigValidationError("Config usage cost_limits field 'enabled' must be a boolean.")
    values = {
        name: _decimal_value(cost_limits, name, section="cost_limits", nullable=True)
        for name in ("global_daily_cost", "guild_daily_cost", "user_daily_cost")
    }
    if enabled:
        if not pricing.configured:
            raise ConfigValidationError(
                "Cost limits require non-zero manual pricing for all providers."
            )
        if any(value is None or value <= Decimal("0") for value in values.values()):
            raise ConfigValidationError(
                "Enabled cost limits require positive global, guild, and user limits."
            )
    return CostLimitSettings(enabled=enabled, **values)


def _positive_integer(
    values: dict[str, object], name: str, *, section: str
) -> int:
    value = values.get(name)
    if type(value) is not int or value <= 0:
        raise ConfigValidationError(
            f"Config {section} field '{name}' must be a positive integer."
        )
    return value


def _decimal_value(
    values: dict[str, object], name: str, *, section: str, nullable: bool
) -> Decimal | None:
    value = values.get(name)
    if value is None and nullable:
        return None
    if not isinstance(value, str) or not value.strip():
        qualifier = "a Decimal string or null" if nullable else "a Decimal string"
        raise ConfigValidationError(
            f"Config {section} field '{name}' must be {qualifier}."
        )
    try:
        result = Decimal(value)
    except (InvalidOperation, ValueError) as error:
        raise ConfigValidationError(
            f"Config {section} field '{name}' must be a valid Decimal string."
        ) from error
    if not result.is_finite() or result < Decimal("0"):
        raise ConfigValidationError(
            f"Config {section} field '{name}' must be a non-negative Decimal."
        )
    return result


def _default_config_path() -> Path:
    return _project_root() / "config" / "bot_config.json"


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _validate_maintenance_state_path(value: Path) -> Path:
    """Validate and canonicalize the production-owned maintenance state path."""
    if not isinstance(value, Path):
        raise TypeError("Maintenance state_path must be a pathlib.Path.")
    if not value.is_absolute():
        raise ValueError("Maintenance state_path must be absolute.")
    if any(part in {"..", ".git", ".env", "prompts"} for part in value.parts):
        raise ValueError("Maintenance state_path contains a forbidden path component.")
    data_root = (_project_root() / "data").resolve()
    candidate = value.resolve()
    if candidate == data_root:
        raise ValueError("Maintenance state_path must name a file under data.")
    try:
        candidate.relative_to(data_root)
    except ValueError as error:
        raise ValueError("Maintenance state_path must remain under data.") from error
    return candidate
