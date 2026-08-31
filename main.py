import asyncio
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import inspect
from io import BytesIO
import logging
import os
from pathlib import Path

import discord
import httpx
from discord import app_commands
from dotenv import load_dotenv

from handlers.admin_context import (
    AdminContextHandler,
    InvalidTargetChannelError,
    UnsupportedAdminContextScopeError,
    format_context_inspection,
    format_context_preview,
)
from handlers.admin_context_mutation import (
    AdminContextMutationHandler,
    ContextRemoveLastApplyResult,
    ContextRemoveLastPreparation,
    InvalidContextMutationConfirmationError,
)
from handlers.admin_context_export import (
    AdminContextExportHandler,
    ContextExportOperationError,
)
from handlers.admin_memory import AdminMemoryHandler
from handlers.admin_maintenance import AdminMaintenanceHandler
from handlers.admin_chat_mode import AdminChatModeHandler
from handlers.admin_resonance_freeze import AdminResonanceFreezeHandler
from handlers.admin_update import (
    AdminUpdateHandler,
    UpdateAdminAuthorizationError,
    format_update_result,
    format_update_status_with_diagnostic,
    format_update_application_status,
)
from handlers.admin_resonance import AdminResonanceHandler
from handlers.resonance import PublicResonanceHandler
from handlers.admin_search import AdminSearchHandler
from handlers.admin_gpt import AdminGPTHandler
from handlers.admin_image_trace import (
    AdminImageTraceHandler,
    format_trace_detail,
    format_trace_summary,
)
from handlers.admin_text_search_trace import (
    AdminTextSearchTraceHandler,
    format_text_trace_detail,
    format_text_trace_summary,
)
from handlers.admin_guard import AdminCommandGuard, send_ephemeral
from handlers.admin_usage import AdminUsageHandler, InvalidUsageDaysError
from handlers.admin_observability import (
    AdminObservabilityHandler,
    InvalidRecentErrorHoursError,
)
from handlers.ambient_context_loader import AmbientContextLoader
from handlers.chat import ChatHandler
from handlers.gpt import GPTHandler
from handlers.discord_response_sender import DiscordResponseSender
from handlers.message_chat import MessageChatHandler
from handlers.safe_message_dispatch import dispatch_natural_message_safely
from handlers.search import SearchHandler
from services.admin_access import AdminAccessControl
from services.application.lifecycle import (
    ApplicationLifecycle,
    ApplicationState,
    install_shutdown_signal_handlers,
)
from services.chat_service import ChatService
from services.config_loader import BotSettings
from services.context_key_factory import ContextKeyFactory
from services.context_inspection import (
    AdminContextInspectionService,
    InvalidContextInspectionLimit,
    InvalidContextPreviewLimit,
)
from services.context_export import ContextExportService
from services.context_manager import ContextManager
from services.context_mutation import ContextMutationService, ContextMutationStatus
from services.context_mutation_confirmation import ContextMutationConfirmationStore
from services.external_research import (
    ExternalResearchEvidenceBudgeter,
    TextResearchCoordinator,
)
from services.memory.persistence_service import (
    ContextMemoryClearError,
    ContextMemoryInspectionError,
    ContextPersistenceService,
)
from services.memory.sqlite_memory_repository import SQLiteMemoryRepository
from services.maintenance.file_repository import FileMaintenanceStateRepository
from services.maintenance.guard import MaintenanceModeRequiredError, MaintenanceRequestGuard
from services.maintenance.models import MaintenanceTransitionStatus
from services.maintenance.service import MaintenanceModeService
from services.updater.file_repository import FileUpdateStateRepository
from services.updater.service import UpdateStagingService
from services.updater.application_service import UpdateApplicationService
from services.updater.file_application_repository import FileUpdateApplicationRepository
from services.updater.maintenance_interlock import UpdateMaintenanceInterlock
from services.updater.operation_coordinator import UpdateOperationCoordinator
from services.updater.boot_confirmation import UpdateBootConfirmationService
from services.updater.restart_coordinator import GracefulRestartCoordinator
from scripts.amas_launcher_protocol import LauncherProtocolRepository
from scripts.amas_launcher_protocol import LauncherRestartReason
from services.updater.models import (
    UpdateAlreadyReadyError,
    UpdateError,
    UpdateApplicationFailureCode,
    UpdateApplicationStatus,
    UpdateOperationInProgressError,
)
from services.ambient_context_formatter import AmbientContextFormatter
from services.conversation_formatter import ConversationFormatter
from services.image_attachment_service import ImageAttachmentService
from services.image_research_debug_trace import (
    ImageResearchDebugTraceRepository,
    ImageResearchDiagnosticTraceSettings,
)
from services.text_search_debug_trace import (
    TextSearchDebugTraceRepository,
    TextSearchDiagnosticTraceSettings,
)
from services.llm.deepseek import DeepSeekLLMProvider
from services.llm.openai_gpt_provider import OpenAIGPTProvider
from services.llm.provider_router import ProviderRouter
from services.llm.qwen_runtime import build_qwen_operational_providers
from services.message_trigger import MessageTrigger
from services.prompt_budget import PromptBudgetManager
from services.prompt_builder import PromptBuilder
from services.persona.prompt_identity_presenter import PromptIdentityPresenter
from services.persona.resonance_admin_service import (
    ResonanceAdminAuthorizationError,
    ResonanceAdminScopeError,
    ResonanceAdminService,
    ResonanceAdminTargetError,
    ResonanceImmutableIdentityError,
)
from services.persona.resonance_models import (
    ResonanceAdminReasonCode,
    validate_discord_decimal_id,
)
from services.persona.resonance_public_service import (
    ResonancePublicActorError,
    ResonancePublicScopeError,
    ResonancePublicService,
    ResonancePublicUnavailableError,
)
from services.persona.resonance_lifecycle import (
    create_resonance_repository,
    create_resonance_warning_state_service,
)
from services.persona.resonance_policy_engine import ResonancePolicyEngine
from services.persona.resonance_policy_application import ResonancePolicyApplicationService
from services.persona.file_resonance_freeze_repository import (
    FileResonanceFreezeStateRepository,
)
from services.persona.file_chat_runtime_mode_repository import (
    FileChatRuntimeModeRepository,
)
from services.persona.chat_runtime_mode_service import ChatRuntimeModeService
from services.persona.resonance_freeze_models import ResonanceFreezeTransitionStatus
from services.persona.resonance_freeze_service import ResonanceFreezeService
from services.persona.resonance_signal_detection import ResonanceSignalDetector
from services.persona.resonance_signal_pipeline import ResonanceSignalPipeline
from services.persona.resonance_relationship_evaluator import ResonanceRelationshipEvaluator
from services.persona.resonance_relationship_service import (
    ResonanceRelationshipEvaluationService,
)
from services.persona.resonance_interpersonal_candidate import (
    InterpersonalCandidateDetector,
)
from services.persona.resonance_interpersonal_evaluator import (
    ResonanceInterpersonalEventEvaluator,
)
from services.persona.resonance_interpersonal_shadow import (
    ResonanceInterpersonalShadowService,
)
from services.persona.resonance_interpersonal_mutation import (
    ResonanceInterpersonalMutationService,
)
from services.persona.resonance_warning_policy_bridge import ResonanceWarningPolicyBridge
from services.persona.resonance_warning_service import ResonanceWarningStateService
from services.persona.runtime_context import TrustedRuntimeContextResolver
from services.persona.sqlite_resonance_repository import (
    ResonanceNoChangeError,
    ResonanceRevisionConflictError,
    SQLiteResonanceRepository,
)
from services.search.search_orchestrator import SearchOrchestrator
from services.search.search_plan_builder import SearchPlanBuilder
from services.search.search_policy_engine import SearchPolicyEngine
from services.search.brave_search_provider import BraveSearchProvider
from services.search.serpapi_google_text_provider import SerpApiGoogleTextProvider
from services.search.youtube_lyrics_provider import YouTubeDataApiProvider
from services.search.lyrics_youtube_fallback import LyricsYouTubeDescriptionFallback
from services.search.search_result_normalizer import SearchResultNormalizer
from services.search.evidence_bundle_builder import EvidenceBundleBuilder
from services.search.search_usage import SearchUsageAccountingService
from services.search.url_safety_validator import UrlSafetyValidator
from services.search.safe_page_fetcher import SafePageFetcher
from services.search.page_research_service import PageResearchService
from services.search.qwen_visual_evidence_extractor import QwenVisualEvidenceExtractor
from services.search.image_research_orchestrator import ImageResearchOrchestrator
from services.search.image_research_backend import (
    CurrentImageResearchBackend,
    ImageResearchBackendRouter,
)
from services.search.image_research_usage import ImageResearchUsageRecorder
from services.search.google_cloud_vision_web_detection_provider import (
    GoogleCloudVisionWebDetectionProvider,
)
from services.search.hybrid_image_search_router import HybridImageSearchRouter
from services.search.serpapi_google_lens_provider import SerpApiGoogleLensProvider
from services.search.serpapi_lens_request_coordinator import SerpApiLensRequestCoordinator
from services.search.lens_result_consensus_resolver import (
    DeepSeekLensCandidateCanonicalizer,
    DeepSeekLensCandidateExtractor,
    LensResultConsensusResolver,
)
from services.search.serpapi_lens_image_research_backend import (
    HybridLensImageResearchBackend,
    SerpApiLensImageResearchBackend,
)
from services.research import ResearchService
from services.research.gemini_search_provider import (
    GeminiSearchProvider,
    GeminiSearchSettings,
)
from services.search_decision import (
    DeepSeekSearchDecisionClassifier,
    SearchDecisionPolicy,
)
from services.safety.provider import AllowAllSafetyDecisionProvider
from services.safety.candidate_gate import SafetyCandidateGate
from services.safety.deepseek_classifier import DeepSeekSafetyClassifier
from services.safety.shadow import SafetyClassifierShadowObserver
from services.summary_coordinator import SummaryCoordinator
from services.summary_provider_executor import SummaryProviderExecutor
from services.summary_service import SummaryService
from services.token_estimator import ConservativeTokenEstimator
from services.observability.health_registry import HealthRegistry
from services.observability.logging_config import configure_logging
from services.observability.error_classifier import ErrorCategory, ErrorClassifier
from services.startup.startup_validator import StartupValidator
from services.usage.provider_concurrency import (
    ProviderConcurrencyLimiter,
    ProviderConcurrencyLimits,
)
from services.usage.rate_limiter import RateLimiter
from services.usage.owner_bypass import OwnerBypassPolicy
from services.usage.provider_circuit_breaker import ProviderCircuitBreaker
from services.llm.provider_error_classification import classify_provider_failure
from services.llm.provider_errors import ProviderCallNotAttemptedError
from services.usage.sqlite_usage_repository import SQLiteUsageRepository
from services.usage.usage_accounting import UsageAccountingService
from services.usage.usage_query_service import (
    SafetyClassifierUsageSummary,
    UsageQueryService,
)
from services.usage.summary_usage import SummaryUsageAccountingService
from services.usage.safety_classifier_usage import SafetyClassifierUsageAccountingService
from services.version_info import VersionInfoService


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
RUNTIME_CONFIG_PATH = PROJECT_ROOT / "config" / "bot_config.json"
load_dotenv(PROJECT_ROOT / ".env")
DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")


def _build_external_text_research_runtime(
    settings: BotSettings,
    environment: Mapping[str, str],
) -> tuple[TextResearchCoordinator | None, tuple[object, ...]]:
    """Construct one classifier and one research client only when enabled."""

    if not settings.search.external_text_research_enabled:
        return None, ()
    search_decision_classifier = DeepSeekSearchDecisionClassifier(
        model=settings.providers.deepseek.model,
        base_url=settings.providers.deepseek.base_url,
    )
    gemini_search_provider = GeminiSearchProvider(
        GeminiSearchSettings(api_key=environment.get("GEMINI_API_KEY"))
    )
    coordinator = TextResearchCoordinator(
        SearchDecisionPolicy(search_decision_classifier),
        ResearchService(gemini_search_provider),
        ExternalResearchEvidenceBudgeter(
            settings.search.external_research_max_evidence_chars
        ),
        decision_observation_getter=(
            lambda: search_decision_classifier.last_observation
        ),
    )
    return coordinator, (search_decision_classifier, gemini_search_provider)


class DiscordBot(discord.Client):
    def __init__(self) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents)
        self.tree = app_commands.CommandTree(self)
        self.chat_handler: ChatHandler | None = None
        self.admin_guard: AdminCommandGuard | None = None
        self.admin_context_handler: AdminContextHandler | None = None
        self.admin_context_export_handler: AdminContextExportHandler | None = None
        self.admin_context_mutation_handler: AdminContextMutationHandler | None = None
        self.admin_usage_handler: AdminUsageHandler | None = None
        self.admin_observability_handler: AdminObservabilityHandler | None = None
        self.admin_memory_handler: AdminMemoryHandler | None = None
        self.admin_maintenance_handler: AdminMaintenanceHandler | None = None
        self.admin_update_handler: AdminUpdateHandler | None = None
        self.update_application_service: UpdateApplicationService | None = None
        self.admin_gpt_handler: AdminGPTHandler | None = None
        self.admin_search_handler: AdminSearchHandler | None = None
        self.admin_image_trace_handler: AdminImageTraceHandler | None = None
        self.admin_text_search_trace_handler: AdminTextSearchTraceHandler | None = None
        self.admin_resonance_handler: AdminResonanceHandler | None = None
        self.admin_resonance_freeze_handler: AdminResonanceFreezeHandler | None = None
        self.admin_chat_mode_handler: AdminChatModeHandler | None = None
        self.public_resonance_handler: PublicResonanceHandler | None = None
        self.message_chat_handler: MessageChatHandler | None = None
        self.gpt_handler: GPTHandler | None = None
        self.search_handler: SearchHandler | None = None
        self.gpt_premium_enabled = False
        self.allow_slash_ask_in_admin = False
        self._closeable_providers: tuple[object, ...] = ()
        self._lifecycle = ApplicationLifecycle()
        self._health_registry: HealthRegistry | None = None
        self._shutdown_lock = asyncio.Lock()
        self._shutdown_complete = False
        self._shutdown_grace_seconds = 30.0
        self._startup_settings: BotSettings | None = None
        self.owner_bypass_policy: OwnerBypassPolicy | None = None
        self._resonance_repository: SQLiteResonanceRepository | None = None
        self._resonance_policy_engine: ResonancePolicyEngine | None = None
        self._resonance_signal_pipeline: ResonanceSignalPipeline | None = None
        self._resonance_warning_state_service: ResonanceWarningStateService | None = None
        self.resonance_freeze_service: ResonanceFreezeService | None = None
        self.maintenance_service: MaintenanceModeService | None = None
        self.maintenance_guard: MaintenanceRequestGuard | None = None
        self.restart_coordinator: GracefulRestartCoordinator | None = None
        self.boot_confirmation_service: UpdateBootConfirmationService | None = None
        self.process_exit_code = 0

    async def validate_startup(self) -> BotSettings:
        """Run local validation before ``Client.start`` can contact Discord."""
        if self._startup_settings is None:
            self._startup_settings = await StartupValidator(
                config_path=RUNTIME_CONFIG_PATH
            ).validate()
        return self._startup_settings

    def _register_closeable(self, resource: object | None) -> None:
        """Register one resource by identity so each client closes at most once."""
        if resource is None or any(
            existing is resource for existing in self._closeable_providers
        ):
            return
        self._closeable_providers = (*self._closeable_providers, resource)

    async def setup_hook(self) -> None:
        settings = await self.validate_startup()
        if self.user is None:
            raise RuntimeError("Discord bot user is unavailable during setup.")
        self._shutdown_grace_seconds = settings.operations.shutdown_grace_seconds
        maintenance_service = MaintenanceModeService(
            FileMaintenanceStateRepository(settings.maintenance.state_path)
        )
        self.maintenance_service = maintenance_service
        self.maintenance_guard = MaintenanceRequestGuard(
            maintenance_service, settings.maintenance.public_message
        )
        update_coordinator = UpdateOperationCoordinator()
        update_application_repository = FileUpdateApplicationRepository(
            settings.updater.workspace_path / "application"
        )
        self.update_maintenance_interlock = UpdateMaintenanceInterlock(
            update_coordinator, update_application_repository
        )
        update_service = UpdateStagingService(
            settings=settings.updater,
            project_root=PROJECT_ROOT,
            repository=FileUpdateStateRepository(settings.updater.workspace_path / "state.json"),
            coordinator=update_coordinator,
            application_repository=update_application_repository,
        )
        application_service = UpdateApplicationService(
            project_root=PROJECT_ROOT,
            settings=settings.updater,
            staging_service=update_service,
            repository=update_application_repository,
            maintenance_guard=self.maintenance_guard,
            coordinator=update_coordinator,
        )
        self.update_application_service = application_service
        # Direct ``python main.py`` is intentionally not allowed to consume a
        # pending verification journal.  Only the stable launcher owns the
        # APPLIED/ROLLED_BACK child lifecycle and can perform bounded recovery.
        if os.environ.get("AMAS_LAUNCHER_MANAGED") != "1":
            if application_service.get_status().status is not UpdateApplicationStatus.EMPTY:
                raise RuntimeError(
                    "A stable launcher is required for updater recovery."
                )
        await application_service.recover_incomplete_operation()
        launcher_protocol = LauncherProtocolRepository(
            settings.updater.workspace_path / "launcher"
        )
        self.restart_coordinator = GracefulRestartCoordinator(
            launcher_protocol,
            close_callback=self._close_for_graceful_restart,
        )
        self.boot_confirmation_service = UpdateBootConfirmationService(
            application_service=application_service,
            protocol_repository=launcher_protocol,
            staging_service=update_service,
            maintenance_interlock=self.update_maintenance_interlock,
            maintenance_service=maintenance_service,
            actor_user_id=str(settings.persona.creator_user_id),
        )
        self.admin_update_handler = AdminUpdateHandler(
            update_service,
            creator_user_id=settings.persona.creator_user_id,
            maintenance_guard=self.maintenance_guard,
            application_service=application_service,
        )
        maintenance_state = maintenance_service.get_state()
        logger.info(
            "Maintenance mode initialized active=%s revision=%d.",
            maintenance_state.active,
            maintenance_state.revision,
        )
        health_registry = HealthRegistry(
            self._lifecycle,
            recent_error_capacity=settings.operations.health_recent_error_capacity,
            rate_limits_enabled=settings.usage.rate_limits.enabled,
            memory_enabled=settings.memory.persistence.enabled,
            openai_gpt_enabled=settings.providers.openai_gpt.enabled,
            qwen_text_enabled=settings.providers.qwen_text is not None,
            search_enabled=settings.search.enabled,
            search_explicit_command_enabled=(
                settings.search.policy.explicit_command_enabled
            ),
            search_image_clue_extraction_enabled=(
                settings.search.policy.image_clue_extraction_enabled
            ),
            page_fetch_enabled=(
                settings.search.page_fetch is not None
                and settings.search.page_fetch.enabled
            ),
            image_research_enabled=(
                settings.search.image_research is not None
                and settings.search.image_research.enabled
            ),
        )
        self._health_registry = health_registry
        context_settings = settings.context
        prompt_builder = PromptBuilder(persona_settings=settings.persona)
        context_manager = ContextManager(max_messages=context_settings.max_messages)
        self._resonance_policy_engine = ResonancePolicyEngine(
            settings.persona.resonance_policy
        )
        logger.info(
            "Persona resonance policy initialized enabled=%s mode=%s.",
            settings.persona.resonance_policy.enabled,
            settings.persona.resonance_policy.mode,
        )
        resonance_repository = create_resonance_repository(settings.persona)
        if resonance_repository is not None:
            logger.info(
                "Persona resonance persistence initialized enabled=true schema_version=%d "
                "database_path=%s.",
                resonance_repository.schema_version(),
                resonance_repository.database_path,
            )
        self._resonance_repository = resonance_repository
        resonance_freeze_service: ResonanceFreezeService | None = None
        if resonance_repository is not None:
            resonance_freeze_service = ResonanceFreezeService(
                FileResonanceFreezeStateRepository(
                    resonance_repository.database_path.parent / "resonance_freeze_state.json"
                )
            )
            resonance_repository.set_automatic_mutation_freeze_service(
                resonance_freeze_service
            )
            freeze_state = resonance_freeze_service.get_state()
            logger.info(
                "Persona resonance automatic-mutation freeze initialized frozen=%s revision=%d.",
                freeze_state.resonance_frozen,
                freeze_state.revision,
            )
        self.resonance_freeze_service = resonance_freeze_service
        resonance_warning_state_service = create_resonance_warning_state_service(
            settings.persona,
            resonance_repository,
        )
        if resonance_warning_state_service is not None:
            logger.info("Persona resonance warning state initialized enabled=true.")
        self._resonance_warning_state_service = resonance_warning_state_service
        resonance_signal_pipeline: ResonanceSignalPipeline | None = None
        if settings.persona.resonance_signal_detection.enabled:
            if resonance_repository is None:
                raise RuntimeError(
                    "Enabled resonance signal detection requires resonance persistence."
                )
            if resonance_warning_state_service is None:
                raise RuntimeError(
                    "Enabled resonance signal detection requires warning state service."
                )
            application_service = ResonancePolicyApplicationService(
                creator_user_id=str(settings.persona.creator_user_id),
                default_human_resonance=settings.persona.default_human_resonance,
                settings=settings.persona.resonance_policy,
                policy_engine=self._resonance_policy_engine,
                repository=resonance_repository,
            )
            resonance_signal_pipeline = ResonanceSignalPipeline(
                detector=ResonanceSignalDetector(
                    settings.persona.resonance_signal_detection
                ),
                warning_policy_bridge=ResonanceWarningPolicyBridge(
                    warning_state_service=resonance_warning_state_service,
                    application_service=application_service,
                ),
            )
            logger.info("Persona resonance signal detection initialized enabled=true.")
        self._resonance_signal_pipeline = resonance_signal_pipeline
        memory_repository: SQLiteMemoryRepository | None = None
        if settings.memory.persistence.enabled:
            memory_repository = SQLiteMemoryRepository(
                settings.memory.persistence.database_path
            )
            await memory_repository.initialize()
            memory_schema_version = await memory_repository.schema_version()
            if await memory_repository.quick_check() != "ok":
                raise RuntimeError("Memory SQLite quick_check failed during startup.")
            await health_registry.mark_memory_initialized(memory_schema_version)
        context_persistence = ContextPersistenceService(
            context_manager,
            settings.memory.persistence,
            memory_repository,
            health_registry=health_registry,
        )
        if (
            settings.memory.persistence.enabled
            and settings.memory.persistence.cleanup_on_startup
        ):
            removed_contexts = await context_persistence.cleanup_expired()
            logger.info(
                "Memory retention startup cleanup completed deleted_context_count=%d.",
                removed_contexts,
            )
            if context_persistence.last_cleanup_failed:
                await self._lifecycle.mark_degraded()
        token_estimator = ConservativeTokenEstimator()
        # Summary and memory inputs retain raw Discord display names.  Only the
        # final ChatService prompt receives the controlled relationship alias.
        conversation_formatter = ConversationFormatter()
        prompt_identity_presenter = (
            PromptIdentityPresenter(
                creator_user_id=settings.persona.creator_user_id
            )
            if settings.persona.enabled and settings.persona.creator_user_id is not None
            else None
        )
        final_prompt_conversation_formatter = ConversationFormatter(
            prompt_identity_presenter=prompt_identity_presenter
        )
        ambient_context_formatter = AmbientContextFormatter(
            prompt_identity_presenter=prompt_identity_presenter
        )
        context_key_factory = ContextKeyFactory(context_settings.scope)
        prompt_budget_manager = PromptBudgetManager(context_settings, token_estimator)
        search_policy_engine = SearchPolicyEngine(
            settings.search.policy, settings.search.image_research
        )
        search_plan_builder = SearchPlanBuilder(settings.search.policy)
        brave_search_provider: BraveSearchProvider | None = None
        lyrics_secondary_provider: SerpApiGoogleTextProvider | None = None
        youtube_lyrics_provider: YouTubeDataApiProvider | None = None
        lyrics_youtube_fallback: LyricsYouTubeDescriptionFallback | None = None
        page_fetch_client: httpx.AsyncClient | None = None
        safe_page_fetcher: SafePageFetcher | None = None
        page_research_service: PageResearchService | None = None
        result_normalizer = None
        evidence_bundle_builder = None
        if (
            settings.search.enabled
            and settings.search.provider is not None
            and settings.search.provider.enabled
        ):
            if settings.search.execution is None:
                raise RuntimeError("Enabled Brave search requires execution settings.")
            brave_search_provider = BraveSearchProvider.from_environment(
                settings.search.provider, settings.search.execution
            )
            result_normalizer = SearchResultNormalizer(
                settings.search.execution, settings.search.source_preferences,
                max_total_results=settings.search.provider.max_total_results,
            )
            evidence_bundle_builder = EvidenceBundleBuilder(settings.search.execution)
            if (
                settings.search.page_fetch is not None
                and settings.search.page_fetch.enabled
            ):
                page_fetch_client = httpx.AsyncClient(
                    follow_redirects=False,
                    trust_env=False,
                    timeout=httpx.Timeout(
                        settings.search.page_fetch.timeout_seconds,
                        connect=settings.search.page_fetch.connect_timeout_seconds,
                    ),
                )
                url_safety_validator = UrlSafetyValidator(
                    reject_url_credentials=settings.search.page_fetch.reject_url_credentials,
                    reject_non_standard_ports=settings.search.page_fetch.reject_non_standard_ports,
                    dns_timeout_seconds=settings.search.page_fetch.connect_timeout_seconds,
                )
                safe_page_fetcher = SafePageFetcher(
                    settings.search.page_fetch, url_safety_validator,
                    client=page_fetch_client,
                )
                page_research_service = PageResearchService(
                    settings.search.page_fetch, safe_page_fetcher,
                    health_registry=health_registry,
                )
                await health_registry.mark_page_fetch_initialized()
        if settings.search.lyrics_secondary_provider.enabled:
            lyrics_secondary_provider = SerpApiGoogleTextProvider.from_environment(
                settings.search.lyrics_secondary_provider
            )
        if settings.search.lyrics_youtube_description_fallback.enabled:
            youtube_lyrics_provider = YouTubeDataApiProvider.from_environment(
                settings.search.lyrics_youtube_description_fallback
            )
        search_orchestrator = SearchOrchestrator(
            settings.search,
            search_policy_engine,
            search_plan_builder,
            provider=brave_search_provider,
            health_registry=health_registry,
            result_normalizer=result_normalizer,
            bundle_builder=evidence_bundle_builder,
            page_research_service=page_research_service,
            lyrics_secondary_provider=lyrics_secondary_provider,
        )
        await health_registry.mark_search_initialized(
            provider_configured=search_orchestrator.provider_configured,
            fake_provider_active=search_orchestrator.fake_provider_active,
            provider_name=("brave" if brave_search_provider is not None else None),
        )
        usage_repository = SQLiteUsageRepository(settings.usage.database_path)
        await usage_repository.initialize()
        await health_registry.mark_database_initialized()
        image_trace_repository: ImageResearchDebugTraceRepository | None = None
        image_research_settings = settings.search.image_research
        if (
            image_research_settings is not None
            and image_research_settings.diagnostic_trace.enabled
        ):
            trace_config = image_research_settings.diagnostic_trace
            image_trace_repository = ImageResearchDebugTraceRepository(
                settings.usage.database_path,
                ImageResearchDiagnosticTraceSettings(
                    enabled=trace_config.enabled,
                    retention_minutes=trace_config.retention_minutes,
                    max_records=trace_config.max_records,
                    owner_lookup_enabled=trace_config.owner_lookup_enabled,
                ),
            )
            try:
                await image_trace_repository.initialize()
            except Exception as error:
                logger.warning(
                    "Image research diagnostic trace startup cleanup failed error_type=%s.",
                    type(error).__name__,
                )
                image_trace_repository = None
        text_search_trace_repository: TextSearchDebugTraceRepository | None = None
        if settings.search.diagnostic_trace.enabled:
            trace_config = settings.search.diagnostic_trace
            text_search_trace_repository = TextSearchDebugTraceRepository(
                settings.usage.database_path,
                TextSearchDiagnosticTraceSettings(
                    enabled=trace_config.enabled,
                    retention_minutes=trace_config.retention_minutes,
                    max_records=trace_config.max_records,
                    owner_lookup_enabled=trace_config.owner_lookup_enabled,
                ),
            )
            try:
                await text_search_trace_repository.initialize()
            except Exception as error:
                logger.warning(
                    "Text search diagnostic trace startup cleanup failed error_type=%s.",
                    type(error).__name__,
                )
                text_search_trace_repository = None
        usage_query_service = UsageQueryService(
            usage_repository,
            timezone=settings.usage.timezone,
            retention_days=settings.usage.retention_days,
            pricing=settings.usage.pricing,
            cost_limits=settings.usage.cost_limits,
        )
        try:
            removed_usage_events = await usage_query_service.startup_cleanup()
            logger.info(
                "Usage retention startup cleanup completed deleted_event_count=%d.",
                removed_usage_events,
            )
        except Exception as error:
            await health_registry.record_database_error(ErrorCategory.DATABASE)
            await self._lifecycle.mark_degraded()
            logger.error(
                "Usage retention startup cleanup failed error_type=%s.",
                type(error).__name__,
                exc_info=True,
            )
        usage_accounting = UsageAccountingService(
            usage_repository,
            settings.usage,
            usage_query_service,
            settings.gpt_premium,
            health_registry=health_registry,
        )
        summary_usage_accounting = SummaryUsageAccountingService(
            usage_repository,
            settings.usage,
            usage_query_service,
            health_registry=health_registry,
        )
        owner_bypass_policy = OwnerBypassPolicy(
            settings.admin.owner_user_ids, settings.usage.owner_bypass
        )
        self.owner_bypass_policy = owner_bypass_policy
        image_research_usage_recorder = ImageResearchUsageRecorder(
            usage_repository, settings.usage, usage_query_service
        )
        search_usage_accounting = SearchUsageAccountingService(
            usage_repository, settings.usage, usage_query_service, settings.search.limits,
            owner_bypass_policy,
        )
        search_orchestrator.set_usage_accounting(search_usage_accounting)
        if youtube_lyrics_provider is not None:
            lyrics_youtube_fallback = LyricsYouTubeDescriptionFallback(
                settings.search.lyrics_youtube_description_fallback,
                youtube_lyrics_provider,
                search_usage_accounting,
            )
        rate_limiter = RateLimiter(
            enabled=settings.usage.rate_limits.enabled,
            user_requests_per_minute=(
                settings.usage.rate_limits.user_requests_per_minute
            ),
            user_images_per_minute=settings.usage.rate_limits.user_images_per_minute,
            user_gpt_requests_per_minute=(
                settings.usage.rate_limits.user_gpt_requests_per_minute
            ),
            user_search_requests_per_minute=(
                settings.search.limits.user_requests_per_minute
            ),
        )
        provider_concurrency_limiter = ProviderConcurrencyLimiter(
            ProviderConcurrencyLimits(
                deepseek_max_concurrent=(
                    settings.usage.rate_limits.deepseek_max_concurrent
                ),
                qwen_max_concurrent=settings.usage.rate_limits.qwen_max_concurrent,
                openai_gpt_max_concurrent=(
                    settings.usage.rate_limits.gpt_max_concurrent
                ),
                qwen_text_max_concurrent=(
                    settings.usage.rate_limits.qwen_text_max_concurrent
                ),
            )
        )
        provider_circuit_breaker = ProviderCircuitBreaker()
        deepseek_provider = DeepSeekLLMProvider.from_environment(
            settings.providers.deepseek
        )
        self._register_closeable(deepseek_provider)
        text_research_coordinator, text_research_resources = (
            _build_external_text_research_runtime(settings, os.environ)
        )
        for resource in text_research_resources:
            self._register_closeable(resource)
        if text_research_coordinator is not None:
            logger.info(
                "External text research initialized enabled=true "
                "decision_provider=deepseek research_provider=gemini."
            )
        qwen_text_settings = settings.providers.qwen_text
        if qwen_text_settings is None:
            raise RuntimeError("Qwen text provider settings are unavailable.")
        qwen_text_provider, qwen_vision_provider, qwen_character_provider = (
            await build_qwen_operational_providers(
                text_settings=qwen_text_settings,
                vision_settings=settings.providers.qwen_vision,
                character_settings=settings.providers.qwen_character,
            )
        )
        self._register_closeable(qwen_text_provider)
        self._register_closeable(qwen_vision_provider)
        if qwen_character_provider is not None:
            self._register_closeable(qwen_character_provider)
        chat_runtime_mode_service = ChatRuntimeModeService(
            FileChatRuntimeModeRepository(
                Path(__file__).resolve().parent / "data" / "chat_runtime_mode.json"
            ),
            assistant_provider_available=True,
            character_provider_available=qwen_character_provider is not None,
        )
        chat_mode_resolution = chat_runtime_mode_service.get_resolution()
        logger.info(
            "Chat runtime mode initialized requested=%s effective=%s revision=%s "
            "character_provider_available=%s persisted_state_healthy=%s degraded_reason=%s.",
            (
                chat_mode_resolution.requested_mode.value
                if chat_mode_resolution.requested_mode is not None
                else "invalid"
            ),
            chat_mode_resolution.effective_mode.value,
            (
                chat_mode_resolution.state.revision
                if chat_mode_resolution.state is not None
                else "unknown"
            ),
            chat_mode_resolution.character_provider_available,
            chat_mode_resolution.persisted_state_healthy,
            (
                chat_mode_resolution.degraded_reason.value
                if chat_mode_resolution.degraded_reason is not None
                else "none"
            ),
        )
        openai_gpt_provider: OpenAIGPTProvider | None = None
        if settings.providers.openai_gpt.enabled:
            openai_gpt_provider = OpenAIGPTProvider.from_environment(
                settings.providers.openai_gpt
            )
            self._register_closeable(openai_gpt_provider)
        provider_router = ProviderRouter(
            deepseek_provider=deepseek_provider,
            qwen_text_provider=qwen_text_provider,
            qwen_character_provider=qwen_character_provider,
            qwen_vision_provider=qwen_vision_provider,
            text_provider_name=settings.routing.text_provider,
            openai_gpt_provider=openai_gpt_provider,
            openai_gpt_enabled=settings.providers.openai_gpt.enabled,
        )
        primary_text_provider = (
            deepseek_provider
            if settings.routing.text_provider == "deepseek"
            else qwen_text_provider
        )
        image_research_orchestrator: ImageResearchOrchestrator | None = None
        image_research_backend: ImageResearchBackendRouter | None = None
        reverse_image_search_provider: GoogleCloudVisionWebDetectionProvider | None = None
        serpapi_lens_provider: SerpApiGoogleLensProvider | None = None
        if (
            settings.search.image_research is not None
            and settings.search.image_research.enabled
        ):
            async def generate_visual_evidence(provider, request):
                """Hold the Qwen semaphore for this one extraction call only."""
                circuit = await provider_circuit_breaker.allow_request("qwen_vision")
                if not circuit.request_allowed:
                    logger.warning(
                        "Qwen visual evidence circuit is open failure_code=%s retry_after_set=%s.",
                        circuit.reason.value if circuit.reason is not None else "unknown",
                        circuit.retry_after is not None,
                    )
                    raise ProviderCallNotAttemptedError(
                        "Qwen visual evidence provider is locally unavailable."
                    )
                await health_registry.record_provider_request("qwen_vision")
                try:
                    result = await provider_concurrency_limiter.generate(
                        "qwen_vision", provider, request,
                        queue_timeout_seconds=settings.search.image_research.visual_extraction.timeout_seconds,
                    )
                except Exception as error:
                    await provider_circuit_breaker.record_failure(
                        "qwen_vision", classify_provider_failure(error)
                    )
                    await health_registry.record_provider_failure(
                        "qwen_vision", ErrorClassifier.classify(error)
                    )
                    raise
                await provider_circuit_breaker.record_success("qwen_vision")
                await health_registry.record_provider_success("qwen_vision")
                return result

            reverse_settings = settings.search.image_research.reverse_image_search
            hybrid_image_search_router: HybridImageSearchRouter | None = None
            if (
                reverse_settings.enabled
                and reverse_settings.provider == "google_cloud_vision"
            ):
                # The provider remains safely unavailable when the optional
                # API key is absent; startup must not depend on this feature.
                reverse_image_search_provider = (
                    GoogleCloudVisionWebDetectionProvider.from_environment(
                        reverse_settings
                    )
                )
                hybrid_image_search_router = HybridImageSearchRouter(
                    reverse_settings,
                    provider=reverse_image_search_provider,
                    usage_accounting=search_usage_accounting,
                )
            image_research_orchestrator = ImageResearchOrchestrator(
                settings=settings.search.image_research,
                visual_extractor=QwenVisualEvidenceExtractor(
                    qwen_vision_provider,
                    settings.search.image_research.visual_extraction,
                    generate=generate_visual_evidence,
                    usage_recorder=image_research_usage_recorder,
                ),
                search_orchestrator=search_orchestrator,
                health_registry=health_registry,
                hybrid_image_search_router=hybrid_image_search_router,
            )
            current_image_research_backend = CurrentImageResearchBackend(
                image_research_orchestrator,
                rate_limiter=rate_limiter,
            )
            lens_settings = settings.search.image_research.serpapi_lens
            # SerpApi intentionally remains optional: a missing key makes this
            # provider unavailable for the request and the selected backend
            # safely falls back to the existing Cloud Vision path.
            serpapi_lens_provider = SerpApiGoogleLensProvider.from_environment(
                lens_settings
            )
            lens_coordinator = SerpApiLensRequestCoordinator(
                lens_settings,
                serpapi_lens_provider,
                search_usage_accounting,
            )
            lens_consensus_resolver = LensResultConsensusResolver(
                DeepSeekLensCandidateExtractor(deepseek_provider),
                candidate_canonicalizer=DeepSeekLensCandidateCanonicalizer(
                    deepseek_provider
                ),
                settings=lens_settings.consensus,
                usage_recorder=image_research_usage_recorder,
            )
            image_research_backend = ImageResearchBackendRouter(
                settings.search.image_research,
                current_backend=current_image_research_backend,
                serpapi_lens_backend=SerpApiLensImageResearchBackend(
                    current_backend=current_image_research_backend,
                    lens_coordinator=lens_coordinator,
                    consensus_resolver=lens_consensus_resolver,
                ),
                hybrid_lens_backend=HybridLensImageResearchBackend(
                    current_backend=current_image_research_backend,
                    lens_coordinator=lens_coordinator,
                    consensus_resolver=lens_consensus_resolver,
                ),
            )
            logger.info(
                "Image research backend initialized "
                "config_source=config/bot_config.json "
                "configured_image_research_backend=%s "
                "effective_image_research_backend=%s "
                "backend_fallback_applied=%s backend_fallback_reason=%s "
                "serpapi_lens_enabled=%s serpapi_lens_provider_available=%s.",
                image_research_backend.configured_backend,
                image_research_backend.selected_backend_name,
                image_research_backend.backend_fallback_applied,
                image_research_backend.backend_fallback_reason,
                lens_settings.enabled,
                serpapi_lens_provider.available,
            )
            await health_registry.mark_image_research_initialized()
        await health_registry.mark_provider_initialized(
            "deepseek", deepseek_provider.model_name
        )
        await health_registry.mark_provider_initialized(
            "qwen_text", qwen_text_provider.model_name
        )
        await health_registry.mark_provider_initialized(
            "qwen_vision", qwen_vision_provider.model_name
        )
        if qwen_character_provider is not None:
            await health_registry.mark_provider_initialized(
                "qwen_character", qwen_character_provider.model_name
            )
        qwen_text_circuit = await provider_circuit_breaker.snapshot("qwen_text")
        logger.info(
            "Qwen text provider initialized configured=true constructed=true "
            "provider=qwen_text model=%s circuit_state=%s.",
            qwen_text_provider.model_name,
            qwen_text_circuit.state.value,
        )
        if openai_gpt_provider is not None:
            await health_registry.mark_provider_initialized(
                "openai_gpt", openai_gpt_provider.model_name
            )
        safety_classifier: DeepSeekSafetyClassifier | None = None
        safety_classifier_shadow_observer: SafetyClassifierShadowObserver | None = None
        if settings.safety_classifier.mode == "shadow":
            safety_classifier_usage = SafetyClassifierUsageAccountingService(
                usage_repository,
                settings.usage,
                usage_query_service,
                health_registry=health_registry,
            )
            safety_classifier = DeepSeekSafetyClassifier(
                model=settings.providers.deepseek.model,
                base_url=settings.providers.deepseek.base_url,
                attempt_recorder=safety_classifier_usage,
            )
            safety_classifier_shadow_observer = SafetyClassifierShadowObserver(
                SafetyCandidateGate(),
                safety_classifier,
            )
            logger.info("Safety classifier shadow runtime initialized mode=shadow.")
        for item in (
            resonance_repository,
            memory_repository,
            usage_repository,
            brave_search_provider,
            lyrics_secondary_provider,
            youtube_lyrics_provider,
            page_fetch_client,
            reverse_image_search_provider,
            serpapi_lens_provider,
            safety_classifier,
        ):
            self._register_closeable(item)
        summary_provider_executor = SummaryProviderExecutor(
            deepseek_provider,
            concurrency_limiter=provider_concurrency_limiter,
            circuit_breaker=provider_circuit_breaker,
            health_registry=health_registry,
            timeout_seconds=settings.providers.deepseek.timeout_seconds,
        )
        summary_service = SummaryService(
            deepseek_provider,
            token_estimator,
            context_settings.summary_target_tokens,
            timeout_seconds=settings.providers.deepseek.timeout_seconds,
            conversation_formatter=conversation_formatter,
            generate_request=summary_provider_executor.generate,
        )
        summary_coordinator = SummaryCoordinator(
            context_manager,
            summary_service,
            token_estimator,
            context_settings,
            conversation_formatter=conversation_formatter,
            summary_usage_accounting=summary_usage_accounting,
        )
        relationship_evaluation_service: ResonanceRelationshipEvaluationService | None = None
        if settings.persona.resonance_relationship_evaluation.enabled:
            if resonance_repository is None:
                raise RuntimeError(
                    "Enabled relationship evaluation requires resonance persistence."
                )
            relationship_application_service = ResonancePolicyApplicationService(
                creator_user_id=str(settings.persona.creator_user_id),
                default_human_resonance=settings.persona.default_human_resonance,
                settings=settings.persona.resonance_policy,
                policy_engine=self._resonance_policy_engine,
                repository=resonance_repository,
            )
            relationship_evaluation_service = ResonanceRelationshipEvaluationService(
                settings=settings.persona.resonance_relationship_evaluation,
                evaluator=ResonanceRelationshipEvaluator(summary_provider_executor),
                repository=resonance_repository,
                application_service=relationship_application_service,
                usage_accounting=summary_usage_accounting,
                token_estimator=token_estimator,
            )
            logger.info("Persona relationship evaluation initialized enabled=true.")
        interpersonal_shadow_service: ResonanceInterpersonalShadowService | None = None
        interpersonal_mutation_service: ResonanceInterpersonalMutationService | None = None
        if settings.persona.resonance_interpersonal_shadow.enabled:
            interpersonal_shadow_service = ResonanceInterpersonalShadowService(
                candidate_detector=InterpersonalCandidateDetector(settings.trigger.names),
                evaluator=ResonanceInterpersonalEventEvaluator(
                    summary_provider_executor
                ),
            )
            interpersonal_application_service: ResonancePolicyApplicationService | None = None
            if settings.persona.resonance_interpersonal_mutation.enabled:
                if resonance_repository is None:
                    raise RuntimeError(
                        "Enabled interpersonal mutation requires resonance persistence."
                    )
                interpersonal_application_service = ResonancePolicyApplicationService(
                    creator_user_id=str(settings.persona.creator_user_id),
                    default_human_resonance=settings.persona.default_human_resonance,
                    settings=settings.persona.resonance_policy,
                    policy_engine=self._resonance_policy_engine,
                    repository=resonance_repository,
                )
            interpersonal_mutation_service = ResonanceInterpersonalMutationService(
                settings=settings.persona.resonance_interpersonal_mutation,
                application_service=interpersonal_application_service,
            )
            logger.info(
                "Persona interpersonal shadow initialized enabled=true mutation_enabled=%s "
                "trigger_alias_count=%d.",
                "true"
                if settings.persona.resonance_interpersonal_mutation.enabled
                else "false",
                len(settings.trigger.names),
            )
        chat_service = ChatService(
            provider_router,
            prompt_builder,
            context_manager,
            prompt_budget_manager,
            summary_coordinator,
            context_key_factory,
            final_prompt_conversation_formatter,
            ambient_context_formatter=ambient_context_formatter,
            rate_limiter=rate_limiter,
            provider_concurrency_limiter=provider_concurrency_limiter,
            usage_accounting=usage_accounting,
            owner_bypass_policy=owner_bypass_policy,
            provider_circuit_breaker=provider_circuit_breaker,
            lifecycle=self._lifecycle,
            health_registry=health_registry,
            context_persistence=context_persistence,
            search_orchestrator=search_orchestrator,
            text_research_coordinator=text_research_coordinator,
            lyrics_youtube_fallback=lyrics_youtube_fallback,
            image_research_backend=image_research_backend,
            provider_reserved_output_tokens={
                # Conservative daily-quota holds are intentionally independent
                # from each provider's maximum generation setting.
                "deepseek": 1200,
                "qwen_text": qwen_text_provider.max_output_tokens,
                "qwen_character": settings.providers.qwen_character.max_output_tokens,
                "qwen_vision": 640,
                "openai_gpt": 1200,
            },
            trusted_runtime_context_resolver=(
                TrustedRuntimeContextResolver(
                    persona=settings.persona,
                    admin=settings.admin,
                    resonance_repository=resonance_repository,
                    runtime_timezone=settings.runtime.timezone,
                )
                if settings.persona.enabled
                else None
            ),
            prompt_identity_presenter=prompt_identity_presenter,
            resonance_signal_pipeline=resonance_signal_pipeline,
            resonance_relationship_evaluation_service=relationship_evaluation_service,
            resonance_interpersonal_shadow_service=interpersonal_shadow_service,
            resonance_interpersonal_mutation_service=interpersonal_mutation_service,
            safety_decision_provider=AllowAllSafetyDecisionProvider(),
            safety_classifier_shadow_observer=safety_classifier_shadow_observer,
            maintenance_guard=self.maintenance_guard,
            chat_runtime_mode_service=chat_runtime_mode_service,
        )
        self.chat_handler = ChatHandler(chat_service, maintenance_guard=self.maintenance_guard)
        self.search_handler = SearchHandler(
            chat_service, ImageAttachmentService(settings.images), self.maintenance_guard
        )
        self.gpt_premium_enabled = settings.providers.openai_gpt.enabled
        if self.gpt_premium_enabled:
            self.gpt_handler = GPTHandler(
                chat_service,
                ImageAttachmentService(settings.images),
                settings.gpt_premium,
                self.maintenance_guard,
            )
        self.message_chat_handler = MessageChatHandler(
            chat_service,
            MessageTrigger(
                settings.trigger.names,
                settings.trigger.mode,
                case_sensitive=settings.trigger.case_sensitive,
            ),
            bot_user_id=self.user.id,
            allow_reply_to_bot=settings.trigger.allow_reply_to_bot,
            ambient_context_loader=AmbientContextLoader(
                settings.trigger.ambient_message_count
            ),
            image_attachment_service=ImageAttachmentService(settings.images),
            response_sender=DiscordResponseSender(health_registry),
            image_research_trace_repository=image_trace_repository,
            text_search_trace_repository=text_search_trace_repository,
            maintenance_guard=self.maintenance_guard,
        )
        self.allow_slash_ask_in_admin = settings.trigger.allow_slash_ask_in_admin
        self.admin_guard = AdminCommandGuard(AdminAccessControl(settings.admin))
        self.admin_chat_mode_handler = AdminChatModeHandler(
            chat_runtime_mode_service,
            creator_user_id=settings.persona.creator_user_id,
        )
        if resonance_repository is not None:
            self.admin_resonance_handler = AdminResonanceHandler(
                ResonanceAdminService(
                    persona=settings.persona,
                    repository=resonance_repository,
                )
            )
            self.public_resonance_handler = PublicResonanceHandler(
                ResonancePublicService(
                    persona=settings.persona,
                    repository=resonance_repository,
                )
            )
        if resonance_freeze_service is not None:
            self.admin_resonance_freeze_handler = AdminResonanceFreezeHandler(
                resonance_freeze_service,
                creator_user_id=settings.persona.creator_user_id,
            )
        self.admin_context_handler = AdminContextHandler(
            context_manager,
            context_key_factory,
            token_estimator,
            context_persistence,
        )
        self.admin_context_export_handler = AdminContextExportHandler(
            self.admin_context_handler,
            ContextExportService(
                AdminContextInspectionService(
                    context_manager,
                    token_estimator,
                    context_persistence,
                )
            ),
        )
        self.admin_context_mutation_handler = AdminContextMutationHandler(
            self.admin_context_handler,
            ContextMutationService(context_manager, context_persistence),
            ContextMutationConfirmationStore(),
        )
        self.admin_usage_handler = AdminUsageHandler(
            usage_query_service,
            settings.usage.rate_limits,
            cost_limits_enabled=settings.usage.cost_limits.enabled,
            retention_days=settings.usage.retention_days,
            daily_limits=settings.usage.daily_limits,
        )
        self.admin_memory_handler = AdminMemoryHandler(context_persistence)
        self.admin_maintenance_handler = AdminMaintenanceHandler(
            maintenance_service,
            creator_user_id=settings.persona.creator_user_id,
            update_interlock=self.update_maintenance_interlock,
        )
        self.admin_gpt_handler = AdminGPTHandler(
            settings.providers.openai_gpt, settings.gpt_premium
        )
        self.admin_search_handler = AdminSearchHandler(settings.search)
        self.admin_image_trace_handler = AdminImageTraceHandler(
            image_trace_repository,
            owner_lookup_enabled=(
                image_research_settings is not None
                and image_research_settings.diagnostic_trace.owner_lookup_enabled
            ),
        )
        self.admin_text_search_trace_handler = AdminTextSearchTraceHandler(
            text_search_trace_repository,
            owner_lookup_enabled=settings.search.diagnostic_trace.owner_lookup_enabled,
        )
        await self.tree.sync()
        self.admin_observability_handler = AdminObservabilityHandler(
            health_registry,
            self._lifecycle,
            usage_repository,
            VersionInfoService(),
            config_schema_version=settings.config_schema_version,
            text_model=primary_text_provider.model_name,
            vision_model=qwen_vision_provider.model_name,
        )
        if await self._lifecycle.state() is ApplicationState.STARTING:
            await self._lifecycle.mark_ready()
        logger.info(
            "Application startup completed state=ready text_model=%s vision_model=%s.",
            primary_text_provider.model_name,
            qwen_vision_provider.model_name,
        )
        logger.info(
            "Vision model configuration configured_vision_model=%s effective_vision_model=%s.",
            settings.providers.qwen_vision.model,
            qwen_vision_provider.model_name,
        )

    async def close(self) -> None:
        """Drain work then close each resource once, even when one close step fails."""
        async with self._shutdown_lock:
            if self._shutdown_complete:
                return
            self._shutdown_complete = True
            await self._lifecycle.begin_draining()
            logger.info("Application shutdown phase=draining.")
            drained = await self._lifecycle.wait_for_active_requests(
                self._shutdown_grace_seconds
            )
            if not drained:
                cancelled = await self._lifecycle.cancel_active_requests()
                logger.warning(
                    "Application shutdown grace timeout active_requests_cancelled=%d.",
                    cancelled,
                )
            for provider in self._closeable_providers:
                close = getattr(provider, "aclose", None)
                if not callable(close):
                    close = getattr(provider, "close", None)
                if callable(close):
                    try:
                        close_result = close()
                        if inspect.isawaitable(close_result):
                            await close_result
                    except Exception as error:
                        logger.warning(
                            "Shutdown close step failed component=%s error_type=%s.",
                            type(provider).__name__,
                            type(error).__name__,
                        )
            try:
                await super().close()
            except Exception as error:
                logger.warning(
                    "Shutdown close step failed component=discord error_type=%s.",
                    type(error).__name__,
                )
            finally:
                await self._lifecycle.mark_stopped()
                logger.info("Application shutdown completed state=stopped.")

    async def _close_for_graceful_restart(self) -> None:
        """Close the child with the launcher-reserved restart exit code."""
        self.process_exit_code = 75
        await self.close()

    async def on_ready(self) -> None:
        if self.boot_confirmation_service is not None:
            try:
                await self.boot_confirmation_service.confirm_ready()
            except Exception as error:
                self.process_exit_code = 1
                logger.error("Boot confirmation failed error_type=%s.", type(error).__name__)
                await self.close()
                return
        if self.user is not None:
            if self._health_registry is not None:
                await self._health_registry.mark_discord_ready(
                    latency_ms=round(self.latency * 1000)
                )
            logger.info(
                "Discord client ready bot_user_name=%s bot_user_id=%s latency_ms=%d.",
                str(self.user),
                self.user.id,
                round(self.latency * 1000),
            )

    async def on_connect(self) -> None:
        if self._health_registry is not None:
            await self._health_registry.mark_discord_connected(
                latency_ms=round(self.latency * 1000)
            )
        logger.info("Discord gateway connected.")

    async def on_disconnect(self) -> None:
        if self._health_registry is not None:
            await self._health_registry.mark_discord_disconnected()
        logger.warning("Discord client disconnected.")

    async def on_message(self, message: discord.Message) -> None:
        """Route natural messages once; the handler prevents bot and webhook loops."""
        handler = self.message_chat_handler
        if handler is not None:
            await dispatch_natural_message_safely(handler, message)


bot = DiscordBot()


ami_debug_group = app_commands.Group(
    name="ami-debug",
    description="Owner-only short-lived diagnostic lookups.",
)
image_trace_group = app_commands.Group(
    name="image-trace",
    description="Inspect expiring image-research diagnostic traces.",
    parent=ami_debug_group,
)
text_search_trace_group = app_commands.Group(
    name="search-trace",
    description="Inspect expiring text-search diagnostic traces.",
    parent=ami_debug_group,
)
usage_group = app_commands.Group(
    name="usage",
    description="Owner-only usage and provider reports.",
)


async def _authorized_image_trace_handler(
    interaction: discord.Interaction, command_name: str
) -> AdminImageTraceHandler | None:
    guard = bot.admin_guard
    handler = bot.admin_image_trace_handler
    if guard is None or handler is None or not handler.available:
        await send_ephemeral(interaction, "圖片研究診斷暫存目前未啟用。")
        return None
    if not await guard.authorize(interaction, command_name):
        return None
    return handler


async def _authorized_text_search_trace_handler(
    interaction: discord.Interaction, command_name: str
) -> AdminTextSearchTraceHandler | None:
    guard = bot.admin_guard
    handler = bot.admin_text_search_trace_handler
    if guard is None or handler is None or not handler.available:
        await send_ephemeral(interaction, "文字搜尋診斷暫存目前未啟用。")
        return None
    if not await guard.authorize(interaction, command_name):
        return None
    return handler


async def _authorized_resonance_handler(
    interaction: discord.Interaction, command_name: str
) -> AdminResonanceHandler | None:
    """Apply both existing owner/channel and Creator-only guards before service use."""
    guard = bot.admin_guard
    handler = bot.admin_resonance_handler
    if interaction.guild_id is None:
        await send_ephemeral(interaction, "這個指令只能在伺服器中使用。")
        return None
    if guard is None or handler is None:
        await send_ephemeral(interaction, "心智諧振管理目前無法使用。")
        return None
    if not await guard.authorize(interaction, command_name):
        return None
    if not handler.is_configured_creator(str(interaction.user.id)):
        logger.warning(
            "Resonance admin command denied command=%s reason=not_configured_creator.",
            command_name,
        )
        await send_ephemeral(interaction, "你沒有使用此管理指令的權限。")
        return None
    return handler


async def _authorized_resonance_freeze_handler(
    interaction: discord.Interaction, command_name: str
) -> AdminResonanceFreezeHandler | None:
    """Apply the existing resonance owner/channel and Creator-only guards."""
    guard = bot.admin_guard
    handler = bot.admin_resonance_freeze_handler
    if interaction.guild_id is None:
        await send_ephemeral(interaction, "這個指令只能在伺服器中使用。")
        return None
    if guard is None or handler is None:
        await send_ephemeral(interaction, "自動諧振寫入 freeze 控制目前無法使用。")
        return None
    if not await guard.authorize(interaction, command_name):
        return None
    if not handler.is_configured_creator(str(interaction.user.id)):
        logger.warning(
            "Resonance freeze command denied command=%s reason=not_configured_creator.",
            command_name,
        )
        await send_ephemeral(interaction, "你沒有使用此管理指令的權限。")
        return None
    return handler


async def _authorized_chat_mode_handler(
    interaction: discord.Interaction, command_name: str
) -> AdminChatModeHandler | None:
    """Apply the existing owner/channel and Creator-only mode-control guards."""
    guard = bot.admin_guard
    handler = bot.admin_chat_mode_handler
    if interaction.guild_id is None:
        await send_ephemeral(interaction, "這個指令只能在伺服器中使用。")
        return None
    if guard is None or handler is None:
        await send_ephemeral(interaction, "聊天模式控制目前無法使用。")
        return None
    if not await guard.authorize(interaction, command_name):
        return None
    if not handler.is_configured_creator(str(interaction.user.id)):
        logger.warning(
            "Chat mode command denied command=%s reason=not_configured_creator.",
            command_name,
        )
        await send_ephemeral(interaction, "你沒有使用此管理指令的權限。")
        return None
    return handler


async def _authorized_maintenance_handler(
    interaction: discord.Interaction, command_name: str
) -> AdminMaintenanceHandler | None:
    guard = bot.admin_guard
    handler = bot.admin_maintenance_handler
    if guard is None or handler is None:
        await send_ephemeral(interaction, "維護控制目前無法使用。")
        return None
    if not handler.is_configured_creator(str(interaction.user.id)):
        logger.warning(
            "Maintenance admin command denied command=%s reason=not_configured_creator.",
            command_name,
        )
        await send_ephemeral(interaction, "只有設定中的創作者可以使用此指令。")
        return None
    if not await guard.authorize_admin_channel(interaction, command_name):
        return None
    return handler


async def _authorized_update_handler(
    interaction: discord.Interaction, command_name: str, *, require_maintenance: bool
) -> AdminUpdateHandler | None:
    guard = bot.admin_guard
    handler = bot.admin_update_handler
    if guard is None or handler is None:
        await send_ephemeral(interaction, "更新功能目前無法使用。")
        return None
    if not handler.is_configured_creator(str(interaction.user.id)):
        logger.warning("Update admin command denied command=%s reason=not_configured_creator.", command_name)
        await send_ephemeral(interaction, "只有設定的 Creator 可以使用此指令。")
        return None
    if not await guard.authorize_admin_channel(interaction, command_name):
        return None
    if require_maintenance:
        try:
            handler.ensure_maintenance_active()
        except MaintenanceModeRequiredError:
            await send_ephemeral(interaction, "請先啟用維護模式，再上傳或丟棄更新包。")
            return None
        except Exception as error:
            logger.warning(
                "Update maintenance check failed error_type=%s.",
                type(error).__name__,
            )
            await send_ephemeral(interaction, "更新功能目前無法使用。")
            return None
    return handler


def _format_maintenance_status(state) -> str:
    changed = state.changed_at_utc.isoformat() if state.changed_at_utc else "無"
    actor = "CREATOR" if state.changed_by_user_id is not None else "無"
    return (
        f"維護模式：{'開啟' if state.active else '關閉'}\n"
        f"Revision：{state.revision}\n"
        f"變更時間：{changed}\n"
        f"變更者：{actor}\n"
        f"已持久化：{'是' if state.revision > 0 else '否'}"
    )


def _format_maintenance_transition(result) -> str:
    messages = {
        MaintenanceTransitionStatus.ENABLED: "維護模式已啟用。",
        MaintenanceTransitionStatus.DISABLED: "維護模式已解除。",
        MaintenanceTransitionStatus.ALREADY_ENABLED: "維護模式原本已啟用，沒有變更。",
        MaintenanceTransitionStatus.ALREADY_DISABLED: "維護模式原本未啟用，沒有變更。",
    }
    return f"{messages[result.status]}\n\n{_format_maintenance_status(result.state)}"


def _format_resonance_freeze_status(state) -> str:
    changed = state.changed_at_utc.isoformat() if state.changed_at_utc else "無"
    actor = "CREATOR" if state.changed_by_user_id is not None else "無"
    return (
        f"自動諧振寫入 freeze：{'開啟' if state.resonance_frozen else '關閉'}\n"
        f"Revision：{state.revision}\n"
        f"變更時間：{changed}\n"
        f"變更者：{actor}\n"
        f"已持久化：{'是' if state.revision > 0 else '否'}"
    )


def _format_resonance_freeze_transition(result) -> str:
    messages = {
        ResonanceFreezeTransitionStatus.FROZEN: "自動諧振寫入 freeze 已啟用。",
        ResonanceFreezeTransitionStatus.UNFROZEN: "自動諧振寫入 freeze 已解除。",
        ResonanceFreezeTransitionStatus.ALREADY_FROZEN: "自動諧振寫入原本已 freeze，沒有變更。",
        ResonanceFreezeTransitionStatus.ALREADY_UNFROZEN: "自動諧振寫入原本未 freeze，沒有變更。",
    }
    return f"{messages[result.status]}\n\n{_format_resonance_freeze_status(result.state)}"


def _format_chat_mode_status(resolution) -> str:
    """Render only safe mode state, effective routing, and availability metadata."""
    state = resolution.state
    requested = (
        resolution.requested_mode.value
        if resolution.requested_mode is not None
        else "INVALID"
    )
    revision = state.revision if state is not None else "unknown"
    changed_at = state.changed_at_utc.isoformat() if state and state.changed_at_utc else "無"
    actor = "CREATOR" if state and state.changed_by_user_id is not None else "無"
    return (
        f"Requested mode：{requested}\n"
        f"Effective mode：{resolution.effective_mode.value}\n"
        f"Character provider available：{'是' if resolution.character_provider_available else '否'}\n"
        f"Revision：{revision}\n"
        f"變更時間：{changed_at}\n"
        f"變更者：{actor}\n"
        f"Persisted state healthy：{'是' if resolution.persisted_state_healthy else '否'}\n"
        f"Degraded fallback：{'是' if resolution.degraded_reason is not None else '否'}\n"
        f"Degraded reason：{resolution.degraded_reason.value if resolution.degraded_reason else 'none'}"
    )


def _format_chat_mode_transition(result, resolution) -> str:
    action = "聊天模式已更新。" if result.changed else "聊天模式已是指定狀態，沒有變更。"
    return f"{action}\n\n{_format_chat_mode_status(resolution)}"


@ami_debug_group.command(name="maintenance-on", description="啟用僅限創作者的維護模式。")
async def maintenance_on(interaction: discord.Interaction) -> None:
    handler = await _authorized_maintenance_handler(interaction, "ami_debug_maintenance_on")
    if handler is None:
        return
    try:
        result = handler.enable(str(interaction.user.id))
    except Exception as error:
        logger.warning(
            "Maintenance enable failed error_type=%s.", type(error).__name__
        )
        await send_ephemeral(interaction, "維護狀態更新失敗，未套用變更。")
        return
    await send_ephemeral(interaction, _format_maintenance_transition(result))


@ami_debug_group.command(name="maintenance-off", description="解除僅限創作者的維護模式。")
async def maintenance_off(interaction: discord.Interaction) -> None:
    handler = await _authorized_maintenance_handler(interaction, "ami_debug_maintenance_off")
    if handler is None:
        return
    try:
        result = await handler.disable_maintenance(str(interaction.user.id))
    except Exception as error:
        logger.warning(
            "Maintenance disable failed error_type=%s.", type(error).__name__
        )
        await send_ephemeral(interaction, "維護狀態更新失敗，未套用變更。")
        return
    await send_ephemeral(interaction, _format_maintenance_transition(result))


@ami_debug_group.command(name="maintenance-status", description="查看維護模式狀態。")
async def maintenance_status(interaction: discord.Interaction) -> None:
    handler = await _authorized_maintenance_handler(interaction, "ami_debug_maintenance_status")
    if handler is None:
        return
    try:
        state = handler.status(str(interaction.user.id))
    except Exception as error:
        logger.warning(
            "Maintenance status failed error_type=%s.", type(error).__name__
        )
        await send_ephemeral(interaction, "維護控制目前無法使用。")
        return
    await send_ephemeral(interaction, _format_maintenance_status(state))


@ami_debug_group.command(
    name="resonance-freeze-on",
    description="停止所有 automatic resonance mutation。",
)
async def resonance_freeze_on(interaction: discord.Interaction) -> None:
    handler = await _authorized_resonance_freeze_handler(
        interaction, "ami_debug_resonance_freeze_on"
    )
    if handler is None:
        return
    try:
        result = handler.freeze(str(interaction.user.id))
    except Exception as error:
        logger.warning("Resonance freeze enable failed error_type=%s.", type(error).__name__)
        await send_ephemeral(interaction, "自動諧振寫入 freeze 更新失敗，未套用變更。")
        return
    await send_ephemeral(interaction, _format_resonance_freeze_transition(result))


@ami_debug_group.command(
    name="resonance-freeze-off",
    description="恢復 automatic resonance mutation。",
)
async def resonance_freeze_off(interaction: discord.Interaction) -> None:
    handler = await _authorized_resonance_freeze_handler(
        interaction, "ami_debug_resonance_freeze_off"
    )
    if handler is None:
        return
    try:
        result = handler.unfreeze(str(interaction.user.id))
    except Exception as error:
        logger.warning("Resonance freeze disable failed error_type=%s.", type(error).__name__)
        await send_ephemeral(interaction, "自動諧振寫入 freeze 更新失敗，未套用變更。")
        return
    await send_ephemeral(interaction, _format_resonance_freeze_transition(result))


@ami_debug_group.command(
    name="resonance-freeze-status",
    description="查看 automatic resonance mutation freeze 狀態。",
)
async def resonance_freeze_status(interaction: discord.Interaction) -> None:
    handler = await _authorized_resonance_freeze_handler(
        interaction, "ami_debug_resonance_freeze_status"
    )
    if handler is None:
        return
    try:
        state = handler.status(str(interaction.user.id))
    except Exception as error:
        logger.warning("Resonance freeze status failed error_type=%s.", type(error).__name__)
        await send_ephemeral(interaction, "自動諧振寫入 freeze 控制目前無法使用。")
        return
    await send_ephemeral(interaction, _format_resonance_freeze_status(state))


@ami_debug_group.command(
    name="chat-mode-assistant",
    description="將全域一般文字聊天切換為 Assistant emergency fallback。",
)
async def chat_mode_assistant(interaction: discord.Interaction) -> None:
    handler = await _authorized_chat_mode_handler(
        interaction, "ami_debug_chat_mode_assistant"
    )
    if handler is None:
        return
    try:
        result = handler.set_assistant(str(interaction.user.id))
        resolution = handler.status(str(interaction.user.id))
    except Exception as error:
        logger.warning("Chat mode Assistant update failed error_type=%s.", type(error).__name__)
        await send_ephemeral(interaction, "聊天模式更新失敗，未套用變更。")
        return
    await send_ephemeral(interaction, _format_chat_mode_transition(result, resolution))


@ami_debug_group.command(
    name="chat-mode-character",
    description="將全域一般文字聊天切換為 Character（需已構成 provider）。",
)
async def chat_mode_character(interaction: discord.Interaction) -> None:
    handler = await _authorized_chat_mode_handler(
        interaction, "ami_debug_chat_mode_character"
    )
    if handler is None:
        return
    try:
        result = handler.set_character(str(interaction.user.id))
        resolution = handler.status(str(interaction.user.id))
    except Exception as error:
        logger.warning("Chat mode Character update failed error_type=%s.", type(error).__name__)
        await send_ephemeral(interaction, "Character provider 目前不可用，聊天模式未變更。")
        return
    await send_ephemeral(interaction, _format_chat_mode_transition(result, resolution))


@ami_debug_group.command(
    name="chat-mode-status",
    description="查看全域聊天模式與 Character fallback 狀態。",
)
async def chat_mode_status(interaction: discord.Interaction) -> None:
    handler = await _authorized_chat_mode_handler(
        interaction, "ami_debug_chat_mode_status"
    )
    if handler is None:
        return
    try:
        resolution = handler.status(str(interaction.user.id))
    except Exception as error:
        logger.warning("Chat mode status failed error_type=%s.", type(error).__name__)
        await send_ephemeral(interaction, "聊天模式控制目前無法讀取。")
        return
    await send_ephemeral(interaction, _format_chat_mode_status(resolution))


@ami_debug_group.command(name="update-upload", description="上傳並驗證候選更新包。")
@app_commands.describe(package="候選更新 ZIP 檔案。")
async def update_upload(interaction: discord.Interaction, package: discord.Attachment) -> None:
    handler = await _authorized_update_handler(
        interaction, "ami_debug_update_upload", require_maintenance=True
    )
    if handler is None:
        return
    filename = getattr(package, "filename", "")
    size = getattr(package, "size", None)
    if not isinstance(filename, str) or not filename.casefold().endswith(".zip"):
        await send_ephemeral(interaction, "更新包必須是 ZIP 檔案。")
        return
    if type(size) is not int or size < 0 or size > handler.max_archive_bytes:
        await send_ephemeral(interaction, "更新包超過允許大小。")
        return
    await interaction.response.defer(ephemeral=True)
    try:
        result = await handler.upload(
            str(interaction.user.id), package, staged_at_utc=datetime.now(timezone.utc)
        )
        await interaction.followup.send(format_update_result(result), ephemeral=True)
    except UpdateAlreadyReadyError:
        await interaction.followup.send("已有等待套用的更新包，請先套用或丟棄。", ephemeral=True)
    except UpdateOperationInProgressError:
        await interaction.followup.send("更新作業正在驗證中。", ephemeral=True)
    except UpdateError as error:
        await interaction.followup.send(f"更新包驗證失敗，正式程式未變更。\n錯誤代碼：{error.code.value}", ephemeral=True)
    except Exception as error:
        logger.warning("Update upload failed error_type=%s.", type(error).__name__)
        await interaction.followup.send("更新包驗證失敗，正式程式未變更。", ephemeral=True)


@ami_debug_group.command(name="update-status", description="查看候選更新包狀態。")
async def update_status(interaction: discord.Interaction) -> None:
    handler = await _authorized_update_handler(
        interaction, "ami_debug_update_status", require_maintenance=False
    )
    if handler is None:
        return
    try:
        stage_status = handler.status(str(interaction.user.id))
        diagnostic_status = handler.diagnostic_status(str(interaction.user.id), stage_status)
        application_status = handler.application_status(str(interaction.user.id))
        await send_ephemeral(
            interaction,
            format_update_status_with_diagnostic(stage_status, diagnostic_status)
            + "\n\n"
            + format_update_application_status(application_status),
        )
    except Exception as error:
        logger.warning("Update status failed error_type=%s.", type(error).__name__)
        await send_ephemeral(interaction, "更新狀態目前無法讀取。")


@ami_debug_group.command(name="update-diagnostics", description="查看失敗更新的 Creator 診斷附件。")
async def update_diagnostics(interaction: discord.Interaction) -> None:
    handler = await _authorized_update_handler(
        interaction, "ami_debug_update_diagnostics", require_maintenance=False
    )
    if handler is None:
        return
    try:
        result = handler.diagnostics(str(interaction.user.id))
        if result.attachment_bytes is None or result.attachment_filename is None:
            await send_ephemeral(interaction, result.message)
            return
        await interaction.response.send_message(
            result.message,
            ephemeral=True,
            allowed_mentions=discord.AllowedMentions.none(),
            file=discord.File(BytesIO(result.attachment_bytes), filename=result.attachment_filename),
        )
    except Exception as error:
        logger.warning("Update diagnostics failed error_type=%s.", type(error).__name__)
        await send_ephemeral(interaction, "更新診斷目前無法讀取。")


@ami_debug_group.command(name="update-discard", description="丟棄候選更新包。")
async def update_discard(interaction: discord.Interaction) -> None:
    handler = await _authorized_update_handler(
        interaction, "ami_debug_update_discard", require_maintenance=True
    )
    if handler is None:
        return
    try:
        result = await handler.discard(str(interaction.user.id))
        await send_ephemeral(
            interaction,
            "候選更新包已丟棄，正式程式未變更。" if result.discarded else "目前沒有可丟棄的候選更新包。",
        )
    except UpdateOperationInProgressError:
        await send_ephemeral(interaction, "更新作業正在驗證中。")
    except Exception as error:
        logger.warning("Update discard failed error_type=%s.", type(error).__name__)
        await send_ephemeral(interaction, "候選更新包無法丟棄。")


@ami_debug_group.command(name="update-apply", description="套用已驗證的候選更新。")
async def update_apply(interaction: discord.Interaction) -> None:
    handler = await _authorized_update_handler(
        interaction, "ami_debug_update_apply", require_maintenance=True
    )
    if handler is None:
        return
    await interaction.response.defer(ephemeral=True)
    try:
        result = await handler.apply(
            str(interaction.user.id), applied_at_utc=datetime.now(timezone.utc)
        )
        await interaction.followup.send(format_update_application_status(result.journal), ephemeral=True)
        if bot.restart_coordinator is not None:
            await bot.restart_coordinator.request_restart(
                reason=LauncherRestartReason.UPDATE_APPLIED
            )
    except UpdateOperationInProgressError:
        await interaction.followup.send("更新作業正在進行中。", ephemeral=True)
    except UpdateError as error:
        code = getattr(error, "application_code", error.code)
        inspection = None
        try:
            inspection = handler.application_status(str(interaction.user.id))
        except Exception as inspection_error:
            logger.warning(
                "Update application status inspection failed error_type=%s.",
                type(inspection_error).__name__,
            )
        durable_status = getattr(getattr(inspection, "journal", inspection), "status", None)
        if (
            code is UpdateApplicationFailureCode.JOURNAL_WRITE_FAILED
            and durable_status is UpdateApplicationStatus.PROMOTING_BACKUP
        ):
            message = (
                "更新檔案已完成套用，但更新狀態尚未完成持久化。\n\n"
                "請保持維護模式。\n"
                "重新啟動後系統會嘗試完成更新狀態恢復。"
            )
        elif code is UpdateApplicationFailureCode.ROLLBACK_FAILED:
            message = "更新套用失敗，且回復未完整完成。"
        elif code is UpdateApplicationFailureCode.LIVE_PROJECT_DRIFT:
            message = "更新套用前偵測到正式程式已變更。"
        else:
            message = "更新套用失敗，正式程式已恢復。"
        await interaction.followup.send(message, ephemeral=True)
    except Exception as error:
        logger.warning("Update apply failed error_type=%s.", type(error).__name__)
        await interaction.followup.send("更新套用失敗。", ephemeral=True)


@ami_debug_group.command(name="update-rollback", description="回復上一個已套用的版本。")
async def update_rollback(interaction: discord.Interaction) -> None:
    handler = await _authorized_update_handler(
        interaction, "ami_debug_update_rollback", require_maintenance=True
    )
    if handler is None:
        return
    await interaction.response.defer(ephemeral=True)
    try:
        result = await handler.rollback(
            str(interaction.user.id), rolled_back_at_utc=datetime.now(timezone.utc)
        )
        await interaction.followup.send(format_update_application_status(result.journal), ephemeral=True)
        if bot.restart_coordinator is not None:
            await bot.restart_coordinator.request_restart(
                reason=LauncherRestartReason.UPDATE_ROLLED_BACK
            )
    except UpdateOperationInProgressError:
        await interaction.followup.send("更新作業正在進行中。", ephemeral=True)
    except UpdateError as error:
        await interaction.followup.send("更新回復失敗。", ephemeral=True)
    except Exception as error:
        logger.warning("Update rollback failed error_type=%s.", type(error).__name__)
        await interaction.followup.send("更新回復失敗。", ephemeral=True)


@ami_debug_group.command(name="update-finalize", description="確認人工驗收通過並退休回復窗口。")
async def update_finalize(interaction: discord.Interaction) -> None:
    handler = await _authorized_update_handler(
        interaction, "ami_debug_update_finalize", require_maintenance=True
    )
    if handler is None:
        return
    await interaction.response.defer(ephemeral=True)
    try:
        result = await handler.finalize(
            str(interaction.user.id), finalized_at_utc=datetime.now(timezone.utc)
        )
        cleanup = (
            "候選與備份清理完成。"
            if result.candidate_cleanup_succeeded and result.backup_cleanup_succeeded
            else "回復授權已退休；殘留檔案將保持非授權並由後續安全清理處理。"
        )
        await interaction.followup.send(
            format_update_application_status(result.journal) + "\n" + cleanup,
            ephemeral=True,
        )
    except UpdateOperationInProgressError:
        await interaction.followup.send("更新操作正在進行中。", ephemeral=True)
    except UpdateError:
        await interaction.followup.send("更新確認失敗。", ephemeral=True)
    except Exception as error:
        logger.warning("Update finalize failed error_type=%s.", type(error).__name__)
        await interaction.followup.send("更新確認失敗。", ephemeral=True)


def _format_resonance_show(inspection, *, target_mention: str) -> str:
    if inspection.identity_type.value == "CREATOR":
        return (
            f"Target: {target_mention}\n"
            "Identity: CREATOR\n"
            "Resonance: 100\n"
            "Tier: ORIGIN\n"
            "Mutable: No\n"
            "Stored Profile: No"
        )
    cadence = (
        "Relationship Evaluation: NOT_EVALUATED"
        if inspection.last_relationship_evaluated_at_utc is None
        else (
            "Last Relationship Evaluation UTC: "
            f"{inspection.last_relationship_evaluated_at_utc.isoformat()}\n"
            "Last Relationship Exchange ID: "
            f"{inspection.last_relationship_evaluated_exchange_id}"
        )
    )
    latest_event = inspection.most_recent_policy_event
    event_summary = (
        "Latest Policy Event: NONE"
        if latest_event is None
        else (
            "Latest Policy Event: "
            f"{latest_event.operation} / {latest_event.reason_code} / "
            f"Revision {latest_event.revision} / {latest_event.created_at_utc.isoformat()}"
        )
    )
    if not inspection.stored:
        return (
            f"Target: {target_mention}\n"
            "Identity: HUMAN\n"
            "Stored: No\n"
            f"Effective Resonance: {inspection.resonance_value}\n"
            f"Tier: {inspection.resonance_tier.value}\n"
            "Expected Revision for first set: 0\n"
            f"{cadence}\n"
            f"{event_summary}"
        )
    return (
        f"Target: {target_mention}\n"
        "Identity: HUMAN\n"
        "Stored: Yes\n"
        f"Resonance: {inspection.resonance_value}\n"
        f"Tier: {inspection.resonance_tier.value}\n"
        f"Revision: {inspection.revision}\n"
        f"Created UTC: {inspection.created_at_utc.isoformat()}\n"
        f"Updated UTC: {inspection.updated_at_utc.isoformat()}\n"
        f"{cadence}\n"
        f"{event_summary}"
    )


_PUBLIC_RESONANCE_TIER_DESCRIPTIONS = {
    "COLLAPSE": "頻率仍在崩塌邊緣，尚未形成可保存的回響。",
    "IRON_GRAY": "頻率冷而微弱，仍保持可被辨認的邊界。",
    "OBSERVATION": "你的頻率仍在觀測中，維持穩定的基準。",
    "EMBER": "你的頻率已越過薄霧，形成可以被保存的穩定火光。",
    "DAWN": "你的頻率接近黎明，輪廓開始清晰而穩定。",
    "FULL_RESONANCE": "你的頻率已形成完整共鳴，保持清晰而穩定。",
    "ORIGIN": "起源諧振保持不變。",
}


def _format_public_resonance(inspection) -> str:
    """Render only the public self-query fields; never expose persistence metadata."""
    tier = inspection.resonance_tier.value
    description = _PUBLIC_RESONANCE_TIER_DESCRIPTIONS[tier]
    value = (
        "心智諧振值：100"
        if inspection.identity_type.value == "CREATOR"
        else f"心智諧振值：{inspection.resonance_value} / 80"
    )
    return f"{value}\n階級：{tier}\n狀態：{description}"


def _format_resonance_set(result, *, target_mention: str) -> str:
    previous = (
        f"{result.previous_value} / {result.previous_tier.value}"
        if result.previous_value is not None and result.previous_tier is not None
        else "NONE"
    )
    return (
        f"Target: {target_mention}\n"
        f"Previous: {previous}\n"
        f"New: {result.new_value} / {result.new_tier.value}\n"
        f"Revision: {result.revision}\n"
        f"Reason Code: {result.reason_code.value}\n"
        f"Event ID: {result.event_id}\n"
        f"Updated UTC: {result.updated_at_utc.isoformat()}"
    )


def _format_resonance_history(history, *, target_mention: str) -> str:
    if history.immutable_identity:
        return f"Target: {target_mention}\nimmutable creator identity"
    if not history.entries:
        return f"Target: {target_mention}\n目前沒有可顯示的諧振 audit events。"
    return f"Target: {target_mention}\n\n" + "\n\n".join(
        (
            f"Revision: {entry.revision}\n"
            f"Operation: {entry.operation}\n"
            f"Previous → New: {entry.previous_value if entry.previous_value is not None else 'NONE'} → {entry.new_value}\n"
            f"Actor: {entry.actor}\n"
            f"Reason Code: {entry.reason_code}\n"
            f"Created UTC: {entry.created_at_utc.isoformat()}\n"
            f"Event ID: {entry.event_id}"
        )
        for entry in history.entries
    )


async def _resolve_resonance_admin_target_by_id(
    interaction: discord.Interaction,
    *,
    user_id: str,
    operation: str,
) -> discord.Member | None:
    """Resolve one canonical ID to a current guild member without repository access."""
    try:
        canonical_user_id = validate_discord_decimal_id(user_id, field_name="user_id")
    except (TypeError, ValueError):
        await send_ephemeral(interaction, "Discord User ID 格式無效。")
        return None
    guild = interaction.guild
    if guild is None:
        await send_ephemeral(interaction, "心智諧振管理只能在伺服器中使用。")
        return None
    numeric_user_id = int(canonical_user_id)
    member = guild.get_member(numeric_user_id)
    if member is not None:
        return member
    try:
        member = await guild.fetch_member(numeric_user_id)
    except discord.NotFound:
        logger.info(
            "Resonance admin target resolution operation=%s guild_id=%s "
            "target_user_id=%s outcome=not_found.",
            operation,
            interaction.guild_id,
            canonical_user_id,
        )
        await send_ephemeral(interaction, "找不到此伺服器成員。")
        return None
    except (discord.HTTPException, discord.ClientException, OSError) as error:
        logger.warning(
            "Resonance admin target resolution failed operation=%s guild_id=%s "
            "target_user_id=%s error_type=%s.",
            operation,
            interaction.guild_id,
            canonical_user_id,
            type(error).__name__,
        )
        await send_ephemeral(interaction, "目前無法確認此伺服器成員。")
        return None
    if member is None:
        await send_ephemeral(interaction, "找不到此伺服器成員。")
        return None
    return member


@ami_debug_group.command(name="resonance-show", description="Inspect one guild HUMAN resonance profile.")
@app_commands.describe(target="The guild member to inspect.")
async def resonance_show(interaction: discord.Interaction, target: discord.Member) -> None:
    handler = await _authorized_resonance_handler(interaction, "ami_debug_resonance_show")
    if handler is None:
        return
    try:
        inspection = await handler.show(
            actor_user_id=str(interaction.user.id),
            guild_id=str(interaction.guild_id) if interaction.guild_id is not None else None,
            target_user_id=str(target.id),
            target_is_bot=target.bot,
        )
    except (ResonanceAdminAuthorizationError, ResonanceAdminScopeError, ResonanceAdminTargetError):
        await send_ephemeral(interaction, "此目標無法進行諧振查詢。")
        return
    except Exception as error:
        logger.error(
            "Resonance admin command failed operation=show error_type=%s guild_id=%s target_user_id=%s.",
            type(error).__name__,
            interaction.guild_id,
            target.id,
        )
        await send_ephemeral(interaction, "諧振查詢目前無法完成。")
        return
    await send_ephemeral(
        interaction,
        _format_resonance_show(inspection, target_mention=target.mention),
    )


@ami_debug_group.command(
    name="resonance-show-id",
    description="Inspect one current guild member by Discord User ID.",
)
@app_commands.describe(user_id="The current guild member's canonical Discord User ID.")
async def resonance_show_id(interaction: discord.Interaction, user_id: str) -> None:
    handler = await _authorized_resonance_handler(interaction, "ami_debug_resonance_show_id")
    if handler is None:
        return
    target = await _resolve_resonance_admin_target_by_id(
        interaction,
        user_id=user_id,
        operation="show_id",
    )
    if target is None:
        return
    try:
        inspection = await handler.show(
            actor_user_id=str(interaction.user.id),
            guild_id=str(interaction.guild_id) if interaction.guild_id is not None else None,
            target_user_id=str(target.id),
            target_is_bot=target.bot,
        )
    except (ResonanceAdminAuthorizationError, ResonanceAdminScopeError, ResonanceAdminTargetError):
        await send_ephemeral(interaction, "無法讀取此伺服器成員的心智諧振。")
        return
    except Exception as error:
        logger.error(
            "Resonance admin command failed operation=show_id error_type=%s guild_id=%s target_user_id=%s.",
            type(error).__name__,
            interaction.guild_id,
            target.id,
        )
        await send_ephemeral(interaction, "心智諧振讀取目前無法完成。")
        return
    await send_ephemeral(
        interaction,
        _format_resonance_show(inspection, target_mention=target.mention),
    )


@ami_debug_group.command(name="resonance-set", description="Set one guild HUMAN resonance revision.")
@app_commands.describe(
    target="The guild member to update.",
    value="A HUMAN resonance value from 15 through 80.",
    expected_revision="The currently displayed revision, or 0 for a missing profile.",
    reason="The approved, content-free reason for this audit event.",
)
@app_commands.choices(
    reason=[
        app_commands.Choice(name="Creator review", value=ResonanceAdminReasonCode.CREATOR_REVIEW.value),
        app_commands.Choice(
            name="Relationship reassessment",
            value=ResonanceAdminReasonCode.RELATIONSHIP_REASSESSMENT.value,
        ),
        app_commands.Choice(name="Data correction", value=ResonanceAdminReasonCode.DATA_CORRECTION.value),
    ]
)
async def resonance_set(
    interaction: discord.Interaction,
    target: discord.Member,
    value: int,
    expected_revision: int,
    reason: app_commands.Choice[str],
) -> None:
    handler = await _authorized_resonance_handler(interaction, "ami_debug_resonance_set")
    if handler is None:
        return
    try:
        result = await handler.set(
            actor_user_id=str(interaction.user.id),
            guild_id=str(interaction.guild_id) if interaction.guild_id is not None else None,
            target_user_id=str(target.id),
            target_is_bot=target.bot,
            new_value=value,
            expected_revision=expected_revision,
            reason_code=reason.value,
        )
    except ResonanceRevisionConflictError as error:
        await send_ephemeral(
            interaction,
            "設定未完成：此資料已被更新。\n"
            f"Expected revision: {error.expected_revision}\n"
            f"Current revision: {error.actual_revision if error.actual_revision is not None else 'NONE'}\n"
            "請先使用 /ami-debug resonance-show 重新查看後再設定。",
        )
        return
    except ResonanceNoChangeError:
        await send_ephemeral(interaction, "設定未完成：指定值與目前資料相同，沒有建立新的 audit event。")
        return
    except ResonanceImmutableIdentityError:
        await send_ephemeral(interaction, "Creator 的諧振為固定值，無法修改。")
        return
    except (ResonanceAdminAuthorizationError, ResonanceAdminScopeError, ResonanceAdminTargetError, ValueError):
        await send_ephemeral(interaction, "此諧振設定請求無法執行。")
        return
    except Exception as error:
        logger.error(
            "Resonance admin command failed operation=set error_type=%s guild_id=%s target_user_id=%s expected_revision=%s.",
            type(error).__name__,
            interaction.guild_id,
            target.id,
            expected_revision,
        )
        await send_ephemeral(interaction, "諧振設定目前無法完成。")
        return
    await send_ephemeral(
        interaction,
        _format_resonance_set(result, target_mention=target.mention),
    )


@ami_debug_group.command(
    name="resonance-set-id",
    description="Set one current guild member resonance revision by Discord User ID.",
)
@app_commands.describe(
    user_id="The current guild member's canonical Discord User ID.",
    value="A HUMAN resonance value from 15 through 80.",
    expected_revision="The currently displayed revision, or 0 for a missing profile.",
    reason="The approved, content-free reason for this audit event.",
)
@app_commands.choices(
    reason=[
        app_commands.Choice(name="Creator review", value=ResonanceAdminReasonCode.CREATOR_REVIEW.value),
        app_commands.Choice(
            name="Relationship reassessment",
            value=ResonanceAdminReasonCode.RELATIONSHIP_REASSESSMENT.value,
        ),
        app_commands.Choice(name="Data correction", value=ResonanceAdminReasonCode.DATA_CORRECTION.value),
    ]
)
async def resonance_set_id(
    interaction: discord.Interaction,
    user_id: str,
    value: int,
    expected_revision: int,
    reason: app_commands.Choice[str],
) -> None:
    handler = await _authorized_resonance_handler(interaction, "ami_debug_resonance_set_id")
    if handler is None:
        return
    target = await _resolve_resonance_admin_target_by_id(
        interaction,
        user_id=user_id,
        operation="set_id",
    )
    if target is None:
        return
    try:
        result = await handler.set(
            actor_user_id=str(interaction.user.id),
            guild_id=str(interaction.guild_id) if interaction.guild_id is not None else None,
            target_user_id=str(target.id),
            target_is_bot=target.bot,
            new_value=value,
            expected_revision=expected_revision,
            reason_code=reason.value,
        )
    except ResonanceRevisionConflictError as error:
        await send_ephemeral(
            interaction,
            "設定前的資料已更新，請先重新查看後再設定。\n"
            f"Expected revision: {error.expected_revision}\n"
            f"Current revision: {error.actual_revision if error.actual_revision is not None else 'NONE'}\n"
            "請先使用 /ami-debug resonance-show 或 resonance-show-id 重新查看後再設定。",
        )
        return
    except ResonanceNoChangeError:
        await send_ephemeral(interaction, "設定值沒有變更，因此不會建立 audit event。")
        return
    except ResonanceImmutableIdentityError:
        await send_ephemeral(interaction, "Creator 的起源諧振不可修改。")
        return
    except (ResonanceAdminAuthorizationError, ResonanceAdminScopeError, ResonanceAdminTargetError, ValueError):
        await send_ephemeral(interaction, "無法設定此伺服器成員的心智諧振。")
        return
    except Exception as error:
        logger.error(
            "Resonance admin command failed operation=set_id error_type=%s guild_id=%s target_user_id=%s expected_revision=%s.",
            type(error).__name__,
            interaction.guild_id,
            target.id,
            expected_revision,
        )
        await send_ephemeral(interaction, "心智諧振設定目前無法完成。")
        return
    await send_ephemeral(
        interaction,
        _format_resonance_set(result, target_mention=target.mention),
    )


@ami_debug_group.command(name="resonance-history", description="Show bounded guild HUMAN resonance audit history.")
@app_commands.describe(target="The guild member to inspect.", limit="1 through 20; default is 10.")
async def resonance_history(
    interaction: discord.Interaction, target: discord.Member, limit: int = 10
) -> None:
    handler = await _authorized_resonance_handler(interaction, "ami_debug_resonance_history")
    if handler is None:
        return
    try:
        entries = await handler.history(
            actor_user_id=str(interaction.user.id),
            guild_id=str(interaction.guild_id) if interaction.guild_id is not None else None,
            target_user_id=str(target.id),
            target_is_bot=target.bot,
            limit=limit,
        )
    except (ResonanceAdminAuthorizationError, ResonanceAdminScopeError, ResonanceAdminTargetError, ValueError):
        await send_ephemeral(interaction, "此諧振 audit history 請求無法執行。")
        return
    except Exception as error:
        logger.error(
            "Resonance admin command failed operation=history error_type=%s guild_id=%s target_user_id=%s.",
            type(error).__name__,
            interaction.guild_id,
            target.id,
        )
        await send_ephemeral(interaction, "諧振 audit history 目前無法完成。")
        return
    await send_ephemeral(
        interaction,
        _truncate_discord_output(
            _format_resonance_history(entries, target_mention=target.mention)
        ),
    )


@ami_debug_group.command(
    name="resonance-history-id",
    description="Show bounded guild HUMAN audit history by Discord User ID.",
)
@app_commands.describe(
    user_id="The current guild member's canonical Discord User ID.",
    limit="1 through 20; default is 10.",
)
async def resonance_history_id(
    interaction: discord.Interaction, user_id: str, limit: int = 10
) -> None:
    handler = await _authorized_resonance_handler(interaction, "ami_debug_resonance_history_id")
    if handler is None:
        return
    target = await _resolve_resonance_admin_target_by_id(
        interaction,
        user_id=user_id,
        operation="history_id",
    )
    if target is None:
        return
    try:
        entries = await handler.history(
            actor_user_id=str(interaction.user.id),
            guild_id=str(interaction.guild_id) if interaction.guild_id is not None else None,
            target_user_id=str(target.id),
            target_is_bot=target.bot,
            limit=limit,
        )
    except (ResonanceAdminAuthorizationError, ResonanceAdminScopeError, ResonanceAdminTargetError, ValueError):
        await send_ephemeral(interaction, "無法讀取此伺服器成員的 audit history。")
        return
    except Exception as error:
        logger.error(
            "Resonance admin command failed operation=history_id error_type=%s guild_id=%s target_user_id=%s.",
            type(error).__name__,
            interaction.guild_id,
            target.id,
        )
        await send_ephemeral(interaction, "audit history 目前無法完成。")
        return
    await send_ephemeral(
        interaction,
        _truncate_discord_output(
            _format_resonance_history(entries, target_mention=target.mention)
        ),
    )


@bot.tree.command(name="resonance", description="查看你在此伺服器中的心智諧振狀態。")
async def resonance(interaction: discord.Interaction) -> None:
    """Return a public guild-scoped, read-only resonance view for the requester."""
    if interaction.guild_id is None:
        await send_ephemeral(interaction, "心智諧振目前只在伺服器中的互動關係內建立。")
        return
    handler = bot.public_resonance_handler
    if handler is None:
        await send_ephemeral(interaction, "心智諧振目前無法查詢。")
        return
    try:
        inspection = await handler.show_self(
            guild_id=str(interaction.guild_id),
            user_id=str(interaction.user.id),
            user_is_bot=bool(getattr(interaction.user, "bot", False)),
        )
    except ResonancePublicActorError:
        await send_ephemeral(interaction, "此帳號目前無法使用心智諧振查詢。")
        return
    except (ResonancePublicScopeError, ResonancePublicUnavailableError, ValueError):
        await send_ephemeral(interaction, "心智諧振目前無法查詢。")
        return
    except Exception as error:
        logger.error(
            "Public resonance command failed error_type=%s.", type(error).__name__
        )
        await send_ephemeral(interaction, "心智諧振目前無法查詢。")
        return
    await interaction.response.send_message(
        _format_public_resonance(inspection),
        ephemeral=False,
    )


@image_trace_group.command(name="recent", description="Show the most recent image research traces.")
async def image_trace_recent(interaction: discord.Interaction) -> None:
    handler = await _authorized_image_trace_handler(interaction, "ami_debug_image_trace_recent")
    if handler is None:
        return
    try:
        traces = await handler.recent()
    except Exception:
        logger.exception("Image research diagnostic trace recent lookup failed.")
        await send_ephemeral(interaction, "目前無法查詢圖片研究診斷暫存。")
        return
    if not traces:
        await send_ephemeral(interaction, "目前沒有未過期的圖片研究診斷暫存。")
        return
    await send_ephemeral(
        interaction,
        _truncate_discord_output("\n\n".join(format_trace_summary(trace) for trace in traces)),
    )


@image_trace_group.command(name="message", description="Look up a trace by request or response message ID.")
@app_commands.describe(message_id="The Discord request or bot-response message ID.")
async def image_trace_message(interaction: discord.Interaction, message_id: int) -> None:
    handler = await _authorized_image_trace_handler(interaction, "ami_debug_image_trace_message")
    if handler is None:
        return
    try:
        trace = await handler.by_message_id(message_id)
    except Exception:
        logger.exception("Image research diagnostic trace message lookup failed.")
        await send_ephemeral(interaction, "目前無法查詢圖片研究診斷暫存。")
        return
    if trace is None:
        await send_ephemeral(interaction, "找不到未過期的圖片研究診斷暫存。")
        return
    await send_ephemeral(interaction, format_trace_summary(trace))


@image_trace_group.command(name="search", description="Search unexpired image trace metadata.")
@app_commands.describe(text="Text to search in bounded trace metadata.")
async def image_trace_search(interaction: discord.Interaction, text: str) -> None:
    handler = await _authorized_image_trace_handler(interaction, "ami_debug_image_trace_search")
    if handler is None:
        return
    try:
        traces = await handler.search(text)
    except Exception:
        logger.exception("Image research diagnostic trace text lookup failed.")
        await send_ephemeral(interaction, "目前無法查詢圖片研究診斷暫存。")
        return
    if not traces:
        await send_ephemeral(interaction, "找不到未過期的圖片研究診斷暫存。")
        return
    await send_ephemeral(
        interaction,
        _truncate_discord_output("\n\n".join(format_trace_summary(trace) for trace in traces)),
    )


@image_trace_group.command(name="trace", description="Show safe normalized sources for one trace ID.")
@app_commands.describe(trace_id="The trace ID returned by image-trace recent or message.")
async def image_trace_detail(interaction: discord.Interaction, trace_id: str) -> None:
    handler = await _authorized_image_trace_handler(interaction, "ami_debug_image_trace_trace")
    if handler is None:
        return
    try:
        trace = await handler.by_trace_id(trace_id)
    except Exception:
        logger.exception("Image research diagnostic trace detail lookup failed.")
        await send_ephemeral(interaction, "目前無法查詢圖片研究診斷暫存。")
        return
    if trace is None:
        await send_ephemeral(interaction, "找不到未過期的圖片研究診斷暫存。")
        return
    await send_ephemeral(interaction, format_trace_detail(trace))


@text_search_trace_group.command(name="recent", description="Show the most recent text-search traces.")
async def text_search_trace_recent(interaction: discord.Interaction) -> None:
    handler = await _authorized_text_search_trace_handler(interaction, "ami_debug_search_trace_recent")
    if handler is None:
        return
    traces = await handler.recent()
    await send_ephemeral(
        interaction,
        _truncate_discord_output("\n\n".join(format_text_trace_summary(trace) for trace in traces))
        if traces else "目前沒有未過期的文字搜尋診斷暫存。",
    )


@text_search_trace_group.command(name="message", description="Look up a text trace by request or response message ID.")
@app_commands.describe(message_id="The Discord request or bot-response message ID.")
async def text_search_trace_message(interaction: discord.Interaction, message_id: int) -> None:
    handler = await _authorized_text_search_trace_handler(interaction, "ami_debug_search_trace_message")
    if handler is None:
        return
    trace = await handler.by_message_id(message_id)
    await send_ephemeral(
        interaction,
        format_text_trace_summary(trace) if trace is not None else "找不到未過期的文字搜尋診斷暫存。",
    )


@text_search_trace_group.command(name="search", description="Search unexpired text trace metadata.")
@app_commands.describe(text="Text to search in bounded trace metadata.")
async def text_search_trace_search(interaction: discord.Interaction, text: str) -> None:
    handler = await _authorized_text_search_trace_handler(interaction, "ami_debug_search_trace_search")
    if handler is None:
        return
    traces = await handler.search(text)
    await send_ephemeral(
        interaction,
        _truncate_discord_output("\n\n".join(format_text_trace_summary(trace) for trace in traces))
        if traces else "找不到未過期的文字搜尋診斷暫存。",
    )


bot.tree.add_command(ami_debug_group)
bot.tree.add_command(usage_group)


async def _authorized_usage_report(
    interaction: discord.Interaction, command_name: str
) -> AdminUsageHandler | None:
    guard = bot.admin_guard
    handler = bot.admin_usage_handler
    if guard is None or handler is None:
        await send_ephemeral(interaction, "Usage 服務尚未準備完成。")
        return None
    if not await guard.authorize(interaction, command_name):
        return None
    return handler


def _format_usage_cost(value, *, unknown_count: int, currency: str) -> str:
    if unknown_count:
        return "成本：尚未設定"
    return f"成本：{value:.6f} {currency}"


def _format_safety_classifier_shadow_statistics(
    summary: SafetyClassifierUsageSummary,
    *,
    currency: str,
) -> str:
    """Render one bounded, aggregate-only classifier shadow usage section."""
    known_cost = (
        "unavailable"
        if summary.attempt_count == summary.unknown_cost_attempt_count
        else f"{summary.estimated_cost:.6f} {currency}"
    )
    lines = [
        "Safety classifier shadow",
        f"Attempts: {summary.attempt_count}",
        f"Success: {summary.success_count}",
        f"Allow: {summary.allow_count}",
        f"Refuse: {summary.refuse_count}",
        f"Failures: {summary.failure_count}",
        f"Input tokens: {summary.input_tokens}",
        f"Output tokens: {summary.output_tokens}",
        f"Cached input tokens: {summary.cached_input_tokens}",
        f"Known cost: {known_cost}",
        f"Unknown-cost attempts: {summary.unknown_cost_attempt_count}",
    ]
    if summary.failure_count_by_category:
        lines.append(
            "Failure categories: " + ", ".join(
                f"{category}={count}"
                for category, count in summary.failure_count_by_category
            )
        )
    if summary.refuse_count_by_reason:
        lines.append(
            "Refuse reasons: " + ", ".join(
                f"{reason}={count}"
                for reason, count in summary.refuse_count_by_reason
            )
        )
    return "\n".join(lines)


@usage_group.command(name="today", description="Show today’s usage totals.")
async def usage_group_today(interaction: discord.Interaction) -> None:
    handler = await _authorized_usage_report(interaction, "usage_today")
    if handler is None:
        return
    local_date = handler.current_local_date()
    summary = await handler.today(
        local_date=local_date, guild_id=None, provider=None
    )
    safety_classifier_summary = await handler.safety_classifier_today(
        local_date=local_date, guild_id=None
    )
    await send_ephemeral(
        interaction,
        "今日 Usage（Asia/Taipei）\n"
        f"requests={summary.total_requests} success={summary.success_count}\n"
        f"input_tokens={summary.input_tokens} output_tokens={summary.output_tokens}\n"
        f"images={summary.image_count}\n"
        f"{_format_usage_cost(summary.estimated_cost, unknown_count=summary.unknown_cost_request_count, currency=handler.currency)}\n\n"
        f"{_format_safety_classifier_shadow_statistics(safety_classifier_summary, currency=handler.currency)}",
    )


@usage_group.command(name="user", description="Show one user’s usage totals.")
@app_commands.describe(user="The Discord user to inspect.", days="1 through 30 days.")
async def usage_group_user(
    interaction: discord.Interaction, user: discord.User, days: int = 1
) -> None:
    handler = await _authorized_usage_report(interaction, "usage_user")
    if handler is None:
        return
    try:
        report = await handler.user(
            user_id=user.id, days=days, local_date=handler.current_local_date()
        )
    except InvalidUsageDaysError:
        await send_ephemeral(interaction, "days 必須介於 1 至 30。")
        return
    await send_ephemeral(
        interaction,
        f"User {report.user_id}\ntext={report.successful_text_requests} "
        f"image={report.successful_image_requests}\n"
        f"input_tokens={report.input_tokens} output_tokens={report.output_tokens}\n"
        f"{_format_usage_cost(report.estimated_cost, unknown_count=report.unknown_cost_request_count, currency=handler.currency)}",
    )


@usage_group.command(name="guild", description="Show this server’s usage totals.")
async def usage_group_guild(interaction: discord.Interaction) -> None:
    handler = await _authorized_usage_report(interaction, "usage_guild")
    if handler is None:
        return
    summary = await handler.today(
        local_date=handler.current_local_date(), guild_id=interaction.guild_id, provider=None
    )
    await send_ephemeral(
        interaction,
        f"Guild requests={summary.total_requests} success={summary.success_count} "
        f"input_tokens={summary.input_tokens} output_tokens={summary.output_tokens}",
    )


@usage_group.command(name="providers", description="Show per-provider request totals.")
async def usage_group_providers(interaction: discord.Interaction) -> None:
    handler = await _authorized_usage_report(interaction, "usage_providers")
    if handler is None:
        return
    local_date = handler.current_local_date()
    reports = [
        (name, await handler.today(local_date=local_date, guild_id=None, provider=name))
        for name in ("deepseek", "qwen_vision", "openai_gpt")
    ]
    await send_ephemeral(
        interaction,
        "\n".join(f"{name}: requests={report.total_requests} success={report.success_count}" for name, report in reports),
    )


@usage_group.command(name="failures", description="Show safe failure aggregates.")
async def usage_group_failures(interaction: discord.Interaction) -> None:
    handler = await _authorized_usage_report(interaction, "usage_failures")
    if handler is None:
        return
    summary = await handler.today(
        local_date=handler.current_local_date(), guild_id=None, provider=None
    )
    await send_ephemeral(
        interaction,
        f"provider_error={summary.provider_error_count} timeout={summary.timeout_count} "
        f"rate_limited={summary.rate_limited_count} quota_denied={summary.quota_denied_count}",
    )


@usage_group.command(name="limits", description="Show configured quota limits.")
async def usage_group_limits(interaction: discord.Interaction) -> None:
    handler = await _authorized_usage_report(interaction, "usage_limits")
    if handler is None:
        return
    status = handler.configuration_status()
    await send_ephemeral(
        interaction,
        f"chat_daily={status.chat_requests_per_user} "
        f"input_daily={status.chat_input_tokens_per_user} "
        f"output_daily={status.chat_output_tokens_per_user} "
        f"image_daily={status.user_images_per_day}",
    )


@bot.tree.command(name="ping", description="Check the bot latency.")
async def ping(interaction: discord.Interaction) -> None:
    latency_ms = round(bot.latency * 1000)
    await interaction.response.send_message(f"Pong! {latency_ms}ms")


@bot.tree.command(name="ask", description="Ask DeepSeek a question.")
@app_commands.describe(message="The message to send to DeepSeek.")
async def ask(interaction: discord.Interaction, message: str) -> None:
    chat_handler = bot.chat_handler
    guard = bot.admin_guard
    if chat_handler is None or guard is None:
        await send_ephemeral(interaction, "管理操作失敗，請查看伺服器日誌。")
        return
    if not await guard.authorize(interaction, "ask"):
        return
    if not bot.allow_slash_ask_in_admin:
        await send_ephemeral(interaction, "目前未啟用後台 /ask。")
        return

    await chat_handler.handle_ask(interaction, message)


@bot.tree.command(name="search", description="Run an explicitly requested web search.")
@app_commands.describe(
    query="The search query.",
    image="Optional image for a future visible-clue extraction path.",
)
async def search(
    interaction: discord.Interaction,
    query: str,
    image: discord.Attachment | None = None,
) -> None:
    """Public slash command; Phase 17A safely reports unavailable production search."""
    handler = bot.search_handler
    if handler is None:
        await send_ephemeral(interaction, "Web Search 目前尚未初始化。")
        return
    await handler.handle_search(interaction, query, image)


@bot.tree.command(name="gpt", description="Use the optional GPT Premium route.")
@app_commands.describe(
    prompt="The message to send to GPT Premium.",
    image="Optional image attachment.",
    image2="Optional image attachment.",
    image3="Optional image attachment.",
    image4="Optional image attachment.",
    target_message_id="Optional message ID in this channel to reference.",
)
async def gpt(
    interaction: discord.Interaction,
    prompt: str,
    image: discord.Attachment | None = None,
    image2: discord.Attachment | None = None,
    image3: discord.Attachment | None = None,
    image4: discord.Attachment | None = None,
    target_message_id: int | None = None,
) -> None:
    """The disabled gate happens before provider, quota, or context work."""
    guard = bot.admin_guard
    if guard is None:
        await send_ephemeral(interaction, "Bot 尚未完成啟動。")
        return
    if not await guard.authorize(interaction, "gpt"):
        return
    if not bot.gpt_premium_enabled or bot.gpt_handler is None:
        await send_ephemeral(interaction, "GPT Premium 目前未啟用。")
        return
    await bot.gpt_handler.handle_gpt(
        interaction,
        prompt,
        image=image,
        image2=image2,
        image3=image3,
        image4=image4,
        target_message_id=target_message_id,
    )


@bot.tree.command(name="gpt_status", description="Show guarded GPT Premium status.")
async def gpt_status(interaction: discord.Interaction) -> None:
    guard = bot.admin_guard
    handler = bot.admin_gpt_handler
    registry = bot._health_registry
    if guard is None or handler is None or registry is None:
        await send_ephemeral(interaction, "Bot 尚未完成啟動。")
        return
    if not await guard.authorize(interaction, "gpt_status"):
        return
    status = handler.status((await registry.snapshot()).openai_gpt_status)
    await send_ephemeral(
        interaction,
        "GPT Premium\n"
        f"enabled={status.enabled}\nmodel={status.model}\n"
        f"initialized={status.initialized}\nallow_images={status.allow_images}\n"
        f"cooldown_hours={status.cooldown_hours}\n"
        f"user_requests_per_day={status.user_requests_per_day}\n"
        f"guild_requests_per_day={status.guild_requests_per_day}\n"
        f"last_failure_category={status.last_failure_category or 'none'}",
    )


@bot.tree.command(name="search_status", description="Show guarded Search subsystem status.")
async def search_status(interaction: discord.Interaction) -> None:
    guard = bot.admin_guard
    handler = bot.admin_search_handler
    registry = bot._health_registry
    if guard is None or handler is None or registry is None:
        await send_ephemeral(interaction, "Search subsystem is not initialized.")
        return
    if not await guard.authorize(interaction, "search_status"):
        return
    snapshot = await registry.snapshot()
    status = handler.status(
        snapshot.search_status, snapshot.page_fetch_status,
        snapshot.image_research_status,
    )
    await send_ephemeral(
        interaction,
        "Search\n"
        f"enabled={status.enabled}\n"
        f"policy_initialized={status.policy_initialized}\n"
        f"automatic_detection={status.automatic_detection_enabled}\n"
        f"explicit_command={status.explicit_command_enabled}\n"
        f"image_clue_extraction={status.image_clue_extraction_enabled}\n"
        f"provider_configured={status.provider_configured}\n"
        f"provider_name={status.provider_name or 'none'}\n"
        f"provider_initialized={status.provider_initialized}\n"
        f"fake_provider_active={status.fake_provider_active}\n"
        f"recent_success_count={status.recent_success_count}\n"
        f"recent_failure_count={status.recent_failure_count}\n"
        f"page_fetch_enabled={status.page_fetch_enabled}\n"
        f"page_fetch_allowed_content_types={','.join(status.page_fetch_allowed_content_types) or 'none'}\n"
        f"page_fetch_max_pages={status.page_fetch_max_pages}\n"
        f"page_fetch_max_concurrent={status.page_fetch_max_concurrent}\n"
        f"page_fetch_recent_success_count={status.page_fetch_recent_success_count}\n"
        f"page_fetch_recent_failure_count={status.page_fetch_recent_failure_count}\n"
        f"page_fetch_blocked_url_count={status.page_fetch_blocked_url_count}\n"
        f"page_fetch_unsupported_content_count={status.page_fetch_unsupported_content_count}\n"
        f"page_fetch_injection_risk_count={status.page_fetch_injection_risk_count}\n"
        f"image_research_enabled={status.image_research_enabled}\n"
        f"image_research_initialized={status.image_research_initialized}\n"
        f"image_research_max_candidates={status.image_research_max_candidates}\n"
        f"image_research_minimum_confirmation_threshold={status.image_research_minimum_confirmation_threshold}\n"
        f"image_research_confirmed_count={status.image_research_confirmed_count}\n"
        f"image_research_ambiguous_count={status.image_research_ambiguous_count}\n"
        f"image_research_insufficient_count={status.image_research_insufficient_count}\n"
        f"image_research_last_success={status.image_research_last_success}\n"
        f"image_research_last_failure_category={status.image_research_last_failure_category or 'none'}\n"
        f"max_query_count={status.max_query_count}\n"
        f"last_mode={status.last_mode}\n"
        f"last_failure_category={status.last_failure_category or 'none'}",
    )


@bot.tree.command(
    name="admin_clear", description="Clear a target channel's conversation context."
)
@app_commands.describe(channel="The text channel whose context should be cleared.")
async def admin_clear(interaction: discord.Interaction, channel: discord.TextChannel) -> None:
    guard = bot.admin_guard
    handler = bot.admin_context_handler
    if guard is None or handler is None:
        await send_ephemeral(interaction, "管理操作失敗，請查看伺服器日誌。")
        return
    if not await guard.authorize(interaction, "admin_clear"):
        return
    await interaction.response.defer(ephemeral=True)

    try:
        result = await handler.clear(interaction, channel)
    except InvalidTargetChannelError:
        logger.warning(
            "Admin command denied command=admin_clear requester_user_id=%s channel_id=%s "
            "guild_id=%s reason=invalid_target_channel",
            interaction.user.id,
            interaction.channel_id,
            interaction.guild_id,
        )
        await send_ephemeral(interaction, "指定的頻道無效或不屬於目前伺服器。")
    except UnsupportedAdminContextScopeError:
        await send_ephemeral(interaction, "目前 context scope 不支援此管理操作。")
    except ContextMemoryClearError:
        logger.exception("Admin persistent context clear operation failed.")
        await send_ephemeral(
            interaction, "目前無法清除持久化對話記憶，請稍後再試。"
        )
    except Exception:
        logger.exception("Admin clear operation failed.")
        await send_ephemeral(interaction, "管理操作失敗，請查看伺服器日誌。")
    else:
        logger.info(
            "Admin clear succeeded command=admin_clear requester_user_id=%s admin_channel_id=%s "
            "target_guild_id=%s target_channel_id=%s key_hash=%s result=cleared",
            interaction.user.id,
            interaction.channel_id,
            result.guild_id,
            result.channel_id,
            _context_key_hash(result.key),
        )
        if result.scope.value == "guild":
            await send_ephemeral(interaction, "已清除目前伺服器的共用對話上下文。")
        else:
            await send_ephemeral(
                interaction,
                f"已清除頻道 ID {result.channel_id} 的對話上下文。",
            )


@bot.tree.command(name="context_status", description="Show safe context statistics.")
@app_commands.describe(channel="The text channel whose context status should be shown.")
async def context_status(
    interaction: discord.Interaction, channel: discord.TextChannel
) -> None:
    guard = bot.admin_guard
    handler = bot.admin_context_handler
    if guard is None or handler is None:
        await send_ephemeral(interaction, "管理操作失敗，請查看伺服器日誌。")
        return
    if not await guard.authorize(interaction, "context_status"):
        return
    await interaction.response.defer(ephemeral=True)

    try:
        status = await handler.get_status(interaction, channel)
    except InvalidTargetChannelError:
        logger.warning(
            "Admin command denied command=context_status requester_user_id=%s "
            "channel_id=%s guild_id=%s reason=invalid_target_channel",
            interaction.user.id,
            interaction.channel_id,
            interaction.guild_id,
        )
        await send_ephemeral(interaction, "指定的頻道無效或不屬於目前伺服器。")
    except UnsupportedAdminContextScopeError:
        await send_ephemeral(interaction, "目前 context scope 不支援此管理操作。")
    except Exception:
        logger.exception("Admin context-status operation failed.")
        await send_ephemeral(interaction, "管理操作失敗，請查看伺服器日誌。")
    else:
        logger.info(
            "Admin status succeeded command=context_status requester_user_id=%s "
            "admin_channel_id=%s target_guild_id=%s target_channel_id=%s "
            "key_hash=%s result=read",
            interaction.user.id,
            interaction.channel_id,
            status.guild_id,
            status.channel_id,
            _context_key_hash(status.key),
        )
        summary_status = (
            f"存在（revision {status.summary_revision}，"
            f"約 {status.estimated_summary_tokens} tokens）"
            if status.has_summary
            else "不存在"
        )
        await send_ephemeral(
            interaction,
            "Context scope: "
            f"{status.scope.value}\n"
            f"Guild ID: {status.guild_id}\n"
            f"Target channel ID: {status.channel_id}\n"
            f"Recent message count: {status.recent_message_count}\n"
            f"Persistent memory enabled: {status.persistence_enabled}\n"
            f"Persistent state loaded in RAM: {status.persistence_loaded}\n"
            f"Persistent record exists: {status.persistence_exists}\n"
            f"Persistent state revision: {status.persistence_state_revision}\n"
            f"Persistent message count: {status.persistence_message_count}\n"
            f"Persistent summary revision: {status.persistence_summary_revision}\n"
            f"Summary: {summary_status}\n"
            f"Active request lock: {'是' if status.has_active_request_lock else '否'}",
        )


@bot.tree.command(
    name="context_inspect",
    description="Inspect metadata for a target channel's conversation context.",
)
@app_commands.describe(
    channel="The text channel whose context should be inspected.",
    limit="Number of recent formal message metadata entries (1-20).",
)
async def context_inspect(
    interaction: discord.Interaction,
    channel: discord.TextChannel,
    limit: app_commands.Range[int, 1, 20] = 10,
) -> None:
    """Inspect one context without loading, writing, or exposing content."""
    guard = bot.admin_guard
    handler = bot.admin_context_handler
    if guard is None or handler is None:
        await send_ephemeral(interaction, "Context inspection is unavailable.")
        return
    if not await guard.authorize(interaction, "context_inspect"):
        return
    if interaction.guild_id is None:
        logger.warning(
            "Admin command denied command=context_inspect requester_user_id=%s "
            "channel_id=%s reason=unsupported_scope",
            interaction.user.id,
            interaction.channel_id,
        )
        await send_ephemeral(interaction, "Context inspection can only be used in a guild.")
        return
    await interaction.response.defer(ephemeral=True)

    try:
        inspection = await handler.inspect(interaction, channel, limit=limit)
    except InvalidContextInspectionLimit:
        await send_ephemeral(interaction, "limit must be between 1 and 20.")
    except InvalidTargetChannelError:
        logger.warning(
            "Admin command denied command=context_inspect requester_user_id=%s "
            "channel_id=%s guild_id=%s reason=invalid_target_channel",
            interaction.user.id,
            interaction.channel_id,
            interaction.guild_id,
        )
        await send_ephemeral(interaction, "The target channel is invalid or outside this guild.")
    except UnsupportedAdminContextScopeError:
        await send_ephemeral(interaction, "The current context scope is not supported.")
    except ContextMemoryInspectionError as error:
        logger.warning(
            "Context inspection unavailable error_type=%s.", type(error).__name__
        )
        await send_ephemeral(interaction, "Context inspection is unavailable.")
    except Exception as error:
        logger.error(
            "Context inspection failed error_type=%s.", type(error).__name__
        )
        await send_ephemeral(interaction, "Context inspection is unavailable.")
    else:
        logger.info(
            "Admin context inspection succeeded command=context_inspect "
            "requester_user_id=%s admin_channel_id=%s target_guild_id=%s "
            "target_channel_id=%s key_hash=%s requested_limit=%d "
            "returned_message_count=%d ram_loaded=%s persistence_exists=%s "
            "active_request=%s",
            interaction.user.id,
            interaction.channel_id,
            inspection.guild_id,
            inspection.channel_id,
            _context_key_hash((inspection.scope, inspection.guild_id, inspection.channel_id)),
            limit,
            len(inspection.messages),
            inspection.ram_loaded,
            inspection.persistent_record_exists,
            inspection.active_request_lock,
        )
        await send_ephemeral(interaction, format_context_inspection(inspection))


@bot.tree.command(
    name="context_preview",
    description="Preview bounded retained conversation text for a target channel.",
)
@app_commands.describe(
    channel="The text channel whose retained context should be previewed.",
    limit="Number of recent formal messages to preview (1-5).",
)
async def context_preview(
    interaction: discord.Interaction,
    channel: discord.TextChannel,
    limit: app_commands.Range[int, 1, 5] = 3,
) -> None:
    """Show a guarded, bounded display of retained formal conversation text."""
    guard = bot.admin_guard
    handler = bot.admin_context_handler
    if guard is None or handler is None:
        await send_ephemeral(interaction, "Context preview is unavailable.")
        return
    if not await guard.authorize(interaction, "context_preview"):
        return
    if interaction.guild_id is None:
        logger.warning(
            "Admin command denied command=context_preview requester_user_id=%s "
            "channel_id=%s reason=unsupported_scope",
            interaction.user.id,
            interaction.channel_id,
        )
        await send_ephemeral(interaction, "Context preview can only be used in a guild.")
        return
    await interaction.response.defer(ephemeral=True)

    try:
        preview = await handler.preview(interaction, channel, limit=limit)
        response_content = format_context_preview(preview)
    except InvalidContextPreviewLimit:
        await send_ephemeral(interaction, "limit must be between 1 and 5.")
    except InvalidTargetChannelError:
        logger.warning(
            "Admin command denied command=context_preview requester_user_id=%s "
            "channel_id=%s guild_id=%s reason=invalid_target_channel",
            interaction.user.id,
            interaction.channel_id,
            interaction.guild_id,
        )
        await send_ephemeral(interaction, "The target channel is invalid or outside this guild.")
    except UnsupportedAdminContextScopeError:
        await send_ephemeral(interaction, "The current context scope is not supported.")
    except ContextMemoryInspectionError as error:
        logger.warning(
            "Context preview failed operation=durable_inspection error_type=%s "
            "content_logged=false.",
            type(error).__name__,
        )
        await send_ephemeral(interaction, "Context preview is unavailable.")
    except Exception as error:
        logger.error(
            "Context preview failed operation=preview error_type=%s content_logged=false.",
            type(error).__name__,
        )
        await send_ephemeral(interaction, "Context preview is unavailable.")
    else:
        logger.info(
            "Admin context preview succeeded command=context_preview "
            "requester_user_id=%s admin_channel_id=%s target_guild_id=%s "
            "target_channel_id=%s key_hash=%s requested_limit=%d "
            "returned_message_count=%d selected_source=%s "
            "truncated_message_count=%d ram_loaded=%s persistence_exists=%s "
            "active_request=%s",
            interaction.user.id,
            interaction.channel_id,
            preview.guild_id,
            preview.channel_id,
            _context_key_hash((preview.scope, preview.guild_id, preview.channel_id)),
            limit,
            len(preview.messages),
            preview.selected_source,
            sum(message.truncated for message in preview.messages),
            preview.ram_loaded,
            preview.persistent_record_exists,
            preview.active_request_lock,
        )
        await send_ephemeral(
            interaction,
            response_content,
            allowed_mentions=discord.AllowedMentions.none(),
        )


@bot.tree.command(
    name="context_export",
    description="Export the current retained formal context as a TXT attachment.",
)
@app_commands.describe(
    channel="The text channel whose retained context should be exported.",
)
async def context_export(
    interaction: discord.Interaction, channel: discord.TextChannel
) -> None:
    """Create one owner-only, ephemeral, in-memory retained-context attachment."""
    guard = bot.admin_guard
    handler = bot.admin_context_export_handler
    allowed_mentions = discord.AllowedMentions.none()
    if guard is None or handler is None:
        await send_ephemeral(
            interaction,
            "Context export is unavailable.",
            allowed_mentions=allowed_mentions,
        )
        return
    if not await guard.authorize(interaction, "context_export"):
        return
    if interaction.guild_id is None:
        logger.warning(
            "Admin command denied command=context_export requester_user_id=%s "
            "channel_id=%s reason=unsupported_scope",
            interaction.user.id,
            interaction.channel_id,
        )
        await send_ephemeral(
            interaction,
            "Context export can only be used in a guild.",
            allowed_mentions=allowed_mentions,
        )
        return
    await interaction.response.defer(ephemeral=True)

    try:
        result = await handler.export(interaction, channel)
    except InvalidTargetChannelError:
        logger.warning(
            "Admin command denied command=context_export requester_user_id=%s "
            "admin_channel_id=%s target_guild_id=%s reason=invalid_target_channel "
            "content_logged=false.",
            interaction.user.id,
            interaction.channel_id,
            interaction.guild_id,
        )
        await send_ephemeral(
            interaction,
            "The target channel is invalid or outside this guild.",
            allowed_mentions=allowed_mentions,
        )
    except UnsupportedAdminContextScopeError:
        logger.warning(
            "Admin command denied command=context_export requester_user_id=%s "
            "admin_channel_id=%s target_guild_id=%s reason=unsupported_context_scope "
            "content_logged=false.",
            interaction.user.id,
            interaction.channel_id,
            interaction.guild_id,
        )
        await send_ephemeral(
            interaction,
            "The current context scope is not supported.",
            allowed_mentions=allowed_mentions,
        )
    except ContextExportOperationError as error:
        logger.error(
            "Context export failed command=context_export requester_user_id=%s "
            "admin_channel_id=%s target_guild_id=%s target_channel_id=%s key_hash=%s "
            "phase=%s error_type=%s content_logged=false.",
            interaction.user.id,
            interaction.channel_id,
            error.guild_id,
            error.channel_id,
            _context_key_hash(error.key),
            error.phase,
            error.error_type,
        )
        await send_ephemeral(
            interaction,
            "Context export is unavailable.",
            allowed_mentions=allowed_mentions,
        )
    except Exception as error:
        logger.error(
            "Context export failed command=context_export requester_user_id=%s "
            "admin_channel_id=%s target_guild_id=%s phase=export "
            "error_type=%s content_logged=false.",
            interaction.user.id,
            interaction.channel_id,
            interaction.guild_id,
            type(error).__name__,
        )
        await send_ephemeral(
            interaction,
            "Context export is unavailable.",
            allowed_mentions=allowed_mentions,
        )
    else:
        if not result.has_context:
            logger.info(
                "Context export completed command=context_export requester_user_id=%s "
                "admin_channel_id=%s target_guild_id=%s target_channel_id=%s "
                "key_hash=%s result=no_context content_logged=false.",
                interaction.user.id,
                interaction.channel_id,
                result.guild_id,
                result.channel_id,
                _context_key_hash(result.key),
            )
            await send_ephemeral(
                interaction,
                "There is no retained context to export.",
                allowed_mentions=allowed_mentions,
            )
            return
        snapshot = result.snapshot
        assert snapshot is not None
        if result.is_oversize:
            logger.warning(
                "Context export completed command=context_export requester_user_id=%s "
                "admin_channel_id=%s target_guild_id=%s target_channel_id=%s "
                "key_hash=%s selected_source=%s persistent_revision=%s "
                "message_count=%d summary_exists=%s export_bytes=%d result=oversize "
                "content_logged=false.",
                interaction.user.id,
                interaction.channel_id,
                result.guild_id,
                result.channel_id,
                _context_key_hash(result.key),
                snapshot.selected_source,
                snapshot.persistent_revision,
                len(snapshot.messages),
                snapshot.summary is not None,
                result.export_byte_count,
            )
            await send_ephemeral(
                interaction,
                "Context export is too large to send safely.",
                allowed_mentions=allowed_mentions,
            )
            return

        assert result.export_bytes is not None
        assert result.export_byte_count is not None
        assert result.filename is not None
        logger.info(
            "Context export succeeded command=context_export requester_user_id=%s "
            "admin_channel_id=%s target_guild_id=%s target_channel_id=%s key_hash=%s "
            "selected_source=%s persistent_revision=%s message_count=%d "
            "summary_exists=%s export_bytes=%d result=success content_logged=false.",
            interaction.user.id,
            interaction.channel_id,
            result.guild_id,
            result.channel_id,
            _context_key_hash(result.key),
            snapshot.selected_source,
            snapshot.persistent_revision,
            len(snapshot.messages),
            snapshot.summary is not None,
            result.export_byte_count,
        )
        await interaction.followup.send(
            "Context export created.\n"
            f"Messages: {len(snapshot.messages)}\n"
            f"Summary: {'yes' if snapshot.summary is not None else 'no'}\n"
            f"Source: {snapshot.selected_source}\n"
            f"Revision: {snapshot.persistent_revision if snapshot.persistent_revision is not None else 'none'}",
            ephemeral=True,
            allowed_mentions=allowed_mentions,
            file=discord.File(BytesIO(result.export_bytes), filename=result.filename),
        )


@bot.tree.command(
    name="context_remove_last",
    description="Prepare or confirm removal of the last retained formal exchange.",
)
@app_commands.describe(
    channel="The text channel whose retained context should be changed.",
    confirmation_code="The short-lived code returned by the prepare step.",
    confirm="Must be true together with a confirmation code to apply the change.",
)
async def context_remove_last(
    interaction: discord.Interaction,
    channel: discord.TextChannel,
    confirmation_code: str | None = None,
    confirm: bool = False,
) -> None:
    """Expose the one confirmed, bounded context mutation to authorized admins."""
    guard = bot.admin_guard
    handler = bot.admin_context_mutation_handler
    allowed_mentions = discord.AllowedMentions.none()
    if guard is None or handler is None:
        await send_ephemeral(
            interaction,
            "Context mutation is unavailable.",
            allowed_mentions=allowed_mentions,
        )
        return
    if not await guard.authorize(interaction, "context_remove_last"):
        return
    if interaction.guild_id is None:
        logger.warning(
            "Admin command denied command=context_remove_last requester_user_id=%s "
            "channel_id=%s reason=unsupported_scope",
            interaction.user.id,
            interaction.channel_id,
        )
        await send_ephemeral(
            interaction,
            "Context mutation can only be used in a guild.",
            allowed_mentions=allowed_mentions,
        )
        return
    if confirmation_code is None and confirm:
        await send_ephemeral(
            interaction,
            "A confirmation code is required when confirm=true.",
            allowed_mentions=allowed_mentions,
        )
        return
    if confirmation_code is not None and not confirm:
        await send_ephemeral(
            interaction,
            "Use confirm=true with a confirmation code to apply this change.",
            allowed_mentions=allowed_mentions,
        )
        return
    if confirmation_code is not None and not handler.is_well_formed_confirmation_code(
        confirmation_code
    ):
        await send_ephemeral(
            interaction,
            "The confirmation code is invalid or expired.",
            allowed_mentions=allowed_mentions,
        )
        return

    await interaction.response.defer(ephemeral=True)
    if confirmation_code is None:
        try:
            preparation = await handler.prepare_remove_last_exchange(interaction, channel)
        except InvalidTargetChannelError:
            logger.warning(
                "Admin command denied command=context_remove_last requester_user_id=%s "
                "channel_id=%s guild_id=%s reason=invalid_target_channel",
                interaction.user.id,
                interaction.channel_id,
                interaction.guild_id,
            )
            await send_ephemeral(
                interaction,
                "The target channel is invalid or outside this guild.",
                allowed_mentions=allowed_mentions,
            )
        except UnsupportedAdminContextScopeError:
            await send_ephemeral(
                interaction,
                "The current context scope does not support this admin mutation.",
                allowed_mentions=allowed_mentions,
            )
        except Exception as error:
            logger.error(
                "Admin context mutation failed command=context_remove_last phase=prepare "
                "requester_user_id=%s admin_channel_id=%s error_type=%s content_logged=false.",
                interaction.user.id,
                interaction.channel_id,
                type(error).__name__,
            )
            await send_ephemeral(
                interaction,
                "Context mutation preparation is unavailable.",
                allowed_mentions=allowed_mentions,
            )
        else:
            await _respond_context_remove_last_preparation(
                interaction, preparation, allowed_mentions=allowed_mentions
            )
        return

    try:
        result = await handler.apply_remove_last_exchange(
            interaction,
            channel,
            confirmation_code=confirmation_code,
        )
    except InvalidTargetChannelError:
        logger.warning(
            "Admin command denied command=context_remove_last requester_user_id=%s "
            "channel_id=%s guild_id=%s reason=invalid_target_channel",
            interaction.user.id,
            interaction.channel_id,
            interaction.guild_id,
        )
        await send_ephemeral(
            interaction,
            "The target channel is invalid or outside this guild.",
            allowed_mentions=allowed_mentions,
        )
    except UnsupportedAdminContextScopeError:
        await send_ephemeral(
            interaction,
            "The current context scope does not support this admin mutation.",
            allowed_mentions=allowed_mentions,
        )
    except InvalidContextMutationConfirmationError:
        await send_ephemeral(
            interaction,
            "The confirmation code is invalid, expired, or does not match this request.",
            allowed_mentions=allowed_mentions,
        )
    except Exception as error:
        logger.error(
            "Admin context mutation failed command=context_remove_last phase=apply "
            "requester_user_id=%s admin_channel_id=%s error_type=%s content_logged=false.",
            interaction.user.id,
            interaction.channel_id,
            type(error).__name__,
        )
        await send_ephemeral(
            interaction,
            "Context mutation could not be completed safely.",
            allowed_mentions=allowed_mentions,
        )
    else:
        await _respond_context_remove_last_apply(
            interaction, result, allowed_mentions=allowed_mentions
        )


async def _respond_context_remove_last_preparation(
    interaction: discord.Interaction,
    preparation: ContextRemoveLastPreparation,
    *,
    allowed_mentions: discord.AllowedMentions,
) -> None:
    """Log and render a metadata-only prepare response without exposing state text."""
    if preparation.status is ContextMutationStatus.READY:
        logger.info(
            "Admin context mutation prepared command=context_remove_last "
            "requester_user_id=%s admin_channel_id=%s target_guild_id=%s "
            "target_channel_id=%s key_hash=%s operation=remove_last_exchange "
            "selected_source=%s retained_message_count=%d result=ready",
            interaction.user.id,
            interaction.channel_id,
            preparation.guild_id,
            preparation.channel_id,
            _context_key_hash(preparation.key),
            preparation.selected_source,
            preparation.retained_message_count,
        )
        await send_ephemeral(
            interaction,
            "Context remove-last confirmation\n"
            f"Target channel ID: {preparation.channel_id}\n"
            f"Selected source: {preparation.selected_source}\n"
            f"Retained formal messages: {preparation.retained_message_count}\n"
            "Planned change: remove 2 messages / 1 formal exchange\n"
            "Summary: preserved\n"
            f"Confirmation expires in: {preparation.confirmation_ttl_seconds} seconds\n"
            f"Confirmation code: {preparation.confirmation_code}\n"
            "To apply: run this command again with the code and confirm=true.\n"
            "Use /context_preview first if you need to review retained content.",
            allowed_mentions=allowed_mentions,
        )
        return

    logger.info(
        "Admin context mutation preparation completed command=context_remove_last "
        "requester_user_id=%s admin_channel_id=%s target_guild_id=%s "
        "target_channel_id=%s key_hash=%s operation=remove_last_exchange "
        "selected_source=%s result=%s",
        interaction.user.id,
        interaction.channel_id,
        preparation.guild_id,
        preparation.channel_id,
        _context_key_hash(preparation.key),
        preparation.selected_source,
        preparation.status.value.lower(),
    )
    message = {
        ContextMutationStatus.BUSY: "The target context is busy. Please try again shortly.",
        ContextMutationStatus.NO_CONTEXT: "There is no retained context to remove.",
        ContextMutationStatus.NO_COMPLETE_TAIL_EXCHANGE: (
            "The retained tail is not a complete formal user-to-assistant exchange."
        ),
    }.get(preparation.status, "Context mutation preparation could not proceed safely.")
    await send_ephemeral(interaction, message, allowed_mentions=allowed_mentions)


async def _respond_context_remove_last_apply(
    interaction: discord.Interaction,
    apply_result: ContextRemoveLastApplyResult,
    *,
    allowed_mentions: discord.AllowedMentions,
) -> None:
    """Log and render one consumed-code mutation result without content or token data."""
    result = apply_result.result
    logger.info(
        "Admin context mutation completed command=context_remove_last requester_user_id=%s "
        "admin_channel_id=%s target_guild_id=%s target_channel_id=%s key_hash=%s "
        "operation=%s result=%s selected_source=%s previous_revision=%s "
        "next_revision=%s previous_generation=%s next_generation=%s "
        "removed_message_count=%d summary_removed=%s",
        interaction.user.id,
        interaction.channel_id,
        result.guild_id,
        result.channel_id,
        _context_key_hash(apply_result.key),
        result.operation.value,
        result.status.value.lower(),
        result.selected_source,
        result.previous_revision,
        result.next_revision,
        result.previous_generation,
        result.next_generation,
        result.removed_message_count,
        result.summary_removed,
    )
    if result.status is ContextMutationStatus.APPLIED:
        message = (
            "Context remove-last applied\n"
            f"Removed messages: {result.removed_message_count}\n"
            "Summary: preserved\n"
            f"Selected source: {result.selected_source}\n"
            f"Previous revision: {result.previous_revision}\n"
            f"Next revision: {result.next_revision}\n"
            f"Previous generation: {result.previous_generation}\n"
            f"Next generation: {result.next_generation}"
        )
    elif result.status is ContextMutationStatus.BUSY:
        message = "The target context is busy. The confirmation code has been consumed."
    elif result.status is ContextMutationStatus.STALE_PRECONDITION:
        message = (
            "The context changed after preparation. The confirmation code has been consumed; "
            "prepare again before retrying."
        )
    else:
        message = (
            "The context can no longer be changed safely. The confirmation code has been "
            "consumed; prepare again before retrying."
        )
    await send_ephemeral(interaction, message, allowed_mentions=allowed_mentions)


@bot.tree.command(
    name="memory_status", description="Show safe durable-memory statistics."
)
async def memory_status(interaction: discord.Interaction) -> None:
    """Show aggregate durable-memory metadata only to an authorized admin."""
    guard = bot.admin_guard
    handler = bot.admin_memory_handler
    if guard is None or handler is None:
        await send_ephemeral(interaction, "管理功能尚未完成初始化。")
        return
    if not await guard.authorize(interaction, "memory_status"):
        return
    await interaction.response.defer(ephemeral=True)
    try:
        status = await handler.get_status()
    except Exception:
        logger.exception("Memory-status query failed.")
        await send_ephemeral(interaction, "目前無法取得持久化記憶狀態，請稍後再試。")
        return
    logger.info(
        "Admin memory status succeeded requester_user_id=%s admin_channel_id=%s enabled=%s.",
        interaction.user.id,
        interaction.channel_id,
        status.enabled,
    )
    if not status.enabled:
        await send_ephemeral(interaction, "持久化文字記憶目前為停用狀態。")
        return
    await send_ephemeral(
        interaction,
        "Persistent memory status\n"
        f"Schema version: {status.schema_version}\n"
        f"Context count: {status.context_count}\n"
        f"Stored message count: {status.message_count}\n"
        f"Contexts with summary: {status.contexts_with_summary}\n"
        f"Database size bytes: {status.database_size_bytes}\n"
        f"Oldest update UTC: {status.oldest_updated_at_utc}\n"
        f"Newest update UTC: {status.newest_updated_at_utc}",
    )


@bot.tree.command(name="usage_today", description="Show safe usage totals for today.")
@app_commands.describe(
    provider="Optional provider filter: deepseek, qwen_text, qwen_character, or qwen_vision.",
    guild="Limit the report to the current server.",
)
async def usage_today(
    interaction: discord.Interaction,
    provider: str | None = None,
    guild: bool = False,
) -> None:
    guard = bot.admin_guard
    handler = bot.admin_usage_handler
    if guard is None or handler is None:
        await send_ephemeral(interaction, "管理操作失敗，請查看伺服器日誌。")
        return
    if not await guard.authorize(interaction, "usage_today"):
        return
    if provider not in {None, "deepseek", "qwen_text", "qwen_character", "qwen_vision", "openai_gpt", "brave"}:
        await send_ephemeral(interaction, "Provider 必須是 deepseek、qwen_text、qwen_character、qwen_vision、openai_gpt 或 brave。")
        return
    await interaction.response.defer(ephemeral=True)
    try:
        local_date = handler.current_local_date()
        summary = await handler.today(
            local_date=local_date,
            guild_id=interaction.guild_id if guild else None,
            provider=provider,
        )
        search_summary = await handler.search_today(
            local_date=local_date,
            guild_id=interaction.guild_id if guild else None,
        )
        safety_classifier_summary = await handler.safety_classifier_today(
            local_date=local_date,
            guild_id=interaction.guild_id if guild else None,
        )
    except Exception:
        logger.exception("Usage-today query failed.")
        await send_ephemeral(interaction, "管理操作失敗，請查看伺服器日誌。")
        return
    status = handler.configuration_status()
    await send_ephemeral(
        interaction,
        "今日 Usage\n"
        f"總請求：{summary.total_requests}\n成功：{summary.success_count}\n"
        f"Provider error：{summary.provider_error_count}\nTimeout：{summary.timeout_count}\n"
        f"Rate limited：{summary.rate_limited_count}\nQuota denied：{summary.quota_denied_count}\n"
        f"DeepSeek 請求：{summary.deepseek_requests}\nQwen 文字請求：{summary.qwen_text_requests}\n"
        f"Qwen 圖片請求：{summary.qwen_image_requests}\n"
        f"GPT Premium 請求：{summary.openai_gpt_requests}\n"
        f"Brave Search 查詢：{search_summary.request_count}\n"
        f"Brave Search 成功／失敗：{search_summary.success_count}/{search_summary.failure_count}\n"
        f"Brave Search 估算成本：{search_summary.estimated_cost:.6f} {handler.currency}\n"
        f"圖片總數：{summary.image_count}\nInput tokens：{summary.input_tokens}\n"
        f"Output tokens：{summary.output_tokens}\nCached input tokens：{summary.cached_input_tokens}\n"
        f"估算成本：{summary.estimated_cost:.6f} {handler.currency}\n"
        f"Unknown-cost requests：{summary.unknown_cost_request_count}\n"
        f"價格已設定：{'是' if handler.pricing_configured else '否'}\n\n"
        f"{_format_safety_classifier_shadow_statistics(safety_classifier_summary, currency=handler.currency)}",
    )


@bot.tree.command(name="usage_user", description="Show a user's safe recent usage totals.")
@app_commands.describe(user="The Discord user to inspect.", days="1 through 30 days.")
async def usage_user(
    interaction: discord.Interaction, user: discord.User, days: int = 1
) -> None:
    guard = bot.admin_guard
    handler = bot.admin_usage_handler
    if guard is None or handler is None:
        await send_ephemeral(interaction, "管理操作失敗，請查看伺服器日誌。")
        return
    if not await guard.authorize(interaction, "usage_user"):
        return
    await interaction.response.defer(ephemeral=True)
    try:
        local_date = handler.current_local_date()
        report = await handler.user(
            user_id=user.id,
            days=days,
            local_date=local_date,
        )
        quota = await handler.quota_status(
            user_id=user.id,
            guild_id=interaction.guild_id,
            local_date=local_date,
        )
    except InvalidUsageDaysError:
        await send_ephemeral(interaction, "days 必須介於 1 至 30。")
        return
    except Exception:
        logger.exception("Usage-user query failed.")
        await send_ephemeral(interaction, "管理操作失敗，請查看伺服器日誌。")
        return
    currency = handler.currency
    quota_config = handler.configuration_status()
    await send_ephemeral(
        interaction,
        "使用者 Usage\n"
        f"User ID：{report.user_id}\n日期範圍：{report.start_date} 至 {report.end_date}\n"
        f"成功文字請求：{report.successful_text_requests}\n"
        f"成功圖片請求：{report.successful_image_requests}\n圖片張數：{report.image_count}\n"
        f"Input tokens：{report.input_tokens}\nOutput tokens：{report.output_tokens}\n"
        f"Cached input tokens：{report.cached_input_tokens}\n"
        f"估算成本：{report.estimated_cost:.6f} {currency}\n"
        f"Unknown-cost requests：{report.unknown_cost_request_count}\n"
        f"今日圖片配額：{quota.user_successful_images}/{quota_config.user_images_per_day}",
    )


@bot.tree.command(name="quota_status", description="Show guarded quota and concurrency settings.")
async def quota_status(interaction: discord.Interaction) -> None:
    guard = bot.admin_guard
    handler = bot.admin_usage_handler
    if guard is None or handler is None:
        await send_ephemeral(interaction, "管理操作失敗，請查看伺服器日誌。")
        return
    if not await guard.authorize(interaction, "quota_status"):
        return
    status = handler.configuration_status()
    await send_ephemeral(
        interaction,
        "Quota / Concurrency 設定\n"
        f"每使用者每分鐘請求：{status.user_requests_per_minute}\n"
        f"每使用者每分鐘圖片：{status.user_images_per_minute}\n"
        f"每使用者每日圖片：{status.user_images_per_day}\n"
        f"每伺服器每日圖片：{status.guild_images_per_day}\n"
        f"DeepSeek 最大並發：{status.deepseek_max_concurrent}\n"
        f"Qwen Text 最大並發：{status.qwen_text_max_concurrent}\n"
        f"Qwen 最大並發：{status.qwen_max_concurrent}\n"
        f"GPT Premium 最大並發：{status.gpt_max_concurrent}\n"
        f"成本 soft ceiling：{'啟用' if status.cost_limits_enabled else '停用'}\n"
        f"資料保留天數：{status.retention_days}",
    )


@bot.tree.command(name="quota", description="Show your current daily usage quota.")
async def quota(interaction: discord.Interaction) -> None:
    """Self-service, content-free daily counters; this command needs no admin role."""
    handler = bot.admin_usage_handler
    if handler is None:
        await interaction.response.send_message("配額服務尚未準備完成，請稍後再試。", ephemeral=True)
        return
    await interaction.response.defer(ephemeral=True)
    try:
        status = handler.configuration_status()
        summary = await handler.user_daily_quota(
            user_id=interaction.user.id,
            local_date=handler.current_local_date(),
        )
    except Exception:
        logger.exception("Self-service quota query failed.")
        await interaction.followup.send("目前無法讀取配額資訊，請稍後再試。", ephemeral=True)
        return
    is_owner = bool(
        bot.owner_bypass_policy and bot.owner_bypass_policy.is_owner(interaction.user.id)
    )
    owner_note = "\nOwner：使用者範圍配額豁免仍會保留使用紀錄。" if is_owner else ""
    await interaction.followup.send(
        "今日配額（Asia/Taipei）\n"
        f"文字請求：{summary.successful_chat_requests}/{status.chat_requests_per_user}\n"
        f"Input tokens：{summary.input_tokens}/{status.chat_input_tokens_per_user}\n"
        f"Output tokens：{summary.output_tokens}/{status.chat_output_tokens_per_user}\n"
        f"圖片：{summary.successful_images}/{status.user_images_per_day}\n"
        f"Web Search：{summary.search_requests} 次\n"
        f"GPT Premium：{summary.gpt_requests} 次"
        f"{owner_note}",
        ephemeral=True,
    )


@bot.tree.command(name="health", description="Show safe application health metadata.")
async def health(interaction: discord.Interaction) -> None:
    guard = bot.admin_guard
    handler = bot.admin_observability_handler
    if guard is None or handler is None:
        await send_ephemeral(interaction, "管理操作失敗，請查看伺服器日誌。")
        return
    if not await guard.authorize(interaction, "health"):
        return
    snapshot = await handler.health()
    memory = snapshot.memory_status
    memory_suffix = (
        f" | memory_enabled={memory.enabled} initialized={memory.initialized} "
        f"loaded_contexts={memory.loaded_context_count} "
        f"last_load={_safe_datetime(memory.last_successful_load_at_utc)} "
        f"last_write={_safe_datetime(memory.last_successful_write_at_utc)} "
        f"last_failure={_safe_datetime(memory.last_failure_at_utc)} "
        f"last_error={_safe_category(memory.last_error_category)}"
    )
    overall = (
        f"Draining{memory_suffix}"
        if snapshot.application_state is ApplicationState.DRAINING
        else f"Ready{memory_suffix}"
        if snapshot.ready and not snapshot.degraded
        else f"Degraded{memory_suffix}"
    )
    await send_ephemeral(
        interaction,
        "Overall："
        f"{overall}\nUptime：{snapshot.uptime_seconds}s\n"
        f"Discord：connected={snapshot.discord_status.connected}, ready={snapshot.discord_status.ready}\n"
        f"Usage database：initialized={snapshot.database_status.initialized}\n"
        "DeepSeek V4 Flash："
        f"initialized={snapshot.deepseek_status.initialized}, "
        f"last_success={_safe_datetime(snapshot.deepseek_status.last_success_at_utc)}, "
        f"last_failure={_safe_datetime(snapshot.deepseek_status.last_failure_at_utc)}, "
        f"last_error={_safe_category(snapshot.deepseek_status.last_error_category)}\n"
        "Qwen3.7 Flash："
        f"initialized={snapshot.qwen_status.initialized}, "
        f"last_success={_safe_datetime(snapshot.qwen_status.last_success_at_utc)}, "
        f"last_failure={_safe_datetime(snapshot.qwen_status.last_failure_at_utc)}, "
        f"last_error={_safe_category(snapshot.qwen_status.last_error_category)}\n"
        "GPT Premium："
        f"enabled={snapshot.openai_gpt_status.enabled}, "
        f"initialized={snapshot.openai_gpt_status.initialized}, "
        f"last_success={_safe_datetime(snapshot.openai_gpt_status.last_success_at_utc)}, "
        f"last_failure={_safe_datetime(snapshot.openai_gpt_status.last_failure_at_utc)}, "
        f"last_error={_safe_category(snapshot.openai_gpt_status.last_error_category)}\n"
        f"Active requests：{snapshot.active_requests}\n"
        f"Rate limits：{'enabled' if snapshot.rate_limits_enabled else 'disabled'}\n"
        "Quota subsystem："
        f"{'healthy' if snapshot.reservation_subsystem_healthy else 'degraded'}\n"
        "Search："
        f"enabled={snapshot.search_status.enabled}, "
        f"policy_initialized={snapshot.search_status.policy_initialized}, "
        f"provider_configured={snapshot.search_status.provider_configured}, "
        f"provider_name={snapshot.search_status.provider_name or 'none'}, "
        f"provider_initialized={snapshot.search_status.provider_initialized}, "
        f"fake_provider_active={snapshot.search_status.fake_provider_active}\n"
        "Page Fetch："
        f"enabled={snapshot.page_fetch_status.enabled}, "
        f"initialized={snapshot.page_fetch_status.initialized}, "
        f"active_fetches={snapshot.page_fetch_status.active_fetches}, "
        f"recent_success_count={snapshot.page_fetch_status.recent_success_count}, "
        f"recent_failure_count={snapshot.page_fetch_status.recent_failure_count}\n"
        "Image Research\n"
        f"enabled={snapshot.image_research_status.enabled}, "
        f"initialized={snapshot.image_research_status.initialized}, "
        f"active_requests={snapshot.image_research_status.active_requests}, "
        f"confirmed_count={snapshot.image_research_status.confirmed_count}, "
        f"ambiguous_count={snapshot.image_research_status.ambiguous_count}, "
        f"insufficient_count={snapshot.image_research_status.insufficient_count}, "
        f"conflicting_count={snapshot.image_research_status.conflicting_count}\n"
        f"Readiness reasons：{', '.join(snapshot.reasons) if snapshot.reasons else 'none'}",
    )


@bot.tree.command(name="version", description="Show safe runtime version information.")
async def version(interaction: discord.Interaction) -> None:
    guard = bot.admin_guard
    handler = bot.admin_observability_handler
    if guard is None or handler is None:
        await send_ephemeral(interaction, "管理操作失敗，請查看伺服器日誌。")
        return
    if not await guard.authorize(interaction, "version"):
        return
    try:
        info = await handler.version()
    except Exception as error:
        logger.exception("Version query failed error_type=%s.", type(error).__name__)
        await send_ephemeral(interaction, "管理操作失敗，請查看伺服器日誌。")
        return
    await send_ephemeral(
        interaction,
        f"Bot version：{info.bot_version}\nGit：{info.git_commit}\n"
        f"Build timestamp：{info.build_timestamp_utc or 'unavailable'}\n"
        f"Python：{info.python_version}\nOS：{info.platform_name}\n"
        f"Config schema：{info.config_schema_version}\n"
        f"Usage DB schema：{info.usage_db_schema_version}\n"
        f"Text model：{info.text_model}\nVision model：{info.vision_model}\n"
        f"Process uptime：{info.uptime_seconds}s",
    )


@bot.tree.command(name="recent_errors", description="Show safe aggregated recent errors.")
@app_commands.describe(hours="One through 24 hours; defaults to one hour.")
async def recent_errors(interaction: discord.Interaction, hours: int = 1) -> None:
    guard = bot.admin_guard
    handler = bot.admin_observability_handler
    if guard is None or handler is None:
        await send_ephemeral(interaction, "管理操作失敗，請查看伺服器日誌。")
        return
    if not await guard.authorize(interaction, "recent_errors"):
        return
    try:
        summaries = await handler.recent_errors(hours=hours)
    except InvalidRecentErrorHoursError:
        await send_ephemeral(interaction, "hours 必須介於 1 至 24。")
        return
    if not summaries:
        await send_ephemeral(interaction, f"最近 {hours} 小時沒有記錄的錯誤。")
        return
    await send_ephemeral(
        interaction,
        "\n".join(
            f"{summary.category.value}: {summary.count} "
            f"(last={_safe_datetime(summary.last_occurred_at_utc)})"
            for summary in summaries
        ),
    )


@bot.tree.command(name="usage_cleanup", description="Preview or perform retention cleanup.")
@app_commands.describe(confirm="False previews only; true performs the configured cleanup.")
async def usage_cleanup(interaction: discord.Interaction, confirm: bool = False) -> None:
    guard = bot.admin_guard
    handler = bot.admin_usage_handler
    if guard is None or handler is None:
        await send_ephemeral(interaction, "管理操作失敗，請查看伺服器日誌。")
        return
    if not await guard.authorize(interaction, "usage_cleanup"):
        return
    await interaction.response.defer(ephemeral=True)
    try:
        count, deleted = await handler.cleanup(confirm=confirm)
    except Exception:
        logger.exception("Usage cleanup failed.")
        await send_ephemeral(interaction, "管理操作失敗，請查看伺服器日誌。")
        return
    logger.info(
        "Usage cleanup audit requester_user_id=%s guild_id=%s confirmed=%s deleted_event_count=%d.",
        interaction.user.id,
        interaction.guild_id,
        confirm,
        count,
    )
    await send_ephemeral(
        interaction,
        f"已刪除 {count} 筆過期 Usage 資料。"
        if deleted
        else f"預覽：依目前 retention 設定可刪除 {count} 筆過期 Usage 資料；confirm=true 才會執行。",
    )


def _context_key_hash(key: object) -> str:
    """Create a compact log-safe identifier without retaining message contents."""
    return hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:12]


def _safe_datetime(value: object) -> str:
    """Render health timestamps only; no user-derived value reaches this helper."""
    return value.isoformat() if hasattr(value, "isoformat") else "never"


def _safe_category(value: object) -> str:
    return getattr(value, "value", None) or "none"


def _truncate_discord_output(value: str) -> str:
    """Keep owner-only trace summaries inside one ephemeral Discord response."""
    return value if len(value) <= 1_900 else value[:1_899] + "…"


async def run_bot() -> int:
    # Startup validation itself is local-only.  Use the production-safe default
    # until the validated configured log level is available.
    configure_logging(level="INFO")
    if not DISCORD_TOKEN:
        raise RuntimeError("Required environment variable is missing: DISCORD_TOKEN.")

    settings = await bot.validate_startup()
    configure_logging(level=settings.operations.log_level)
    loop = asyncio.get_running_loop()
    install_shutdown_signal_handlers(loop, bot.close)
    try:
        async with bot:
            await bot.start(DISCORD_TOKEN)
    except asyncio.CancelledError:
        await bot.close()
        raise
    return bot.process_exit_code


def main() -> int:
    return asyncio.run(run_bot())


if __name__ == "__main__":
    raise SystemExit(main())
