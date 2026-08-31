"""Validate local configuration and SQLite availability without network calls."""

from collections.abc import Mapping
import logging
from pathlib import Path
from urllib.parse import urlparse

from services.config_loader import BotSettings, ConfigError, load_bot_settings
from services.llm.deepseek import DEEPSEEK_MODEL
from services.memory.sqlite_memory_repository import (
    MemoryRepositoryError,
    SQLiteMemoryRepository,
)
from services.maintenance.file_repository import FileMaintenanceStateRepository
from services.maintenance.repository import MaintenanceRepositoryError
from services.persona.sqlite_resonance_repository import (
    ResonanceRepositoryError,
    SQLiteResonanceRepository,
)
from services.persona.relationship_profile import (
    RelationshipProfileAssetError,
    validate_relationship_profile_assets,
)
from services.prompt_builder import (
    PromptBuilder,
    PromptBuilderError,
    TRUSTED_RUNTIME_PROMPTS,
)
from services.token_estimator import ConservativeTokenEstimator
from services.usage.sqlite_usage_repository import SQLiteUsageRepository, UsageRepositoryError
from services.updater.file_repository import FileUpdateStateRepository
from services.updater.service import UpdateStagingService
from services.updater.file_application_repository import FileUpdateApplicationRepository
from services.updater.models import UpdateError


logger = logging.getLogger(__name__)


class StartupValidationError(RuntimeError):
    """Raised when a required local startup precondition is not satisfied."""


class StartupValidator:
    """Perform deterministic local checks before Discord connects or clients exist."""

    def __init__(
        self,
        *,
        config_path: Path | None = None,
        personality_path: Path | None = None,
        environment: Mapping[str, str] | None = None,
    ) -> None:
        self._config_path = config_path
        self._personality_path = personality_path
        self._environment = environment

    async def validate(self) -> BotSettings:
        """Return validated settings or raise a safe, actionable error."""
        try:
            settings = load_bot_settings(self._config_path)
        except ConfigError as error:
            raise StartupValidationError(f"Configuration validation failed: {error}") from error
        try:
            maintenance_state = FileMaintenanceStateRepository(
                settings.maintenance.state_path
            ).load()
        except (MaintenanceRepositoryError, ValueError) as error:
            raise StartupValidationError(
                "Maintenance state validation failed."
            ) from error
        logger.info(
            "Maintenance state validated active=%s revision=%d.",
            maintenance_state.active,
            maintenance_state.revision,
        )
        try:
            application_repository = FileUpdateApplicationRepository(
                settings.updater.workspace_path / "application"
            )
            update_state = UpdateStagingService(
                settings=settings.updater,
                project_root=Path(__file__).resolve().parents[2],
                repository=FileUpdateStateRepository(settings.updater.workspace_path / "state.json"),
                application_repository=application_repository,
            ).validate_startup()
        except (UpdateError, OSError, ValueError) as error:
            raise StartupValidationError("Updater state validation failed.") from error
        logger.info(
            "update_stage_status=%s update_stage_revision=%d.",
            update_state.status.value,
            update_state.revision,
        )
        try:
            application_journal = FileUpdateApplicationRepository(
                settings.updater.workspace_path / "application"
            ).load_journal()
        except Exception as error:
            raise StartupValidationError("Updater application journal validation failed.") from error
        logger.info(
            "update_application_status=%s update_application_revision=%d.",
            application_journal.status.value,
            application_journal.revision,
        )
        if (
            settings.persona.enabled
            and settings.persona.prompt_version not in TRUSTED_RUNTIME_PROMPTS
        ):
            raise StartupValidationError(
                "Enabled AMaS persona must use the supported runtime prompt version."
            )
        try:
            prompt_builder = PromptBuilder(
                self._personality_path,
                persona_settings=settings.persona,
            )
            token_estimator = ConservativeTokenEstimator()
            integrity_metadata = prompt_builder.validate_runtime_prompt_integrity(token_estimator)
            character_integrity_metadata = (
                prompt_builder.validate_character_prompt_integrity(token_estimator)
            )
            prompt_builder.validate_static_prompt_budget(
                settings.context,
                token_estimator,
                runtime_timezone=settings.runtime.timezone,
            )
            prompt_builder.validate_character_prompt_budget(
                settings.context,
                token_estimator,
                runtime_timezone=settings.runtime.timezone,
            )
            relationship_profile_metadata = validate_relationship_profile_assets(
                token_estimator
            )
        except (PromptBuilderError, RelationshipProfileAssetError) as error:
            raise StartupValidationError(
                "Personality configuration validation failed."
            ) from error
        if integrity_metadata is not None:
            logger.info(
                "AMaS persona prompt validated prompt_version=%s "
                "prompt_character_count=%d prompt_line_count=%d "
                "prompt_estimated_tokens=%d prompt_sha256_prefix=%s persona_enabled=%s.",
                integrity_metadata.prompt_version,
                integrity_metadata.character_count,
                integrity_metadata.line_count,
                integrity_metadata.estimated_tokens,
                integrity_metadata.sha256_prefix,
                integrity_metadata.persona_enabled,
            )
        if character_integrity_metadata is not None:
            logger.info(
                "AMaS Character persona validated prompt_version=%s "
                "prompt_character_count=%d prompt_line_count=%d "
                "prompt_estimated_tokens=%d prompt_sha256_prefix=%s persona_enabled=%s.",
                character_integrity_metadata.prompt_version,
                character_integrity_metadata.character_count,
                character_integrity_metadata.line_count,
                character_integrity_metadata.estimated_tokens,
                character_integrity_metadata.sha256_prefix,
                character_integrity_metadata.persona_enabled,
            )
        logger.info(
            "Relationship Profile V3 assets validated asset_count=%d "
            "minimum_estimated_tokens=%d maximum_estimated_tokens=%d "
            "aggregate_sha256_prefix=%s shared_contract_estimated_tokens=%d "
            "shared_contract_sha256_prefix=%s.",
            relationship_profile_metadata.asset_count,
            relationship_profile_metadata.minimum_estimated_tokens,
            relationship_profile_metadata.maximum_estimated_tokens,
            relationship_profile_metadata.aggregate_sha256[:16],
            relationship_profile_metadata.shared_contract_estimated_tokens,
            relationship_profile_metadata.shared_contract_sha256[:16],
        )
        _validate_provider_configuration(settings)
        environment = self._environment
        if environment is None:
            import os

            environment = os.environ
        for variable_name in _required_environment_variables(settings):
            if not environment.get(variable_name):
                raise StartupValidationError(
                    f"Required environment variable is missing: {variable_name}."
                )
        qwen_base_url = environment.get("QWEN_BASE_URL")
        if not qwen_base_url:
            raise StartupValidationError("Required environment variable is missing: QWEN_BASE_URL.")
        if not _is_https_url(qwen_base_url):
            raise StartupValidationError("QWEN_BASE_URL must be a valid HTTPS URL.")
        if not _is_https_url(settings.providers.deepseek.base_url):
            raise StartupValidationError("DeepSeek base URL must be a valid HTTPS URL.")
        if settings.providers.deepseek.model != DEEPSEEK_MODEL:
            raise StartupValidationError(
                f"DeepSeek model must be {DEEPSEEK_MODEL}."
            )
        repository = SQLiteUsageRepository(settings.usage.database_path)
        try:
            await repository.initialize()
            await repository.schema_version()
        except UsageRepositoryError as error:
            raise StartupValidationError("Usage SQLite database is not writable or migratable.") from error
        finally:
            await repository.aclose()
        if settings.memory.persistence.enabled:
            memory_repository = SQLiteMemoryRepository(
                settings.memory.persistence.database_path
            )
            try:
                await memory_repository.initialize()
                if await memory_repository.quick_check() != "ok":
                    raise MemoryRepositoryError("Memory SQLite quick_check did not return ok.")
                await memory_repository.schema_version()
            except MemoryRepositoryError as error:
                raise StartupValidationError(
                    "Memory SQLite database is not writable, migratable, or healthy."
                ) from error
            finally:
                await memory_repository.aclose()
        if (
            settings.persona.enabled
            and settings.persona.resonance_persistence.enabled
        ):
            database_path = settings.persona.resonance_persistence.database_path
            if database_path is None:
                raise StartupValidationError(
                    "Enabled persona resonance persistence has no database path."
                )
            resonance_repository = SQLiteResonanceRepository(database_path)
            try:
                resonance_repository.initialize()
                resonance_repository.schema_version()
            except ResonanceRepositoryError as error:
                raise StartupValidationError(
                    "Persona resonance SQLite database is not writable or migratable."
                ) from error
            finally:
                resonance_repository.close()
        if settings.persona.resonance_signal_detection.enabled:
            if not settings.persona.enabled:
                raise StartupValidationError(
                    "Enabled resonance signal detection requires an enabled persona."
                )
            if not settings.persona.resonance_persistence.enabled:
                raise StartupValidationError(
                    "Enabled resonance signal detection requires resonance persistence."
                )
            if not settings.persona.resonance_warning_state.enabled:
                raise StartupValidationError(
                    "Enabled resonance signal detection requires warning state."
                )
        if settings.persona.resonance_warning_state.enabled:
            if not settings.persona.enabled:
                raise StartupValidationError(
                    "Enabled resonance warning state requires an enabled persona."
                )
            if not settings.persona.resonance_persistence.enabled:
                raise StartupValidationError(
                    "Enabled resonance warning state requires resonance persistence."
                )
        if settings.persona.resonance_relationship_evaluation.enabled:
            if not settings.persona.enabled:
                raise StartupValidationError(
                    "Enabled relationship evaluation requires an enabled persona."
                )
            if not settings.persona.resonance_persistence.enabled:
                raise StartupValidationError(
                    "Enabled relationship evaluation requires resonance persistence."
                )
            if (
                not settings.persona.resonance_policy.enabled
                or settings.persona.resonance_policy.mode not in {"dry_run", "apply"}
            ):
                raise StartupValidationError(
                    "Enabled relationship observer requires an enabled dry-run or apply resonance policy."
                )
        if (
            settings.persona.relationship_behavior_v2.enabled
            and not settings.persona.enabled
        ):
            raise StartupValidationError(
                "Enabled relationship behavior V2 requires an enabled persona."
            )
        if settings.persona.resonance_interpersonal_shadow.enabled and not settings.persona.enabled:
            raise StartupValidationError(
                "Enabled interpersonal shadow requires an enabled persona."
            )
        if settings.persona.resonance_interpersonal_mutation.enabled:
            if not settings.persona.enabled:
                raise StartupValidationError(
                    "Enabled interpersonal mutation requires an enabled persona."
                )
            if not settings.persona.resonance_interpersonal_shadow.enabled:
                raise StartupValidationError(
                    "Enabled interpersonal mutation requires enabled interpersonal shadow."
                )
            if not settings.persona.resonance_persistence.enabled:
                raise StartupValidationError(
                    "Enabled interpersonal mutation requires resonance persistence."
                )
            if (
                not settings.persona.resonance_policy.enabled
                or settings.persona.resonance_policy.mode != "apply"
            ):
                raise StartupValidationError(
                    "Enabled interpersonal mutation requires an enabled apply resonance policy."
                )
        _warn_if_usage_pricing_is_unconfigured(settings)
        return settings


def _is_https_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme == "https" and bool(parsed.netloc)


def _required_environment_variables(settings: BotSettings) -> tuple[str, ...]:
    """Return only secrets for providers that startup will actually construct."""
    required = ["DISCORD_TOKEN", "DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY"]
    if settings.providers.openai_gpt.enabled:
        required.append("OPENAI_API_KEY")
    if settings.search.external_text_research_enabled:
        required.append("GEMINI_API_KEY")
    provider = settings.search.provider
    if (
        settings.search.enabled
        and provider is not None
        and provider.enabled
        and provider.provider_type == "brave"
    ):
        required.append("BRAVE_SEARCH_API_KEY")
    return tuple(required)


def _validate_provider_configuration(settings: BotSettings) -> None:
    """Fail on disabled-provider routes before any unrelated secret lookup."""
    routing = settings.routing
    if (
        routing.text_provider == "openai_gpt"
        or routing.image_provider == "openai_gpt"
    ) and not settings.providers.openai_gpt.enabled:
        raise StartupValidationError(
            "Configuration conflict: routing selects openai_gpt but "
            "providers.openai_gpt.enabled is false."
        )


def _warn_if_usage_pricing_is_unconfigured(settings: BotSettings) -> None:
    """Warn once at startup instead of manufacturing a cost estimate from zeroes."""
    missing = tuple(
        provider_name
        for provider_name, pricing in (
            ("deepseek", settings.usage.pricing.deepseek),
            ("qwen_text", settings.usage.pricing.qwen_text),
            ("qwen_vision", settings.usage.pricing.qwen_vision),
        )
        if not pricing.configured
    )
    if missing:
        logger.warning(
            "Usage pricing is not configured providers=%s; estimated costs for "
            "those providers are unavailable until non-zero manual pricing is set.",
            ",".join(missing),
        )
