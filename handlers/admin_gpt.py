"""Content-free status data for the guarded GPT Premium administrative command."""

from dataclasses import dataclass

from services.config_loader import GPTPremiumSettings, OpenAIGPTSettings
from services.observability.health_registry import ProviderHealth


@dataclass(frozen=True, slots=True)
class GPTStatus:
    enabled: bool
    model: str
    cooldown_hours: int
    user_requests_per_day: int
    guild_requests_per_day: int
    allow_images: bool
    initialized: bool
    last_failure_category: str | None


class AdminGPTHandler:
    """Return approved metadata only; it has no SDK client or credential access."""

    def __init__(self, settings: OpenAIGPTSettings, premium: GPTPremiumSettings) -> None:
        self._settings = settings
        self._premium = premium

    def status(self, provider_health: ProviderHealth) -> GPTStatus:
        return GPTStatus(
            enabled=self._settings.enabled,
            model=self._settings.model,
            cooldown_hours=self._premium.cooldown_hours,
            user_requests_per_day=self._premium.user_requests_per_day,
            guild_requests_per_day=self._premium.guild_requests_per_day,
            allow_images=self._premium.allow_images,
            initialized=provider_health.initialized,
            last_failure_category=(
                provider_health.last_error_category.value
                if provider_health.last_error_category is not None
                else None
            ),
        )
