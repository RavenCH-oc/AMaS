"""Deterministic modality-only routing between configured LLM providers."""

import logging
from dataclasses import dataclass
from enum import Enum

from .base import LLMProvider, LLMRequest


logger = logging.getLogger(__name__)


class ProviderRouteReason(str, Enum):
    """The only deterministic route reasons supported in this phase."""

    TEXT_ONLY = "text_only"
    CHARACTER_TEXT_MODE = "character_text_mode"
    IMAGE_PRESENT = "image_present"
    EXPLICIT_PREMIUM_COMMAND = "explicit_premium_command"


class ProviderIntent(str, Enum):
    """An explicit command intent; regular chat always uses ``DEFAULT``."""

    DEFAULT = "default"
    PREMIUM_GPT = "premium_gpt"


class ProviderRouterConfigurationError(RuntimeError):
    """Configured providers cannot satisfy the requested deterministic route."""


@dataclass(frozen=True, slots=True)
class ProviderRouteResult:
    """The selected provider and safe routing metadata for one request."""

    provider: LLMProvider
    provider_name: str
    reason: ProviderRouteReason


class ProviderRouter:
    """Route text to the configured provider and images to Qwen without fallback."""

    def __init__(
        self,
        *,
        deepseek_provider: LLMProvider,
        qwen_text_provider: LLMProvider | None = None,
        qwen_character_provider: LLMProvider | None = None,
        qwen_vision_provider: LLMProvider,
        text_provider_name: str = "deepseek",
        openai_gpt_provider: LLMProvider | None = None,
        openai_gpt_enabled: bool = False,
    ) -> None:
        self._deepseek_provider = deepseek_provider
        self._qwen_text_provider = qwen_text_provider
        self._qwen_character_provider = qwen_character_provider
        self._qwen_vision_provider = qwen_vision_provider
        if text_provider_name not in {"deepseek", "qwen_text"}:
            raise ProviderRouterConfigurationError(
                "Configured text provider is not supported."
            )
        if text_provider_name == "qwen_text" and qwen_text_provider is None:
            raise ProviderRouterConfigurationError(
                "Configured Qwen text provider is unavailable."
            )
        self._text_provider_name = text_provider_name
        self._openai_gpt_provider = openai_gpt_provider
        self._openai_gpt_enabled = openai_gpt_enabled

    @property
    def character_provider_available(self) -> bool:
        """Whether the independently configured Character provider was constructed."""
        return self._qwen_character_provider is not None

    def route_character_text(self, request: LLMRequest) -> ProviderRouteResult:
        """Select Character for a pre-qualified text final-synthesis request.

        ``route()`` remains the authoritative modality and explicit-premium router.
        ChatService calls this narrow method only after it has excluded images and
        explicit non-default provider intents. The request may include application-
        provided Search evidence; this provider never performs retrieval itself.
        """
        if request.images:
            raise ProviderRouterConfigurationError(
                "Character mode cannot route image requests."
            )
        provider = self._qwen_character_provider
        if provider is None:
            raise ProviderRouterConfigurationError(
                "Configured Qwen Character provider is unavailable."
            )
        if not provider.capabilities.supports_text:
            raise ProviderRouterConfigurationError(
                "Configured Qwen Character provider does not support text."
            )
        result = ProviderRouteResult(
            provider=provider,
            provider_name="qwen_character",
            reason=ProviderRouteReason.CHARACTER_TEXT_MODE,
        )
        logger.info(
            "Provider route selected selected_provider=%s route_reason=%s multimodal_request=false",
            result.provider_name,
            result.reason.value,
        )
        return result

    def route(
        self, request: LLMRequest, intent: ProviderIntent = ProviderIntent.DEFAULT
    ) -> ProviderRouteResult:
        """Select exactly one provider based only on whether current images exist."""
        if intent is ProviderIntent.PREMIUM_GPT:
            provider = self._openai_gpt_provider
            if not self._openai_gpt_enabled or provider is None:
                raise ProviderRouterConfigurationError("GPT Premium is disabled.")
            result = ProviderRouteResult(
                provider=provider,
                provider_name="openai_gpt",
                reason=ProviderRouteReason.EXPLICIT_PREMIUM_COMMAND,
            )
        elif request.images:
            provider = self._qwen_vision_provider
            if not provider.capabilities.supports_images:
                raise ProviderRouterConfigurationError(
                    "Configured Qwen vision provider does not support images."
                )
            result = ProviderRouteResult(
                provider=provider,
                provider_name="qwen_vision",
                reason=ProviderRouteReason.IMAGE_PRESENT,
            )
        else:
            providers = {
                "deepseek": self._deepseek_provider,
                "qwen_text": self._qwen_text_provider,
            }
            provider = providers[self._text_provider_name]
            assert provider is not None
            if not provider.capabilities.supports_text:
                raise ProviderRouterConfigurationError(
                    "Configured text provider does not support text."
                )
            result = ProviderRouteResult(
                provider=provider,
                provider_name=self._text_provider_name,
                reason=ProviderRouteReason.TEXT_ONLY,
            )
        logger.info(
            "Provider route selected selected_provider=%s route_reason=%s multimodal_request=%s",
            result.provider_name,
            result.reason.value,
            bool(request.images),
        )
        return result
