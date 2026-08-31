"""Fixed, per-provider asynchronous API concurrency limits."""

import asyncio
import time
from dataclasses import dataclass

from services.llm.base import LLMProvider, LLMRequest
from services.usage.models import LLMResult


class ProviderQueueTimeoutError(RuntimeError):
    """Raised when an API slot cannot be acquired inside the chat timeout."""


@dataclass(frozen=True, slots=True)
class ProviderConcurrencyLimits:
    """Validated composition-root limits for independent provider identities."""

    deepseek_max_concurrent: int
    qwen_max_concurrent: int
    openai_gpt_max_concurrent: int = 1
    qwen_text_max_concurrent: int = 4

    def __post_init__(self) -> None:
        for value in (
            self.deepseek_max_concurrent,
            self.qwen_max_concurrent,
            self.openai_gpt_max_concurrent,
            self.qwen_text_max_concurrent,
        ):
            if type(value) is not int or value <= 0:
                raise ValueError("Provider concurrency limits must be positive integers.")


class ProviderConcurrencyLimiter:
    """Own one reusable semaphore per operational provider identity."""

    def __init__(self, limits: ProviderConcurrencyLimits) -> None:
        qwen_text_semaphore = asyncio.Semaphore(limits.qwen_text_max_concurrent)
        self._semaphores = {
            "deepseek": asyncio.Semaphore(limits.deepseek_max_concurrent),
            "qwen_text": qwen_text_semaphore,
            # Assistant and Character are two Qwen text modes, not two independent
            # concurrency allowances.  They deliberately share the established cap.
            "qwen_character": qwen_text_semaphore,
            "qwen_vision": asyncio.Semaphore(limits.qwen_max_concurrent),
            "openai_gpt": asyncio.Semaphore(limits.openai_gpt_max_concurrent),
        }

    async def generate(
        self,
        provider_name: str,
        provider: LLMProvider,
        request: LLMRequest,
        *,
        queue_timeout_seconds: float,
    ) -> LLMResult:
        """Hold only the provider call within a provider-specific semaphore."""
        if queue_timeout_seconds <= 0:
            raise ValueError("queue_timeout_seconds must be positive.")
        semaphore = self._semaphores.get(provider_name)
        if semaphore is None:
            raise ValueError(f"Unsupported provider concurrency key: {provider_name}")
        started_at = time.monotonic()
        try:
            await asyncio.wait_for(semaphore.acquire(), timeout=queue_timeout_seconds)
        except asyncio.TimeoutError as error:
            raise ProviderQueueTimeoutError("Provider queue wait timed out.") from error
        try:
            remaining_seconds = queue_timeout_seconds - (time.monotonic() - started_at)
            if remaining_seconds <= 0:
                raise asyncio.TimeoutError
            return await asyncio.wait_for(
                provider.generate_request(request), timeout=remaining_seconds
            )
        finally:
            semaphore.release()
