"""Tests for distinct provider semaphores and reliable release."""

import asyncio
import unittest

from services.llm.base import LLMProvider, LLMRequest, ProviderCapabilities
from services.llm.content import MultimodalMessage, TextContent
from services.usage.models import LLMResult, ProviderUsage
from services.usage.provider_concurrency import (
    ProviderConcurrencyLimiter,
    ProviderConcurrencyLimits,
    ProviderQueueTimeoutError,
)


class BlockingProvider(LLMProvider):
    capabilities = ProviderCapabilities(True, False, None, frozenset())

    def __init__(self, started: asyncio.Event, release: asyncio.Event) -> None:
        self.started = started
        self.release = release

    async def generate_request(self, request: LLMRequest) -> LLMResult:
        self.started.set()
        await self.release.wait()
        usage = ProviderUsage("deepseek", "test", 1, 1, 2, None, 0, True)
        return LLMResult("ok", "deepseek", "test", usage, "stop", 1)


class ProviderConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    async def test_provider_limits_are_separate_and_queue_timeout_releases_slot(self) -> None:
        limiter = ProviderConcurrencyLimiter(ProviderConcurrencyLimits(1, 1))
        started = asyncio.Event()
        release = asyncio.Event()
        provider = BlockingProvider(started, release)
        request = LLMRequest(
            None, (), MultimodalMessage("user", (TextContent("x"),))
        )
        first = asyncio.create_task(
            limiter.generate("deepseek", provider, request, queue_timeout_seconds=1)
        )
        await started.wait()
        with self.assertRaises(ProviderQueueTimeoutError):
            await limiter.generate("deepseek", provider, request, queue_timeout_seconds=0.01)
        # Qwen uses a different semaphore and can start while DeepSeek is busy.
        qwen_started = asyncio.Event()
        qwen_release = asyncio.Event()
        qwen = BlockingProvider(qwen_started, qwen_release)
        qwen_task = asyncio.create_task(
            limiter.generate("qwen_vision", qwen, request, queue_timeout_seconds=1)
        )
        await qwen_started.wait()
        release.set()
        qwen_release.set()
        self.assertEqual((await first).text, "ok")
        self.assertEqual((await qwen_task).text, "ok")

    async def test_character_and_assistant_text_share_the_qwen_text_limit(self) -> None:
        limiter = ProviderConcurrencyLimiter(
            ProviderConcurrencyLimits(1, 1, qwen_text_max_concurrent=1)
        )
        assistant_started = asyncio.Event()
        assistant_release = asyncio.Event()
        assistant = BlockingProvider(assistant_started, assistant_release)
        request = LLMRequest(
            None, (), MultimodalMessage("user", (TextContent("x"),))
        )
        assistant_task = asyncio.create_task(
            limiter.generate("qwen_text", assistant, request, queue_timeout_seconds=1)
        )
        await assistant_started.wait()

        character = BlockingProvider(asyncio.Event(), asyncio.Event())
        with self.assertRaises(ProviderQueueTimeoutError):
            await limiter.generate(
                "qwen_character", character, request, queue_timeout_seconds=0.01
            )

        assistant_release.set()
        self.assertEqual((await assistant_task).text, "ok")


if __name__ == "__main__":
    unittest.main()
