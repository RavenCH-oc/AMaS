"""Offline integration tests for the isolated GPT Premium ChatService intent."""

import unittest
from types import SimpleNamespace

from services.chat_service import ChatRequest, ChatService
from services.context_key_factory import ContextKeyFactory
from services.context_manager import ContextManager
from services.context_scope import ContextScope
from services.conversation_formatter import ConversationFormatter
from services.discord_identity import DiscordUserIdentity
from services.llm.base import LLMProvider, LLMRequest, ProviderCapabilities
from services.llm.provider_errors import ProviderServerError
from services.llm.provider_router import ProviderIntent, ProviderRouter
from services.prompt_budget import PromptBudgetManager
from services.prompt_builder import PromptBuilder
from services.summary_coordinator import SummaryOutcome
from services.token_estimator import ConservativeTokenEstimator
from services.config_loader import ContextSettings
from services.usage.models import LLMResult, ProviderUsage


class _Provider(LLMProvider):
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.requests: list[LLMRequest] = []

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(True, True, 4, frozenset({"image/png"}))

    async def generate_request(self, request: LLMRequest) -> LLMResult:
        self.requests.append(request)
        if self.fail:
            raise ProviderServerError("offline fake failure")
        return LLMResult(
            "GPT answer", "openai_gpt", "gpt-5.5",
            ProviderUsage("openai_gpt", "gpt-5.5", 3, 2, 5, 0, len(request.images), True),
            "stop", 1,
        )


class _SummaryDouble:
    def __init__(self) -> None:
        self.calls = 0

    async def maybe_summarize(self, key: object) -> SummaryOutcome:
        self.calls += 1
        return SummaryOutcome(False, False)


class GPTPremiumChatTests(unittest.IsolatedAsyncioTestCase):
    def _service(self, provider: _Provider, summary: _SummaryDouble) -> tuple[ChatService, ContextManager]:
        context = ContextManager(max_messages=20)
        router = ProviderRouter(
            deepseek_provider=_Provider(),
            qwen_vision_provider=_Provider(),
            openai_gpt_provider=provider,
            openai_gpt_enabled=True,
        )
        settings = ContextSettings(20, 12000, 2000, 4000, 6000, 1000, 6)
        return (
            ChatService(
                router, PromptBuilder(), context,
                PromptBudgetManager(settings, ConservativeTokenEstimator()), summary,
                ContextKeyFactory(ContextScope.CHANNEL), ConversationFormatter(),
            ),
            context,
        )

    def _request(self, service: ChatService) -> ChatRequest:
        identity = DiscordUserIdentity(10, "owner", "<@10>")
        return ChatRequest(
            conversation_key=service.context_key_factory.create(
                guild_id=1, channel_id=2, identity=identity
            ),
            user_identity=identity,
            raw_user_message="premium question",
            provider_intent=ProviderIntent.PREMIUM_GPT,
        )

    async def test_premium_uses_gpt_and_saves_only_successful_text_exchange(self) -> None:
        provider, summary = _Provider(), _SummaryDouble()
        service, context = self._service(provider, summary)
        request = self._request(service)
        result = await service.chat(request)
        self.assertEqual(result.response_text, "GPT answer")
        self.assertEqual(len(provider.requests), 1)
        self.assertEqual(summary.calls, 0, "Premium must not trigger a DeepSeek summary call")
        history = await context.get_messages(request.conversation_key)
        self.assertEqual(tuple(item.content for item in history), ("premium question", "GPT answer"))

    async def test_gpt_failure_does_not_mutate_context(self) -> None:
        provider, summary = _Provider(fail=True), _SummaryDouble()
        service, context = self._service(provider, summary)
        request = self._request(service)
        with self.assertRaises(Exception):
            await service.chat(request)
        self.assertEqual(await context.get_messages(request.conversation_key), ())
        self.assertEqual(summary.calls, 0)


if __name__ == "__main__":
    unittest.main()
