"""Offline tests for the optional GPT Premium provider and deterministic route."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from services.image_input import ImageInput
from services.config_loader import OpenAIGPTSettings
from services.llm.base import ConversationMessage, LLMRequest
from services.llm.content import ImageContent, MultimodalMessage, TextContent
from services.llm.openai_gpt_provider import OpenAIGPTProvider
from services.llm.provider_errors import EmptyProviderResponseError
from services.llm.provider_errors import ProviderAuthenticationError
from services.llm.provider_router import (
    ProviderIntent,
    ProviderRouteReason,
    ProviderRouter,
    ProviderRouterConfigurationError,
)
from services.llm.mock_multimodal import MockMultimodalLLMProvider


class _Completions:
    def __init__(self, completion: object) -> None:
        self.completion = completion
        self.calls: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return self.completion


class _Client:
    def __init__(self, completion: object) -> None:
        self.chat = SimpleNamespace(completions=_Completions(completion))


class _RaisingCompletions:
    async def create(self, **kwargs: object) -> object:
        raise _FakeSDKError("never logged")


class _FakeSDKError(Exception):
    pass


def _completion(content: str = "premium response") -> object:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
        usage=SimpleNamespace(
            prompt_tokens=11,
            completion_tokens=7,
            total_tokens=18,
            prompt_tokens_details=SimpleNamespace(cached_tokens=2),
        ),
    )


class OpenAIGPTProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_builds_one_gpt55_non_streaming_request_without_source_metadata(self) -> None:
        client = _Client(_completion())
        provider = OpenAIGPTProvider(client=client)
        image = ImageInput(
            filename="private.png",
            media_type="image/png",
            data=b"\x89PNG\r\n\x1a\nbytes",
            source_message_id=44,
            source_author_id=55,
            source_attachment_id=66,
        )
        request = LLMRequest(
            system_prompt="system",
            conversation_messages=(ConversationMessage("assistant", "history"),),
            user_message=MultimodalMessage(
                role="user", parts=(ImageContent(image), TextContent("current"))
            ),
        )

        result = await provider.generate_request(request)

        call = client.chat.completions.calls[0]
        self.assertEqual(call["model"], "gpt-5.5")
        self.assertFalse(call["stream"])
        self.assertEqual(call["max_completion_tokens"], 1200)
        self.assertEqual(call["reasoning_effort"], "medium")
        messages = call["messages"]
        assert isinstance(messages, list)
        self.assertEqual(messages[0], {"role": "system", "content": "system"})
        self.assertEqual(messages[1], {"role": "assistant", "content": "history"})
        current = messages[-1]["content"]
        assert isinstance(current, list)
        self.assertTrue(current[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(current[-1], {"type": "text", "text": "current"})
        self.assertNotIn("private.png", repr(messages))
        self.assertNotIn("44", repr(messages))
        self.assertEqual(result.text, "premium response")
        self.assertEqual(result.usage.cached_input_tokens, 2)

    async def test_empty_content_is_a_sanitized_error(self) -> None:
        provider = OpenAIGPTProvider(client=_Client(_completion("   ")))
        with self.assertRaises(EmptyProviderResponseError):
            await provider.generate(user_message="hello")

    async def test_disabled_settings_do_not_construct_a_client(self) -> None:
        settings = OpenAIGPTSettings(
            enabled=False, model="gpt-5.5", base_url="https://api.openai.com/v1",
            timeout_seconds=180, max_retries=0, max_output_tokens=1200,
            reasoning_effort="medium", max_images_per_request=4,
            max_raw_image_bytes=7_000_000, max_total_raw_image_bytes=16_000_000,
        )
        with self.assertRaises(ValueError):
            OpenAIGPTProvider.from_environment(settings)

    async def test_sdk_authentication_error_is_sanitized_without_key_logging(self) -> None:
        client = SimpleNamespace(chat=SimpleNamespace(completions=_RaisingCompletions()))
        provider = OpenAIGPTProvider(client=client)
        with patch("services.llm.openai_gpt_provider.AuthenticationError", _FakeSDKError):
            with self.assertRaises(ProviderAuthenticationError) as context:
                await provider.generate(user_message="secret input is not logged")
        self.assertNotIn("secret", str(context.exception).lower())

    async def test_explicit_premium_route_never_uses_default_providers(self) -> None:
        deepseek = MockMultimodalLLMProvider()
        qwen = MockMultimodalLLMProvider()
        gpt = OpenAIGPTProvider(client=_Client(_completion()))
        router = ProviderRouter(
            deepseek_provider=deepseek,
            qwen_vision_provider=qwen,
            openai_gpt_provider=gpt,
            openai_gpt_enabled=True,
        )
        route = router.route(
            LLMRequest(None, (), MultimodalMessage("user", (TextContent("x"),))),
            ProviderIntent.PREMIUM_GPT,
        )
        self.assertIs(route.provider, gpt)
        self.assertEqual(route.reason, ProviderRouteReason.EXPLICIT_PREMIUM_COMMAND)
        disabled = ProviderRouter(deepseek_provider=deepseek, qwen_vision_provider=qwen)
        with self.assertRaises(ProviderRouterConfigurationError):
            disabled.route(
                LLMRequest(None, (), MultimodalMessage("user", (TextContent("x"),))),
                ProviderIntent.PREMIUM_GPT,
            )


if __name__ == "__main__":
    unittest.main()
