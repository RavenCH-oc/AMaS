"""Network-free contract tests for the isolated Qwen Character provider."""

from __future__ import annotations

import asyncio
import httpx
import unittest
from dataclasses import dataclass
from types import SimpleNamespace

from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    PermissionDeniedError,
    RateLimitError,
)

from services.config_loader import (
    QwenCharacterSettings,
    QwenTextSettings,
    QwenVisionSettings,
)
from services.image_input import ImageInput
from services.llm.base import (
    ConversationMessage,
    LLMRequest,
    UnsupportedModalityError,
)
from services.llm.content import ImageContent, MultimodalMessage, TextContent
from services.llm.provider_errors import (
    EmptyProviderResponseError,
    ProviderAuthenticationError,
    ProviderBadRequestError,
    ProviderConnectionError,
    ProviderPermissionError,
    ProviderRateLimitError,
    ProviderResponseSchemaError,
    ProviderServerError,
    ProviderTimeoutError,
)
from services.llm.provider_router import ProviderRouter
from services.llm.qwen_character_provider import QwenCharacterProvider
from services.llm.qwen_errors import QwenConfigurationError
from services.llm.qwen_runtime import build_qwen_operational_providers
from services.llm.qwen_text_provider import QwenTextProvider
from services.llm.qwen_vision_provider import QwenVisionProvider


class FakeCompletions:
    def __init__(
        self,
        response: object | None = None,
        error: BaseException | None = None,
    ) -> None:
        self.requests: list[dict[str, object]] = []
        self._response = response
        self._error = error

    async def create(self, **kwargs: object) -> object:
        self.requests.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._response


class FakeClient:
    def __init__(self, completions: FakeCompletions) -> None:
        self.chat = SimpleNamespace(completions=completions)


def image() -> ImageInput:
    return ImageInput(
        filename="image.png",
        media_type="image/png",
        data=b"image-bytes",
        source_message_id=1,
        source_author_id=2,
        source_attachment_id=3,
    )


def request(
    *,
    with_image: bool = False,
    model_config: dict[str, object] | None = None,
) -> LLMRequest:
    parts = (TextContent("current message"),)
    if with_image:
        parts = (*parts, ImageContent(image()))
    return LLMRequest(
        system_prompt="synthetic system authority",
        conversation_messages=(
            ConversationMessage(role="user", content="prior user turn"),
            ConversationMessage(role="assistant", content="prior assistant turn"),
        ),
        user_message=MultimodalMessage(role="user", parts=parts),
        model_config=model_config,
    )


def character_settings(**overrides: object) -> QwenCharacterSettings:
    values: dict[str, object] = {
        "enabled": True,
        "model": "qwen-plus-character",
        "temperature": 0.70,
        "timeout_seconds": 45.0,
        "max_retries": 0,
        "max_output_tokens": 1200,
    }
    values.update(overrides)
    return QwenCharacterSettings(**values)  # type: ignore[arg-type]


def character_provider(
    completions: FakeCompletions,
    **overrides: object,
) -> QwenCharacterProvider:
    values: dict[str, object] = {
        "client": FakeClient(completions),
        "model": "qwen-plus-character",
        "temperature": 0.70,
        "timeout_seconds": 45.0,
        "max_output_tokens": 1200,
    }
    values.update(overrides)
    return QwenCharacterProvider(**values)  # type: ignore[arg-type]


def text_settings() -> QwenTextSettings:
    return QwenTextSettings(
        model="qwen3.7-flash",
        timeout_seconds=45.0,
        max_retries=0,
        enable_thinking=False,
        max_output_tokens=1200,
    )


def vision_settings() -> QwenVisionSettings:
    return QwenVisionSettings(
        model="qwen3.7-flash",
        timeout_seconds=90.0,
        max_retries=0,
        enable_thinking=False,
        thinking_budget=8192,
        max_output_tokens=640,
        max_images_per_request=4,
        max_raw_image_bytes=7_000_000,
        max_total_raw_image_bytes=16_000_000,
    )


class QwenCharacterProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_preserves_text_contract_and_omits_thinking_tools_and_images(
        self,
    ) -> None:
        completions = FakeCompletions(
            response=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="character reply"))],
                usage=SimpleNamespace(
                    prompt_tokens=12,
                    completion_tokens=4,
                    total_tokens=16,
                ),
            )
        )

        result = await character_provider(completions).generate_request(
            request(model_config={"max_tokens": 640, "request_timeout_seconds": 12})
        )

        self.assertEqual(result.text, "character reply")
        self.assertEqual(result.provider_name, "qwen_character")
        self.assertEqual(result.model_name, "qwen-plus-character")
        self.assertTrue(result.usage.usage_available)
        self.assertEqual(result.usage.input_tokens, 12)
        self.assertEqual(result.usage.output_tokens, 4)
        self.assertEqual(result.usage.image_count, 0)
        sent = completions.requests[0]
        self.assertEqual(sent["model"], "qwen-plus-character")
        self.assertEqual(sent["stream"], False)
        self.assertEqual(sent["timeout"], 12.0)
        self.assertEqual(sent["max_tokens"], 640)
        self.assertEqual(sent["temperature"], 0.70)
        self.assertNotIn("top_p", sent)
        self.assertNotIn("thinking", sent)
        self.assertNotIn("enable_thinking", sent)
        self.assertNotIn("extra_body", sent)
        self.assertNotIn("tools", sent)
        self.assertNotIn("tool_choice", sent)
        self.assertNotIn("parallel_tool_calls", sent)
        messages = sent["messages"]
        assert isinstance(messages, list)
        self.assertEqual(messages[0], {"role": "system", "content": "synthetic system authority"})
        self.assertEqual(messages[1], {"role": "user", "content": "prior user turn"})
        self.assertEqual(messages[2], {"role": "assistant", "content": "prior assistant turn"})
        self.assertNotIn("image_url", repr(messages))

    async def test_images_and_tool_payload_injection_are_rejected_before_transport(self) -> None:
        completions = FakeCompletions()
        instance = character_provider(completions)

        with self.assertRaises(UnsupportedModalityError):
            await instance.generate_request(request(with_image=True))
        with self.assertRaisesRegex(ValueError, "tools"):
            await instance.generate_request(request(model_config={"tools": []}))
        with self.assertRaisesRegex(ValueError, "temperature"):
            await instance.generate_request(
                request(model_config={"temperature": 0.80})
            )
        with self.assertRaisesRegex(ValueError, "top_p"):
            await instance.generate_request(request(model_config={"top_p": 0.9}))

        self.assertEqual(completions.requests, [])

    async def test_empty_and_malformed_responses_use_existing_error_contracts(self) -> None:
        with self.assertRaises(EmptyProviderResponseError):
            await character_provider(
                FakeCompletions(
                    response=SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=" "))]
                    )
                )
            ).generate_request(request())
        for malformed in (
            SimpleNamespace(choices=[]),
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace())]),
        ):
            with self.subTest(malformed=malformed):
                with self.assertRaises(ProviderResponseSchemaError):
                    await character_provider(
                        FakeCompletions(response=malformed)
                    ).generate_request(request())

    async def test_cancellation_propagates_without_a_provider_error_translation(self) -> None:
        with self.assertRaises(asyncio.CancelledError):
            await character_provider(
                FakeCompletions(error=asyncio.CancelledError())
            ).generate_request(request())

    async def test_sdk_errors_are_sanitized_with_the_existing_contract(self) -> None:
        api_request = httpx.Request(
            "POST",
            "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        )
        cases: tuple[tuple[Exception, type[Exception]], ...] = (
            (
                AuthenticationError(
                    "bad key",
                    response=httpx.Response(401, request=api_request),
                    body=None,
                ),
                ProviderAuthenticationError,
            ),
            (
                PermissionDeniedError(
                    "denied",
                    response=httpx.Response(403, request=api_request),
                    body=None,
                ),
                ProviderPermissionError,
            ),
            (
                RateLimitError(
                    "limited",
                    response=httpx.Response(429, request=api_request),
                    body=None,
                ),
                ProviderRateLimitError,
            ),
            (APITimeoutError(api_request), ProviderTimeoutError),
            (APIConnectionError(request=api_request), ProviderConnectionError),
            (
                BadRequestError(
                    "bad input",
                    response=httpx.Response(400, request=api_request),
                    body=None,
                ),
                ProviderBadRequestError,
            ),
            (
                InternalServerError(
                    "server",
                    response=httpx.Response(500, request=api_request),
                    body=None,
                ),
                ProviderServerError,
            ),
        )
        for original_error, expected_error in cases:
            with self.subTest(error=type(original_error).__name__):
                with self.assertRaises(expected_error) as context:
                    await character_provider(
                        FakeCompletions(error=original_error)
                    ).generate_request(request())
                self.assertIs(context.exception.__cause__, original_error)
                self.assertNotIn("bad key", str(context.exception))

    def test_environment_construction_reuses_only_existing_qwen_credentials(self) -> None:
        captured: dict[str, object] = {}

        def client_factory(**kwargs: object) -> FakeClient:
            captured.update(kwargs)
            return FakeClient(FakeCompletions())

        instance = QwenCharacterProvider.from_environment(
            character_settings(),
            environment={
                "DASHSCOPE_API_KEY": "test-qwen-key",
                "QWEN_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            },
            client_factory=client_factory,
        )

        self.assertEqual(instance.provider_name, "qwen_character")
        self.assertEqual(instance.model_name, "qwen-plus-character")
        self.assertEqual(instance.temperature, 0.70)
        self.assertEqual(instance.max_output_tokens, 1200)
        self.assertEqual(captured["max_retries"], 0)
        self.assertEqual(
            captured["base_url"],
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        with self.assertRaises(QwenConfigurationError):
            QwenCharacterProvider.from_environment(
                character_settings(),
                environment={"QWEN_BASE_URL": "https://example.test"},
                client_factory=client_factory,
            )

    async def test_custom_configured_temperature_is_forwarded_to_character_only(
        self,
    ) -> None:
        completions = FakeCompletions(
            response=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="reply"))]
            )
        )

        instance = QwenCharacterProvider.from_environment(
            character_settings(temperature=0.80),
            environment={
                "DASHSCOPE_API_KEY": "test-qwen-key",
                "QWEN_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            },
            client_factory=lambda **_kwargs: FakeClient(completions),
        )
        await instance.generate_request(request())

        self.assertEqual(instance.temperature, 0.80)
        self.assertEqual(completions.requests[0]["temperature"], 0.80)
        self.assertNotIn("top_p", completions.requests[0])

    def test_constructor_rejects_invalid_temperatures(self) -> None:
        for temperature in (True, "0.70", -0.01, 2, float("nan"), float("inf")):
            with self.subTest(temperature=temperature):
                with self.assertRaises(ValueError):
                    character_provider(
                        FakeCompletions(),
                        temperature=temperature,
                    )

    async def test_character_failure_does_not_change_normal_text_or_vision_routes(self) -> None:
        normal_text_completions = FakeCompletions(
            response=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="text"))])
        )
        vision_completions = FakeCompletions(
            response=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="vision"))])
        )
        character_completions = FakeCompletions(
            error=APITimeoutError(httpx.Request("POST", "https://example.test"))
        )
        normal_text = QwenTextProvider(
            client=FakeClient(normal_text_completions),
            model="qwen3.7-flash",
            timeout_seconds=45,
            enable_thinking=False,
            max_output_tokens=1200,
        )
        vision = QwenVisionProvider(
            client=FakeClient(vision_completions),
            model="qwen3.7-flash",
            timeout_seconds=90,
            enable_thinking=False,
            thinking_budget=8192,
            max_output_tokens=640,
            max_images_per_request=4,
            max_raw_image_bytes=7_000_000,
            max_total_raw_image_bytes=16_000_000,
        )
        character = character_provider(character_completions)
        router = ProviderRouter(
            deepseek_provider=normal_text,
            qwen_text_provider=normal_text,
            qwen_vision_provider=vision,
            text_provider_name="qwen_text",
        )

        with self.assertRaises(ProviderTimeoutError):
            await character.generate_request(request())

        text_route = router.route(request())
        image_route = router.route(request(with_image=True))
        self.assertIs(text_route.provider, normal_text)
        self.assertIs(image_route.provider, vision)
        self.assertIsNot(text_route.provider, character)
        self.assertEqual((await text_route.provider.generate_request(request())).text, "text")
        self.assertEqual(
            (await image_route.provider.generate_request(request(with_image=True))).text,
            "vision",
        )
        self.assertNotIn("temperature", normal_text_completions.requests[0])
        self.assertNotIn("top_p", normal_text_completions.requests[0])
        self.assertNotIn("temperature", vision_completions.requests[0])
        self.assertNotIn("top_p", vision_completions.requests[0])


@dataclass
class CloseableSentinel:
    label: str
    closed: bool = False

    async def aclose(self) -> None:
        self.closed = True


class QwenCharacterCompositionTests(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_character_is_not_constructed_and_existing_models_are_preserved(self) -> None:
        text = CloseableSentinel("text")
        vision = CloseableSentinel("vision")
        factory_calls: list[str] = []

        providers = await build_qwen_operational_providers(
            text_settings=text_settings(),
            vision_settings=vision_settings(),
            character_settings=character_settings(enabled=False),
            text_factory=lambda settings: text,
            vision_factory=lambda settings: vision,
            character_factory=lambda settings: factory_calls.append(settings.model),
        )

        self.assertEqual(providers, (text, vision, None))
        self.assertEqual(factory_calls, [])
        self.assertEqual(text_settings().model, "qwen3.7-flash")
        self.assertEqual(vision_settings().model, "qwen3.7-flash")

    async def test_enabled_character_constructs_separately_and_preserves_text_vision_instances(self) -> None:
        text = CloseableSentinel("text")
        vision = CloseableSentinel("vision")
        character = CloseableSentinel("character")
        received: list[QwenCharacterSettings] = []

        providers = await build_qwen_operational_providers(
            text_settings=text_settings(),
            vision_settings=vision_settings(),
            character_settings=character_settings(enabled=True),
            text_factory=lambda settings: text,
            vision_factory=lambda settings: vision,
            character_factory=lambda settings: received.append(settings) or character,
        )

        self.assertEqual(providers, (text, vision, character))
        self.assertEqual(received, [character_settings(enabled=True)])
        self.assertFalse(text.closed)
        self.assertFalse(vision.closed)

    async def test_character_construction_failure_keeps_existing_qwen_providers_available(self) -> None:
        text = CloseableSentinel("text")
        vision = CloseableSentinel("vision")

        def failing_character_factory(settings: QwenCharacterSettings) -> CloseableSentinel:
            raise QwenConfigurationError("character setup failed")

        providers = await build_qwen_operational_providers(
            text_settings=text_settings(),
            vision_settings=vision_settings(),
            character_settings=character_settings(enabled=True),
            text_factory=lambda settings: text,
            vision_factory=lambda settings: vision,
            character_factory=failing_character_factory,
        )

        self.assertEqual(providers, (text, vision, None))
        self.assertFalse(text.closed)
        self.assertFalse(vision.closed)


if __name__ == "__main__":
    unittest.main()
