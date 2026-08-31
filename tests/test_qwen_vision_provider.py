"""Network-free tests for the Qwen vision adapter and provider."""

import unittest
from types import SimpleNamespace
import base64
from dataclasses import replace

import httpx
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    PermissionDeniedError,
    RateLimitError,
)

from services.config_loader import QwenVisionSettings
from services.image_input import ImageInput
from services.llm.base import ConversationMessage, LLMRequest
from services.llm.content import ImageContent, ImageSource, MultimodalMessage, TextContent
from services.llm.provider_errors import (
    EmptyProviderResponseError,
    ProviderAuthenticationError,
    ProviderBadRequestError,
    ProviderConnectionError,
    ProviderPermissionError,
    ProviderRateLimitError,
    ProviderServerError,
    ProviderTimeoutError,
)
from services.llm.qwen_errors import (
    QwenConfigurationError,
    QwenDataUriTooLargeError,
    QwenImageTooLargeError,
    QwenTotalImageSizeExceededError,
)
from services.llm.qwen_payload_adapter import QwenPayloadAdapter
from services.llm.qwen_vision_provider import QwenVisionProvider


class FakeCompletions:
    def __init__(self, response: object | None = None, error: Exception | None = None) -> None:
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


def image(
    *, attachment_id: int = 1, media_type: str = "image/jpeg", data: bytes = b"abc"
) -> ImageInput:
    return ImageInput(
        filename="picture.jpg",
        media_type=media_type,
        data=data,
        source_message_id=10,
        source_author_id=20,
        source_attachment_id=attachment_id,
    )


def request(*images: ImageInput) -> LLMRequest:
    return LLMRequest(
        system_prompt="persona and fixed rules",
        conversation_messages=(
            ConversationMessage(role="user", content="history question"),
            ConversationMessage(role="assistant", content="history answer"),
        ),
        user_message=MultimodalMessage(
            role="user",
            parts=(TextContent("current user text"), *(ImageContent(item) for item in images)),
        ),
    )


def settings(**overrides: object) -> QwenVisionSettings:
    values: dict[str, object] = {
        "model": "qwen3.7-plus",
        "timeout_seconds": 90.0,
        "max_retries": 0,
        "enable_thinking": False,
        "thinking_budget": 8192,
        "max_output_tokens": 640,
        "max_images_per_request": 4,
        "max_raw_image_bytes": 7_000_000,
        "max_total_raw_image_bytes": 16_000_000,
    }
    values.update(overrides)
    return QwenVisionSettings(**values)  # type: ignore[arg-type]


def provider(
    completions: FakeCompletions,
    **overrides: object,
) -> QwenVisionProvider:
    values: dict[str, object] = {
        "client": FakeClient(completions),
        "model": "qwen3.7-plus",
        "timeout_seconds": 90,
        "enable_thinking": False,
        "thinking_budget": 8192,
        "max_output_tokens": 640,
        "max_images_per_request": 4,
        "max_raw_image_bytes": 7_000_000,
        "max_total_raw_image_bytes": 16_000_000,
    }
    values.update(overrides)
    return QwenVisionProvider(**values)  # type: ignore[arg-type]


class QwenPayloadAdapterTests(unittest.TestCase):
    def test_adapter_keeps_context_and_places_images_before_current_text(self) -> None:
        adapter = QwenPayloadAdapter()

        messages = adapter.build_messages(
            request(image(attachment_id=1, data=b"one"), image(attachment_id=2, data=b"two"))
        )

        self.assertEqual(messages[0], {"role": "system", "content": "persona and fixed rules"})
        self.assertEqual(messages[1]["content"], "history question")
        user_content = messages[-1]["content"]
        assert isinstance(user_content, list)
        self.assertEqual(
            [part["type"] for part in user_content],
            ["text", "image_url", "image_url", "text"],
        )
        self.assertEqual(user_content[0]["text"], "以下圖片由目前使用者在本次訊息中上傳。")
        self.assertEqual(user_content[1]["image_url"]["url"], "data:image/jpeg;base64,b25l")
        self.assertEqual(user_content[2]["image_url"]["url"], "data:image/jpeg;base64,dHdv")
        self.assertEqual(user_content[3], {"type": "text", "text": "current user text"})

    def test_adapter_accepts_only_canonical_jpeg_png_and_webp_data_uris(self) -> None:
        adapter = QwenPayloadAdapter()
        cases = (
            ("image/jpeg", b"jpeg", "data:image/jpeg;base64,"),
            ("image/png", b"png", "data:image/png;base64,"),
            ("image/webp", b"webp", "data:image/webp;base64,"),
        )
        for media_type, image_data, prefix in cases:
            with self.subTest(media_type=media_type):
                messages = adapter.build_messages(request(image(media_type=media_type, data=image_data)))
                content = messages[-1]["content"]
                assert isinstance(content, list)
                url = content[1]["image_url"]["url"]
                assert isinstance(url, str)
                self.assertTrue(url.startswith(prefix))
                self.assertNotIn("image/jpg", url)
                self.assertEqual(base64.b64decode(url.split(",", 1)[1]), image_data)

    def test_adapter_supports_a_text_only_current_turn(self) -> None:
        messages = QwenPayloadAdapter().build_messages(request())

        self.assertEqual(
            messages[-1],
            {"role": "user", "content": [{"type": "text", "text": "current user text"}]},
        )

    def test_adapter_marks_reply_images_before_current_images_without_urls_or_filenames(self) -> None:
        reply_image = image(attachment_id=11, data=b"reply")
        current_image = image(attachment_id=12, data=b"current")
        multimodal_request = LLMRequest(
            system_prompt="system",
            conversation_messages=(),
            user_message=MultimodalMessage(
                role="user",
                parts=(
                    ImageContent(reply_image, source=ImageSource.REPLIED_MESSAGE),
                    ImageContent(current_image, source=ImageSource.CURRENT_MESSAGE),
                    TextContent("question once"),
                ),
            ),
        )

        content = QwenPayloadAdapter().build_messages(multimodal_request)[-1]["content"]
        assert isinstance(content, list)
        self.assertEqual(
            [part["type"] for part in content],
            ["text", "image_url", "text", "image_url", "text"],
        )
        self.assertIn("正在回覆的 Discord 訊息", content[0]["text"])
        self.assertIn("User ID：20", content[0]["text"])
        self.assertEqual(content[1]["image_url"]["url"], "data:image/jpeg;base64,cmVwbHk=")
        self.assertEqual(content[2]["text"], "以下圖片由目前使用者在本次訊息中上傳。")
        self.assertEqual(content[3]["image_url"]["url"], "data:image/jpeg;base64,Y3VycmVudA==")
        self.assertEqual(content[4]["text"], "question once")
        self.assertNotIn("picture.jpg", repr(content))
        self.assertNotIn("attachment", repr(content).casefold())

    def test_adapter_revalidates_data_uri_size_without_logging_image_data(self) -> None:
        adapter = QwenPayloadAdapter(max_data_uri_bytes=25)
        image_bytes = b"private-image-bytes"

        with self.assertNoLogs("services.llm.qwen_payload_adapter"):
            with self.assertRaises(QwenDataUriTooLargeError):
                adapter.build_messages(request(image(data=image_bytes)))


class QwenVisionProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_uses_model_timeout_disabled_thinking_and_final_content_only(self) -> None:
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="final answer", reasoning_content="hidden reasoning"))]
        )
        completions = FakeCompletions(response=completion)

        response = await provider(completions).generate_request(request(image(data=b"image")))

        self.assertEqual(response.text, "final answer")
        self.assertEqual(response.provider_name, "qwen_vision")
        self.assertFalse(response.usage.usage_available)
        sent = completions.requests[0]
        self.assertEqual(sent["model"], "qwen3.7-plus")
        self.assertEqual(sent["stream"], False)
        self.assertEqual(sent["timeout"], 90.0)
        self.assertEqual(sent["max_tokens"], 640)
        self.assertNotIn("max_completion_tokens", sent)
        self.assertEqual(sent["extra_body"], {"enable_thinking": False})
        self.assertNotIn("hidden reasoning", response.text)

    async def test_thinking_can_be_enabled_with_only_its_configured_budget(self) -> None:
        completions = FakeCompletions(
            response=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])
        )
        await provider(completions, enable_thinking=True, thinking_budget=4096).generate_request(request())

        self.assertEqual(
            completions.requests[0]["extra_body"],
            {"enable_thinking": True, "thinking_budget": 4096},
        )

    async def test_output_limit_uses_the_configured_value_once(self) -> None:
        completions = FakeCompletions(
            response=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])
        )

        instance = provider(completions, max_output_tokens=1024)
        await instance.generate_request(request())

        self.assertEqual(instance.max_output_tokens, 1024)
        self.assertEqual(completions.requests[0]["max_tokens"], 1024)
        self.assertEqual(len(completions.requests), 1)

    async def test_internal_visual_extraction_can_use_validated_1000_token_limit(self) -> None:
        completions = FakeCompletions(
            response=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])
        )
        extraction_request = replace(
            request(image()), model_config={"output_token_limit": 1000}
        )

        await provider(completions, max_output_tokens=640).generate_request(
            extraction_request
        )

        self.assertEqual(completions.requests[0]["max_tokens"], 1000)

    async def test_length_finish_reason_is_logged_without_a_second_request(self) -> None:
        completions = FakeCompletions(
            response=SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="truncated but usable"),
                        finish_reason="length",
                    )
                ]
            )
        )
        instance = provider(completions)

        with self.assertLogs("services.llm.qwen_vision_provider", level="INFO") as logs:
            response = await instance.generate_request(request())

        self.assertEqual(response.text, "truncated but usable")
        self.assertEqual(instance.last_finish_reason, "length")
        self.assertEqual(len(completions.requests), 1)
        self.assertIn("finish_reason=length", "\n".join(logs.output))

    async def test_raw_image_limits_are_checked_before_sdk_call(self) -> None:
        completions = FakeCompletions()
        single_limited = provider(completions, max_raw_image_bytes=3, max_total_raw_image_bytes=6)
        with self.assertRaises(QwenImageTooLargeError):
            await single_limited.generate_request(request(image(data=b"four")))

        total_limited = provider(completions, max_raw_image_bytes=4, max_total_raw_image_bytes=5)
        with self.assertRaises(QwenTotalImageSizeExceededError):
            await total_limited.generate_request(request(image(data=b"abc"), image(attachment_id=2, data=b"def")))
        self.assertEqual(completions.requests, [])

    async def test_capabilities_are_explicit_and_contain_no_credentials(self) -> None:
        instance = provider(FakeCompletions())

        self.assertTrue(instance.capabilities.supports_text)
        self.assertTrue(instance.capabilities.supports_images)
        self.assertEqual(instance.capabilities.max_images_per_request, 4)
        self.assertEqual(
            instance.capabilities.supported_image_media_types,
            frozenset({"image/jpeg", "image/png", "image/webp"}),
        )
        self.assertNotIn("secret", repr(instance).casefold())

    async def test_empty_response_is_a_identifiable_provider_error(self) -> None:
        completions = FakeCompletions(
            response=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=" "))])
        )

        with self.assertRaises(EmptyProviderResponseError):
            await provider(completions).generate_request(request())

    async def test_sdk_errors_are_sanitized_and_preserve_the_original_cause(self) -> None:
        api_request = httpx.Request("POST", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")
        cases: tuple[tuple[Exception, type[Exception]], ...] = (
            (AuthenticationError("bad key", response=httpx.Response(401, request=api_request), body=None), ProviderAuthenticationError),
            (PermissionDeniedError("denied", response=httpx.Response(403, request=api_request), body=None), ProviderPermissionError),
            (RateLimitError("limited", response=httpx.Response(429, request=api_request), body=None), ProviderRateLimitError),
            (APITimeoutError(api_request), ProviderTimeoutError),
            (APIConnectionError(request=api_request), ProviderConnectionError),
            (BadRequestError("bad input", response=httpx.Response(400, request=api_request), body=None), ProviderBadRequestError),
            (InternalServerError("server", response=httpx.Response(500, request=api_request), body=None), ProviderServerError),
        )
        for original_error, expected_error in cases:
            with self.subTest(error=type(original_error).__name__):
                completions = FakeCompletions(error=original_error)
                with self.assertRaises(expected_error) as context:
                    await provider(completions).generate_request(request())
                self.assertIs(context.exception.__cause__, original_error)
                self.assertNotIn("bad key", str(context.exception))

    def test_environment_configuration_is_read_only_when_explicitly_constructed(self) -> None:
        captured: dict[str, object] = {}

        def client_factory(**kwargs: object) -> FakeClient:
            captured.update(kwargs)
            return FakeClient(FakeCompletions())

        with self.assertNoLogs():
            instance = QwenVisionProvider.from_environment(
                settings(),
                model="override-model",
                environment={
                    "DASHSCOPE_API_KEY": "qwen-secret-value",
                    "QWEN_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
                },
                client_factory=client_factory,
            )

        self.assertEqual(instance.model_name, "override-model")
        self.assertEqual(captured["max_retries"], 0)
        self.assertEqual(captured["base_url"], "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.assertEqual(captured["api_key"], "qwen-secret-value")
        with self.assertRaises(QwenConfigurationError):
            QwenVisionProvider.from_environment(
                settings(),
                environment={"QWEN_BASE_URL": "https://example.test"},
                client_factory=client_factory,
            )
        with self.assertRaises(QwenConfigurationError):
            QwenVisionProvider.from_environment(
                settings(),
                environment={
                    "DASHSCOPE_API_KEY": "qwen-secret-value",
                    "QWEN_BASE_URL": "http://not-https.example.test",
                },
                client_factory=client_factory,
            )


if __name__ == "__main__":
    unittest.main()
