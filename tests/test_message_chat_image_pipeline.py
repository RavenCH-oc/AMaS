"""End-to-end image handoff tests for natural Discord message triggers."""

import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from handlers.message_chat import MessageChatHandler
from services.chat_service import (
    ChatRequest,
    ChatService,
    ImageResearchOutputTruncatedChatError,
)
from services.config_loader import ContextSettings, ImageSettings, load_bot_settings
from services.context_key_factory import ContextKeyFactory
from services.context_manager import ContextManager
from services.context_scope import ContextScope
from services.conversation_formatter import ConversationFormatter
from services.image_attachment_service import ImageAttachmentService
from services.llm.mock import MockLLMProvider
from services.llm.mock_multimodal import MockMultimodalLLMProvider
from services.llm.provider_router import ProviderRouter
from services.message_trigger import ContextTriggerMode, MessageTrigger
from services.prompt_budget import PromptBudgetManager
from services.search.image_research_policy import ImageResearchPolicy
from services.search.image_research_backend import CurrentImageResearchBackend
from services.search.models import ImageResearchIntent, SearchMode, SearchPolicyInput
from services.transient_context import ReplyAuthorType
from services.usage.rate_limiter import RateLimitDecision


ROOT = Path(__file__).resolve().parents[1]


class _Typing:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_args: object) -> None:
        return None


class _Channel:
    def __init__(self, channel_id: int = 10) -> None:
        self.id = channel_id

    def typing(self) -> _Typing:
        return _Typing()


class _Attachment:
    def __init__(self, attachment_id: int, media_type: str, data: bytes) -> None:
        self.id = attachment_id
        self.filename = f"private-{attachment_id}.bin"
        self.content_type = media_type
        self.data = data
        self.size = len(data)
        self.width = 20
        self.height = 10
        self.read_calls = 0

    async def read(self) -> bytes:
        self.read_calls += 1
        return self.data


class _Message:
    def __init__(
        self,
        content: str,
        *,
        attachments: tuple[object, ...] = (),
        reference: object | None = None,
        message_id: int = 100,
    ) -> None:
        self.id = message_id
        self.content = content
        self.attachments = attachments
        self.reference = reference
        self.author = SimpleNamespace(id=100, display_name="ExampleUser", bot=False)
        self.guild = SimpleNamespace(id=1)
        self.channel = _Channel()
        self.webhook_id = None
        self.created_at = datetime(2026, 8, 2, tzinfo=UTC)
        self.replies: list[tuple[str, bool]] = []

    async def reply(self, content: str, *, mention_author: bool = False) -> None:
        self.replies.append((content, mention_author))


class _PromptBuilder:
    def build_system_prompt(
        self, summary: object = None, *, includes_images: bool = False
    ) -> str:
        return "System prompt"


class _LengthEstimator:
    def estimate_text(self, text: str) -> int:
        return len(text)

    def estimate_messages(self, messages: object) -> int:
        return sum(1 + len(message.content) for message in messages)


class _RecordingRateLimiter:
    def __init__(self) -> None:
        self.admissions: list[tuple[int, bool, bool]] = []
        self.search_admissions = 0

    async def check_and_record(
        self, user_id: int, *, is_image: bool, is_gpt: bool = False
    ) -> RateLimitDecision:
        self.admissions.append((user_id, is_image, is_gpt))
        return RateLimitDecision(True, None, None)

    async def check_and_record_search(self, _user_id: int) -> RateLimitDecision:
        self.search_admissions += 1
        return RateLimitDecision(True, None, None)


class _RecordingSearchOrchestrator:
    def __init__(self) -> None:
        self.decide_inputs: list[SearchPolicyInput] = []
        self.run_inputs: list[SearchPolicyInput] = []

    def decide(self, value: SearchPolicyInput, **_kwargs: object) -> object:
        self.decide_inputs.append(value)
        return SimpleNamespace(mode=SearchMode.NONE)

    async def run(self, value: SearchPolicyInput, *_args: object, **_kwargs: object) -> object:
        self.run_inputs.append(value)
        return SimpleNamespace(
            scratch=SimpleNamespace(decision=SimpleNamespace(mode=SearchMode.NONE)),
            evidence_assessment=None,
        )


class _RecordingImageResearchOrchestrator:
    def __init__(self, policy: ImageResearchPolicy) -> None:
        self._policy = policy
        self.decisions: list[object] = []
        self.prepare_calls: list[dict[str, object]] = []

    def decide(
        self, user_text: str, *, image_count: int, is_reply_to_assistant: bool = False
    ) -> object:
        decision = self._policy.decide(
            user_text,
            image_count=image_count,
            is_reply_to_assistant=is_reply_to_assistant,
        )
        self.decisions.append(decision)
        return decision

    async def prepare(self, **kwargs: object) -> None:
        self.prepare_calls.append(kwargs)
        return None


class _RecordingChatService(ChatService):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self.preflight_requests: list[ChatRequest] = []
        self.chat_requests: list[ChatRequest] = []

    async def preflight(self, request: ChatRequest) -> ChatRequest:
        admitted = await super().preflight(request)
        self.preflight_requests.append(admitted)
        return admitted

    async def chat(self, request: ChatRequest):  # type: ignore[override]
        self.chat_requests.append(request)
        return await super().chat(request)


class _OutputTruncatedChatService:
    def __init__(self) -> None:
        self.context_key_factory = ContextKeyFactory(ContextScope.CHANNEL)

    async def preflight(self, request: ChatRequest) -> ChatRequest:
        return request

    async def chat(self, _request: ChatRequest) -> object:
        raise ImageResearchOutputTruncatedChatError(
            "Visual evidence output was truncated."
        )


def _image_settings() -> ImageSettings:
    return ImageSettings(
        enabled=True,
        max_images_per_message=4,
        max_image_bytes=1024,
        max_total_image_bytes=2048,
        download_timeout_seconds=1.0,
        allowed_media_types=frozenset({"image/jpeg", "image/png", "image/webp"}),
    )


def _attachment(attachment_id: int, media_type: str) -> _Attachment:
    data = {
        "image/jpeg": b"\xff\xd8\xffjpeg",
        "image/png": b"\x89PNG\r\n\x1a\npng",
        "image/webp": b"RIFFxxxxWEBPwebp",
    }[media_type]
    return _Attachment(attachment_id, media_type, data)


def _reply_reference(attachment: _Attachment) -> object:
    return SimpleNamespace(
        message_id=50,
        resolved=SimpleNamespace(
            id=50,
            author=SimpleNamespace(id=200, display_name="A", bot=False),
            content="reply source",
            webhook_id=None,
            created_at=datetime(2026, 8, 2, tzinfo=UTC),
            attachments=(attachment,),
        ),
    )


class MessageChatImagePipelineTests(unittest.IsolatedAsyncioTestCase):
    def _service(
        self,
        *,
        search_orchestrator: object | None = None,
        image_research_orchestrator: object | None = None,
    ) -> tuple[
        _RecordingChatService,
        MockMultimodalLLMProvider,
        _RecordingRateLimiter,
    ]:
        settings = ContextSettings(
            max_messages=20,
            max_prompt_tokens=1000,
            reserved_output_tokens=100,
            max_user_input_tokens=500,
            summary_trigger_tokens=500,
            summary_target_tokens=100,
            summary_min_messages=6,
            scope=ContextScope.CHANNEL,
        )
        qwen = MockMultimodalLLMProvider()
        limiter = _RecordingRateLimiter()
        backend = (
            CurrentImageResearchBackend(
                image_research_orchestrator,  # type: ignore[arg-type]
                rate_limiter=limiter,  # type: ignore[arg-type]
            )
            if image_research_orchestrator is not None
            else None
        )
        service = _RecordingChatService(
            ProviderRouter(
                deepseek_provider=MockLLMProvider(),
                qwen_vision_provider=qwen,
            ),
            _PromptBuilder(),
            ContextManager(max_messages=settings.max_messages),
            PromptBudgetManager(settings, _LengthEstimator()),
            None,
            ContextKeyFactory(settings.scope),
            ConversationFormatter(),
            rate_limiter=limiter,  # type: ignore[arg-type]
            search_orchestrator=search_orchestrator,  # type: ignore[arg-type]
            image_research_backend=backend,
        )
        return service, qwen, limiter

    @staticmethod
    def _handler(service: ChatService) -> MessageChatHandler:
        return MessageChatHandler(
            service,
            MessageTrigger(("AMI",), ContextTriggerMode.CONTAINS, case_sensitive=False),
            bot_user_id=999,
            image_attachment_service=ImageAttachmentService(_image_settings()),
        )

    async def test_current_png_jpeg_and_webp_reach_preflight_search_and_qwen(self) -> None:
        for index, media_type in enumerate(("image/png", "image/jpeg", "image/webp"), start=1):
            with self.subTest(media_type=media_type):
                search = _RecordingSearchOrchestrator()
                service, qwen, limiter = self._service(search_orchestrator=search)
                attachment = _attachment(index, media_type)

                await self._handler(service).handle_message(
                    _Message("AMI describe this image", attachments=(attachment,))
                )

                self.assertEqual(attachment.read_calls, 1)
                self.assertEqual(len(service.preflight_requests), 1)
                self.assertEqual(len(service.preflight_requests[0].images), 1)
                self.assertEqual(len(service.chat_requests[0].images), 1)
                self.assertEqual(limiter.admissions, [(100, True, False)])
                self.assertEqual(search.run_inputs[0].has_images, True)
                self.assertEqual(search.run_inputs[0].image_count, 1)
                assert qwen.last_request is not None
                self.assertEqual(len(qwen.last_request.images), 1)
                self.assertEqual(qwen.last_request.images[0].media_type, media_type)

    async def test_reply_image_reaches_chat_service_with_no_current_image(self) -> None:
        search = _RecordingSearchOrchestrator()
        service, qwen, limiter = self._service(search_orchestrator=search)
        reply_image = _attachment(11, "image/png")

        await self._handler(service).handle_message(
            _Message("AMI describe the reply", reference=_reply_reference(reply_image))
        )

        self.assertEqual(service.chat_requests[0].images, ())
        reply_context = service.chat_requests[0].reply_attachment_context
        self.assertIsNotNone(reply_context)
        self.assertEqual(len(reply_context.images), 1)
        self.assertEqual(limiter.admissions, [(100, True, False)])
        self.assertEqual(search.run_inputs[0].has_images, True)
        assert qwen.last_request is not None
        self.assertEqual([item.source_attachment_id for item in qwen.last_request.images], [11])

    async def test_reply_and_current_images_remain_ordered_through_chat_service(self) -> None:
        search = _RecordingSearchOrchestrator()
        service, qwen, limiter = self._service(search_orchestrator=search)
        reply_image = _attachment(21, "image/jpeg")
        current_image = _attachment(22, "image/webp")

        await self._handler(service).handle_message(
            _Message(
                "AMI compare these images",
                attachments=(current_image,),
                reference=_reply_reference(reply_image),
            )
        )

        self.assertEqual(len(service.chat_requests[0].images), 1)
        self.assertEqual(limiter.admissions, [(100, True, False)])
        self.assertEqual(search.run_inputs[0].image_count, 2)
        assert qwen.last_request is not None
        self.assertEqual(
            [item.source_attachment_id for item in qwen.last_request.images],
            [21, 22],
        )

    async def test_natural_ami_image_research_uses_current_entity_required_mode(self) -> None:
        settings = load_bot_settings(ROOT / "config" / "bot_config.json")
        assert settings.search.image_research is not None
        research = _RecordingImageResearchOrchestrator(
            ImageResearchPolicy(settings.search.image_research)
        )
        service, qwen, limiter = self._service(image_research_orchestrator=research)
        current_image = _attachment(31, "image/png")

        await self._handler(service).handle_message(
            _Message("AMI what is this latest product?", attachments=(current_image,))
        )

        decision = research.decisions[0]
        self.assertIs(decision.intent, ImageResearchIntent.CURRENT_ENTITY_RESEARCH)
        self.assertIs(decision.search_mode, SearchMode.REQUIRED)
        self.assertEqual(len(research.prepare_calls[0]["images"]), 1)
        self.assertEqual(research.prepare_calls[0]["reply_image_count"], 0)
        self.assertEqual(limiter.search_admissions, 1)
        assert qwen.last_request is not None
        self.assertEqual(len(qwen.last_request.images), 1)

    async def test_first_natural_text_product_question_never_enters_image_research(self) -> None:
        settings = load_bot_settings(ROOT / "config" / "bot_config.json")
        assert settings.search.image_research is not None
        research = _RecordingImageResearchOrchestrator(
            ImageResearchPolicy(settings.search.image_research)
        )
        search = _RecordingSearchOrchestrator()
        service, _, limiter = self._service(
            search_orchestrator=search,
            image_research_orchestrator=research,
        )

        await self._handler(service).handle_message(
            _Message("AMI RX9050 expected release date")
        )

        self.assertEqual(len(service.preflight_requests), 1)
        self.assertEqual(service.preflight_requests[0].images, ())
        self.assertEqual(len(service.chat_requests), 1)
        self.assertEqual(service.chat_requests[0].images, ())
        self.assertEqual(research.decisions, [])
        self.assertEqual(research.prepare_calls, [])
        self.assertEqual(limiter.admissions, [(100, False, False)])
        self.assertEqual(len(search.run_inputs), 1)
        self.assertFalse(search.run_inputs[0].has_images)
        self.assertEqual(search.run_inputs[0].image_count, 0)

    def test_visual_question_without_an_image_is_insufficient(self) -> None:
        settings = load_bot_settings(ROOT / "config" / "bot_config.json")
        assert settings.search.image_research is not None
        decision = ImageResearchPolicy(settings.search.image_research).decide(
            "what is this image?", image_count=0
        )

        self.assertIs(decision.intent, ImageResearchIntent.INSUFFICIENT)
        self.assertIs(decision.search_mode, SearchMode.NONE)

    async def test_truncated_visual_output_uses_distinct_user_message(self) -> None:
        message = _Message(
            "AMI 這是真的假的？",
            attachments=(_attachment(40, "image/png"),),
        )

        await self._handler(_OutputTruncatedChatService()).handle_message(message)  # type: ignore[arg-type]

        self.assertEqual(
            message.replies,
            [("圖片分析輸出未完整完成，暫時無法進行可靠搜尋，請稍後再試。", False)],
        )
