"""Natural Discord message adapter for safe text, reply, and image-intake requests."""

import hashlib
import logging
import math
from dataclasses import dataclass
from datetime import datetime

import discord

from handlers.ambient_context_loader import AmbientContextLoader
from handlers.discord_response_sender import DiscordResponseSender
from handlers.reply_attachment_loader import ReplyAttachmentLoader
from services.addressing import (
    AddressingContext,
    AddressingParticipant,
    DiscordActorType,
    TriggerSource,
)
from services.chat_service import (
    ApplicationDrainingChatError,
    ChatRequest,
    ChatProviderError,
    ChatResult,
    ChatService,
    ChatServiceError,
    ContextMemoryLoadChatError,
    ChatTimeoutError,
    CostLimitExceededError,
    DailyChatQuotaExceededError,
    DailyImageQuotaExceededError,
    EmptyChatResponseError,
    ImageAnalysisError,
    ImageAnalysisTooLargeError,
    ImageAnalysisTotalSizeError,
    ProviderQueueTimeoutChatError,
    RateLimitedChatError,
    SearchInsufficientEvidenceChatError,
    SearchExecutionChatError,
    SearchProviderUnavailableChatError,
    SearchQuotaChatError,
    ImageResearchInsufficientChatError,
    ImageResearchOutputTruncatedChatError,
    ImageResearchProviderChatError,
    ImageResearchProviderTimeoutChatError,
    ImageResearchSchemaInvalidChatError,
    ImageResearchSearchChatError,
    image_research_insufficient_fallback_message,
    image_research_search_fallback_message,
    VisionUnavailableError,
)
from handlers.chat import _daily_chat_quota_message, _provider_failure_message
from services.llm.provider_error_classification import ProviderFailureCode
from services.discord_identity import DiscordUserIdentity
from services.image_attachment_service import (
    ImageAttachmentError,
    ImageAttachmentService,
    ImageDownloadError,
    ImageFileTooLargeError,
    ImageLimitExceededError,
    ImageMediaTypeMismatchError,
    ImageTotalSizeExceededError,
    UnsupportedImageMediaTypeError,
)
from services.image_input import ImageInput
from services.image_research_debug_trace import ImageResearchDebugTraceRepository
from services.text_search_debug_trace import TextSearchDebugTraceRepository, TextSearchTracePayload
from services.message_trigger import MessageTrigger, TriggerMatch
from services.prompt_budget import PromptTooLargeError, UserInputTooLargeError
from services.transient_context import (
    AmbientMessage,
    ReplyAuthorType,
    ReplyContext,
    ReplyResolutionOutcome,
    ReplyResolutionStatus,
)
from services.maintenance.guard import MaintenanceModeActiveError, MaintenanceRequestGuard


logger = logging.getLogger(__name__)
DEFAULT_IMAGE_ANALYSIS_PROMPT = "請描述這張圖片的主要內容，並指出值得注意的細節。"
IMAGE_ANALYSIS_CONTEXT_MARKER = "[使用者傳送圖片並請求分析]"
IMAGE_ANALYSIS_FAILED_MESSAGE = "圖片分析暫時失敗，請稍後再試。"
IMAGE_ANALYSIS_TOO_LARGE_MESSAGE = "圖片太大，請壓縮至 7 MB 以下再試。"
IMAGE_ANALYSIS_TOTAL_TOO_LARGE_MESSAGE = "圖片總容量過大，請減少圖片數量或壓縮後再試。"
EMPTY_TRIGGER_MESSAGE = "請告訴我你想聊什麼。"
IMAGE_VISUAL_NOT_ENABLED_MESSAGE = "目前使用的 AI 模型尚未啟用圖片分析功能。"
REPLY_IMAGE_REUPLOAD_MESSAGE = "我目前無法重新取得被回覆的圖片，請重新上傳後再試。"
REPLY_IMAGE_UNAVAILABLE_NOTE = "我目前無法重新取得被回覆的圖片；若需要分析，請重新附上圖片。"


@dataclass(frozen=True, slots=True)
class ReplyResolutionResult:
    """Handler-local resolution result; Discord data never enters ChatRequest."""

    outcome: ReplyResolutionOutcome
    context: ReplyContext | None = None
    message: object | None = None


class MessageChatHandler:
    """Adapt one eligible human message to exactly one shared chat request."""

    def __init__(
        self,
        chat_service: ChatService,
        message_trigger: MessageTrigger,
        *,
        bot_user_id: int | None = None,
        allow_reply_to_bot: bool = True,
        ambient_context_loader: AmbientContextLoader | None = None,
        image_attachment_service: ImageAttachmentService | None = None,
        response_sender: DiscordResponseSender | None = None,
        image_research_trace_repository: ImageResearchDebugTraceRepository | None = None,
        text_search_trace_repository: TextSearchDebugTraceRepository | None = None,
        maintenance_guard: MaintenanceRequestGuard | None = None,
    ) -> None:
        self._chat_service = chat_service
        self._message_trigger = message_trigger
        self._bot_user_id = bot_user_id
        self._allow_reply_to_bot = allow_reply_to_bot
        self._ambient_context_loader = ambient_context_loader or AmbientContextLoader(0)
        self._image_attachment_service = image_attachment_service
        self._reply_attachment_loader = ReplyAttachmentLoader(image_attachment_service)
        self._response_sender = response_sender or DiscordResponseSender()
        self._image_research_trace_repository = image_research_trace_repository
        self._text_search_trace_repository = text_search_trace_repository
        self._maintenance_guard = maintenance_guard

    async def handle_message(self, message: discord.Message) -> None:
        """Handle one human message without ever processing bot or webhook output."""
        if message.author.bot:
            return
        if message.webhook_id is not None:
            return

        content = message.content if isinstance(message.content, str) else ""
        raw_attachments = tuple(getattr(message, "attachments", ()))
        has_attachments = bool(raw_attachments)
        if not content.strip() and not has_attachments:
            return

        explicit_mentions = self._explicit_mentions(message)
        self_mentioned = any(
            participant.actor_type is DiscordActorType.BOT_SELF
            for participant in explicit_mentions
        )
        leading_self_mention_end = (
            self._leading_self_mention_end(content) if self_mentioned else None
        )
        name_match = (
            self._message_trigger.match(
                content,
                direct_address_start=leading_self_mention_end or 0,
            )
            if content.strip()
            else None
        )
        direct_text_alias = bool(
            name_match is not None and name_match.is_direct_address
        )
        trigger_sources: list[TriggerSource] = []
        if name_match is not None:
            trigger_sources.append(
                TriggerSource.DIRECT_SELF_TEXT_ALIAS
                if direct_text_alias
                else TriggerSource.LEGACY_CONTAINS_SELF_ALIAS
            )
        if self_mentioned:
            trigger_sources.append(TriggerSource.DIRECT_SELF_MENTION)
        resolved_reply = ReplyResolutionResult(
            ReplyResolutionOutcome(ReplyResolutionStatus.NO_REFERENCE)
        )
        reply_to_bot = False
        if getattr(message, "reference", None) is not None:
            resolved_reply = await self._resolve_reply_context(message)
            reply_to_bot = (
                resolved_reply.context is not None
                and resolved_reply.context.author_type is ReplyAuthorType.BOT_SELF
                and self._allow_reply_to_bot
            )
        if reply_to_bot:
            trigger_sources.append(TriggerSource.REPLY_TO_SELF)
        if self._maintenance_guard is not None:
            # Avoid touching reply context or attachments for unrelated messages
            # while still returning the configured safe response for an eligible
            # trigger or a reply to the bot.
            if trigger_sources:
                try:
                    self._maintenance_guard.check_available()
                except MaintenanceModeActiveError:
                    await self._response_sender.send(
                        message, self._maintenance_guard.public_message
                    )
                    return
        if reply_to_bot and self._is_source_request(content):
            if await self._reply_with_trace_sources(message, resolved_reply):
                return
        if not trigger_sources:
            return

        logger.info(
            "Natural message image intake message_id=%s raw_attachment_count=%d "
            "reply_present=%s.",
            getattr(message, "id", None),
            len(raw_attachments),
            getattr(message, "reference", None) is not None,
        )

        # Keep resolved human, bot, and webhook reply targets as untrusted
        # context only; current-message bot/webhook loop protection is above.
        reply_context = self._usable_reply_context(resolved_reply.context)
        raw_user_message = (
            name_match.cleaned_message
            if name_match is not None
            else content[leading_self_mention_end:].strip()
            if leading_self_mention_end is not None
            else content
        )
        current_images = await self._extract_images(message)
        if current_images is None:
            return
        reply_image_result = await self._reply_attachment_loader.load(
            resolved_reply.message if reply_context is not None else None,
            reply_context,
        )
        reply_images = (
            reply_image_result.attachment_context.images
            if reply_image_result.attachment_context is not None
            else ()
        )
        model_user_message: str | None = None
        stored_user_message: str | None = None
        logger.info(
            "Natural message image validation message_id=%s "
            "validated_current_image_count=%d rejected_attachment_count=0 "
            "rejection_category=none reply_image_count=%d.",
            getattr(message, "id", None),
            len(current_images),
            len(reply_images),
        )
        if not raw_user_message.strip() and (current_images or reply_images):
            model_user_message = DEFAULT_IMAGE_ANALYSIS_PROMPT
            stored_user_message = IMAGE_ANALYSIS_CONTEXT_MARKER
        elif not raw_user_message.strip() and reply_image_result.failed:
            await self._response_sender.send(message, REPLY_IMAGE_REUPLOAD_MESSAGE)
            return
        elif not raw_user_message.strip():
            await self._response_sender.send(message, EMPTY_TRIGGER_MESSAGE)
            return

        ambient_messages = await self._ambient_context_loader.load_before(message)
        ambient_messages, reply_deduplicated_from_ambient = (
            _deduplicate_reply_from_ambient(ambient_messages, reply_context)
        )
        identity = DiscordUserIdentity.from_discord_user(message.author)
        addressing_context = self._addressing_context(
            identity=identity,
            explicit_mentions=explicit_mentions,
            trigger_sources=tuple(trigger_sources),
            self_addressed=(direct_text_alias or self_mentioned or reply_to_bot),
            reply_target=reply_context,
        )
        key = self._chat_service.context_key_factory.create(
            guild_id=message.guild.id if message.guild is not None else None,
            channel_id=message.channel.id,
            identity=identity,
        )
        trigger_type = self._trigger_type(name_match, reply_context, self_mentioned)
        request = ChatRequest(
            conversation_key=key,
            user_identity=identity,
            raw_user_message=raw_user_message,
            ambient_messages=ambient_messages,
            reply_context=reply_context,
            trigger_type=trigger_type,
            images=current_images,
            reply_deduplicated_from_ambient=reply_deduplicated_from_ambient,
            model_user_message=model_user_message,
            stored_user_message=stored_user_message,
            reply_attachment_context=reply_image_result.attachment_context,
            reply_images_load_failed=reply_image_result.failed,
            reply_resolution_outcome=resolved_reply.outcome,
            source_message_id=getattr(message, "id", None),
            source_message_occurred_at_utc=getattr(message, "created_at", None),
            addressing_context=addressing_context,
        )
        logger.info(
            "Natural chat request created message_id=%s request_id=%s "
            "request_image_count=%d reply_attachment_image_count=%d.",
            getattr(message, "id", None),
            request.request_id,
            len(request.images),
            len(request.reply_attachment_context.images)
            if request.reply_attachment_context is not None
            else 0,
        )
        try:
            preflight = getattr(self._chat_service, "preflight", None)
            if callable(preflight):
                request = await preflight(request)
        except ApplicationDrainingChatError:
            await self._response_sender.send(
                message, "AMaS 正在重新啟動或維護中，請稍後再試。"
            )
            return
        except RateLimitedChatError as error:
            await self._response_sender.send(
                message, self._rate_limit_message(error)
            )
            return
        except DailyImageQuotaExceededError as error:
            await self._response_sender.send(
                message,
                "你今天的圖片分析配額已用完，請明天再試。"
                if error.reason == "user_daily_image_quota"
                else "此伺服器今天的圖片分析配額已用完，請明天再試。",
            )
            return
        except DailyChatQuotaExceededError as error:
            await self._response_sender.send(message, _daily_chat_quota_message(error.reason))
            return
        except CostLimitExceededError:
            await self._response_sender.send(
                message, "今日 AI 使用預算已達設定上限，請稍後再試。"
            )
            return
        except ChatServiceError:
            await self._response_sender.send(
                message, "抱歉，目前無法取得 AI 回覆，請稍後再試。"
            )
            return
        try:
            async with message.channel.typing():
                result = await self._chat_service.chat(request)
        except ApplicationDrainingChatError:
            await self._response_sender.send(
                message, "AMaS 正在重新啟動或維護中，請稍後再試。"
            )
            return
        except ContextMemoryLoadChatError:
            await self._response_sender.send(
                message, "目前無法載入此頻道的對話記憶，請稍後再試。"
            )
            return
        except DailyChatQuotaExceededError as error:
            await self._response_sender.send(message, _daily_chat_quota_message(error.reason))
            return
        except SearchProviderUnavailableChatError:
            await self._response_sender.send(
                message, "Web Search 目前尚未設定可用的搜尋服務。"
            )
            return
        except ImageResearchInsufficientChatError as error:
            await self._response_sender.send(
                message,
                image_research_insufficient_fallback_message(
                    error.fallback_entity_type
                ),
            )
            return
        except ImageResearchOutputTruncatedChatError:
            await self._response_sender.send(
                message,
                "圖片分析輸出未完整完成，暫時無法進行可靠搜尋，請稍後再試。",
            )
            return
        except ImageResearchSchemaInvalidChatError:
            await self._response_sender.send(
                message,
                "圖片分析結果格式異常，暫時無法完成辨識。",
            )
            return
        except (ImageResearchProviderTimeoutChatError, ImageResearchProviderChatError):
            await self._response_sender.send(
                message, "圖片分析暫時失敗，請稍後再試。"
            )
            return
        except ImageResearchSearchChatError as error:
            await self._response_sender.send(
                message,
                image_research_search_fallback_message(error.fallback_entity_type),
            )
            return
        except SearchInsufficientEvidenceChatError:
            await self._response_sender.send(
                message,
                "目前資訊不足以進行可靠搜尋，請提供更明確的名稱、型號或可見文字。",
            )
            return
        except SearchQuotaChatError as error:
            await self._response_sender.send(
                message,
                "你今天的 Web Search 配額已用完。"
                if error.reason == "user_daily_search_quota"
                else "此伺服器今天的 Web Search 配額已用完。"
                if error.reason == "guild_daily_search_quota"
                else "Web Search 請求過於頻繁，請稍後再試。",
            )
            return
        except SearchExecutionChatError:
            await self._response_sender.send(message, "這次搜尋沒有成功完成，請稍後再試。")
            return
        except UserInputTooLargeError:
            await self._response_sender.send(message, "你的訊息太長，請縮短後再試。")
            return
        except PromptTooLargeError:
            await self._response_sender.send(
                message,
                "目前提示詞長度超出可用範圍，請聯絡 Bot 管理者調整設定。",
            )
            return
        except ChatTimeoutError:
            await self._response_sender.send(message, "回覆逾時，請稍後再試。")
            return
        except ProviderQueueTimeoutChatError:
            await self._response_sender.send(
                message, "目前 AI 請求較多，請稍後再試。"
            )
            return
        except EmptyChatResponseError:
            await self._response_sender.send(
                message, "目前沒有可用回覆，請稍後再試。"
            )
            return
        except ImageAnalysisTooLargeError:
            await self._response_sender.send(message, IMAGE_ANALYSIS_TOO_LARGE_MESSAGE)
            return
        except ImageAnalysisTotalSizeError:
            await self._response_sender.send(
                message, IMAGE_ANALYSIS_TOTAL_TOO_LARGE_MESSAGE
            )
            return
        except ImageAnalysisError as error:
            if error.failure_code is ProviderFailureCode.QUOTA_EXHAUSTED:
                await self._response_sender.send(
                    message,
                    _provider_failure_message(error.failure_code, image=True),
                )
            else:
                await self._response_sender.send(message, IMAGE_ANALYSIS_FAILED_MESSAGE)
            return
        except VisionUnavailableError:
            await self._response_sender.send(message, IMAGE_VISUAL_NOT_ENABLED_MESSAGE)
            return
        except ChatProviderError as error:
            await self._response_sender.send(
                message, _provider_failure_message(error.failure_code, image=False)
            )
            return
        except ChatServiceError:
            await self._response_sender.send(
                message, "抱歉，目前無法取得 AI 回覆，請稍後再試。"
            )
            return

        response_text = result.response_text
        if result.image_analysis_unavailable:
            response_text = f"{response_text}\n\n{IMAGE_VISUAL_NOT_ENABLED_MESSAGE}"
        if result.reply_images_unavailable:
            response_text = f"{response_text}\n\n{REPLY_IMAGE_UNAVAILABLE_NOTE}"
        delivery = await self._send_response(message, response_text)
        delivered_chunks = delivery[0]
        await self._write_image_research_trace(
            result=result,
            request=request,
            response_message_id=delivery[1],
            final_answer=response_text,
        )
        await self._write_text_search_trace(
            result=result,
            response_message_id=delivery[1],
        )
        self._log_success(
            message=message,
            identity=identity,
            key=key,
            trigger_type=trigger_type,
            name_match=name_match,
            reply_context=reply_context,
            reply_resolution_outcome=resolved_reply.outcome,
            reply_deduplicated_from_ambient=reply_deduplicated_from_ambient,
            ambient_messages=ambient_messages,
            current_image_count=len(current_images),
            reply_image_count=len(reply_images),
            reply_images_failed=reply_image_result.failed,
            delivered_chunks=delivered_chunks,
        )

    async def _send_response(
        self, message: discord.Message, response_text: str
    ) -> tuple[int, int | None]:
        """Deliver one response while retaining its first message ID when available.

        Test and alternate senders that implement only the pre-existing ``send``
        method remain supported.  The ID is an ephemeral link to a short-lived
        diagnostic trace, never Discord conversation state.
        """
        send_with_details = getattr(self._response_sender, "send_with_details", None)
        if callable(send_with_details):
            delivery = await send_with_details(message, response_text)
            delivered_chunks = getattr(delivery, "delivered_chunks", 0)
            response_message_id = getattr(delivery, "response_message_id", None)
            return (
                int(delivered_chunks) if type(delivered_chunks) is int else 0,
                response_message_id if type(response_message_id) is int else None,
            )
        return await self._response_sender.send(message, response_text), None

    async def _write_image_research_trace(
        self,
        *,
        result: ChatResult,
        request: ChatRequest,
        response_message_id: int | None,
        final_answer: str,
    ) -> None:
        """Best-effort trace persistence that can never fail a completed chat."""
        repository = self._image_research_trace_repository
        image_result = result.image_research_result
        if repository is None or image_result is None:
            return
        try:
            await repository.write(
                request_id=result.request_id or request.request_id,
                request_message_id=request.source_message_id,
                response_message_id=response_message_id,
                intent="image_research",
                result=image_result,
                final_answer=final_answer,
            )
        except Exception as error:
            logger.warning(
                "Image research diagnostic trace write failed error_type=%s.",
                type(error).__name__,
            )

    async def _write_text_search_trace(
        self, *, result: ChatResult, response_message_id: int | None,
    ) -> None:
        """Persist the bounded text-search trace only after Discord delivery."""
        repository = self._text_search_trace_repository
        payload = result.text_search_trace_payload
        if repository is None or not isinstance(payload, TextSearchTracePayload):
            return
        try:
            await repository.write(payload, response_message_id)
        except Exception as error:
            logger.warning(
                "Text search diagnostic trace write failed error_type=%s.",
                type(error).__name__,
            )

    @staticmethod
    def _is_source_request(content: str) -> bool:
        """Recognize a narrow, explicit request for the prior identification's sources."""
        normalized = content.casefold()
        return any(
            term in normalized
            for term in (
                "來源",
                "你怎麼知道",
                "有連結",
                "連結",
                "證據",
                "link",
                "links",
                "reference",
                "references",
                "source",
                "sources",
            )
        )

    async def _reply_with_trace_sources(
        self, message: discord.Message, resolved_reply: ReplyResolutionResult) -> bool:
        """Answer an explicit source request from an unexpired, bounded trace only."""
        response_message_id = getattr(resolved_reply.message, "id", None)
        if type(response_message_id) is not int:
            return False
        image_repository = self._image_research_trace_repository
        text_repository = self._text_search_trace_repository
        if image_repository is None and text_repository is None:
            return False
        image_trace = None
        text_trace = None
        try:
            if image_repository is not None:
                image_trace = await image_repository.get_by_response_message_id(response_message_id)
            if text_repository is not None:
                text_trace = await text_repository.get_by_response_message_id(response_message_id)
        except Exception as error:
            logger.warning(
                "Research diagnostic trace reply lookup failed error_type=%s.",
                type(error).__name__,
            )
            return False
        if image_trace is not None:
            return await self._send_image_trace_sources(message, image_trace)
        if text_trace is not None:
            return await self._send_text_trace_sources(message, text_trace)
        if image_repository is not None and text_repository is not None:
            await self._response_sender.send(
                message, "這次回覆的暫存來源已過期，需要重新搜尋。"
            )
            return True
        if image_repository is not None:
            await self._response_sender.send(
                message, "這次辨識的暫存來源已過期，需要重新搜尋圖片。"
            )
            return True

        await self._response_sender.send(
            message, "這次搜尋的暫存來源已過期，需要重新搜尋。"
        )
        return True

    async def _send_image_trace_sources(self, message: discord.Message, trace: object) -> bool:
        """Keep the existing image trace presentation unchanged."""
        supporting_evidence = getattr(trace, "supporting_evidence", ())

        lines: list[str] = []
        for source in supporting_evidence[:3]:
            title = source.get("title")
            domain = source.get("source_domain")
            target_url = source.get("target_url")
            if not all(isinstance(value, str) and value.strip() for value in (title, domain, target_url)):
                continue
            lines.append(f"- [{title}]({target_url}) — {domain}")
        if not lines:
            await self._response_sender.send(message, "這次辨識沒有可顯示的支持來源。")
            return True
        await self._response_sender.send(message, "這次辨識的來源：\n" + "\n".join(lines))
        return True

    async def _send_text_trace_sources(self, message: discord.Message, trace: object) -> bool:
        """Show only source rows which supported the retained text answer."""
        lines: list[str] = []
        for source in getattr(trace, "selected_evidence", ())[:3]:
            title = source.get("title") if isinstance(source, dict) else None
            domain = source.get("source_domain") if isinstance(source, dict) else None
            target_url = source.get("target_url") if isinstance(source, dict) else None
            if not all(isinstance(value, str) and value.strip() for value in (title, domain, target_url)):
                continue
            lines.append(f"- [{title}]({target_url}) — {domain}")
        if not lines:
            await self._response_sender.send(message, "這次搜尋沒有可顯示的支持來源。")
            return True
        await self._response_sender.send(message, "這次搜尋的來源：\n" + "\n".join(lines))
        return True

    @staticmethod
    def _rate_limit_message(error: RateLimitedChatError) -> str:
        seconds = max(1, math.ceil(error.decision.retry_after_seconds or 1))
        if error.decision.reason == "user_images_per_minute":
            return f"圖片分析請求過於頻繁，請在約 {seconds} 秒後再試。"
        return f"訊息有點太快了，請在約 {seconds} 秒後再試。"

    async def _extract_images(
        self, message: discord.Message
    ) -> tuple[ImageInput, ...] | None:
        """Return current-message image inputs or send one friendly validation error."""
        if self._image_attachment_service is None:
            return ()
        try:
            return await self._image_attachment_service.extract_from_message(message)
        except ImageAttachmentError as error:
            logger.warning(
                "Natural message image validation message_id=%s "
                "validated_current_image_count=0 rejected_attachment_count=%d "
                "rejection_category=%s reply_image_count=not_loaded.",
                getattr(message, "id", None),
                len(getattr(message, "attachments", ())),
                type(error).__name__,
            )
            await self._response_sender.send(
                message, self._friendly_image_error_message(error)
            )
            return None

    def _friendly_image_error_message(self, error: ImageAttachmentError) -> str:
        if isinstance(error, ImageLimitExceededError):
            assert self._image_attachment_service is not None
            return (
                "一次最多可處理 "
                f"{self._image_attachment_service.settings.max_images_per_message} 張圖片。"
            )
        if isinstance(error, ImageFileTooLargeError):
            return "圖片檔案太大，請壓縮後再試。"
        if isinstance(error, ImageTotalSizeExceededError):
            return "本次圖片總容量過大，請減少圖片數量或壓縮後再試。"
        if isinstance(error, UnsupportedImageMediaTypeError):
            return "目前只支援 JPEG、PNG 與 WEBP 圖片。"
        if isinstance(error, ImageMediaTypeMismatchError):
            return "圖片檔案格式無效或與宣告類型不符。"
        if isinstance(error, ImageDownloadError):
            return "圖片下載失敗，請稍後重新上傳。"
        return "圖片下載失敗，請稍後重新上傳。"

    async def _resolve_reply_context(
        self, message: discord.Message
    ) -> ReplyResolutionResult:
        """Resolve one reply target once, retaining Discord data only locally."""
        reference = getattr(message, "reference", None)
        reference_message_id = getattr(reference, "message_id", None)
        if reference is None:
            return ReplyResolutionResult(
                ReplyResolutionOutcome(ReplyResolutionStatus.NO_REFERENCE)
            )
        if type(reference_message_id) is not int or reference_message_id <= 0:
            return ReplyResolutionResult(
                ReplyResolutionOutcome(ReplyResolutionStatus.REFERENCE_MALFORMED)
            )

        referenced_message = getattr(reference, "resolved", None)
        resolution_status = ReplyResolutionStatus.RESOLVED_FROM_REFERENCE
        if not self._has_complete_reply_message(referenced_message):
            cached_message = self._cached_reply_message(reference)
            if self._has_complete_reply_message(cached_message):
                referenced_message = cached_message
                resolution_status = ReplyResolutionStatus.RESOLVED_FROM_CACHE
            else:
                fetch_message = getattr(message.channel, "fetch_message", None)
                if not callable(fetch_message):
                    return ReplyResolutionResult(
                        ReplyResolutionOutcome(ReplyResolutionStatus.REFERENCE_UNAVAILABLE)
                    )
                try:
                    referenced_message = await fetch_message(reference_message_id)
                except discord.NotFound:
                    return ReplyResolutionResult(
                        ReplyResolutionOutcome(ReplyResolutionStatus.REFERENCE_UNAVAILABLE)
                    )
                except discord.Forbidden:
                    logger.warning(
                        "Reply target fetch forbidden channel_id=%s reference_message_id=%s.",
                        getattr(message.channel, "id", None),
                        reference_message_id,
                        exc_info=True,
                    )
                    return ReplyResolutionResult(
                        ReplyResolutionOutcome(ReplyResolutionStatus.REFERENCE_FORBIDDEN)
                    )
                except (discord.HTTPException, discord.ClientException, OSError):
                    logger.warning(
                        "Reply target fetch failed channel_id=%s reference_message_id=%s "
                        "error_type=discord_or_io_error.",
                        getattr(message.channel, "id", None),
                        reference_message_id,
                        exc_info=True,
                    )
                    return ReplyResolutionResult(
                        ReplyResolutionOutcome(ReplyResolutionStatus.REFERENCE_HTTP_FAILED)
                    )
                except Exception:
                    logger.warning(
                        "Reply target fetch failed channel_id=%s reference_message_id=%s "
                        "error_type=unexpected_error.",
                        getattr(message.channel, "id", None),
                        reference_message_id,
                        exc_info=True,
                    )
                    return ReplyResolutionResult(
                        ReplyResolutionOutcome(ReplyResolutionStatus.REFERENCE_HTTP_FAILED)
                    )
                resolution_status = ReplyResolutionStatus.FETCHED_FROM_CHANNEL

        author = getattr(referenced_message, "author", None)
        author_id = getattr(author, "id", None)
        if type(author_id) is not int:
            return ReplyResolutionResult(
                ReplyResolutionOutcome(ReplyResolutionStatus.REFERENCE_MALFORMED)
            )
        author_type = self._reply_author_type(referenced_message, author_id)
        display_name = getattr(author, "display_name", None)
        if not isinstance(display_name, str) or not display_name.strip():
            display_name = str(author_id)
        content = getattr(referenced_message, "content", "")
        created_at = getattr(referenced_message, "created_at", None)
        context = ReplyContext(
            message_id=reference_message_id,
            author_id=author_id,
            author_display_name=display_name,
            author_type=author_type,
            content=content if isinstance(content, str) else "",
            created_at=created_at if isinstance(created_at, datetime) else None,
        )
        return ReplyResolutionResult(
            outcome=ReplyResolutionOutcome(resolution_status),
            context=context,
            message=referenced_message,
        )

    def _reply_author_type(
        self, referenced_message: object, author_id: int
    ) -> ReplyAuthorType:
        if getattr(referenced_message, "webhook_id", None) is not None:
            return ReplyAuthorType.WEBHOOK
        if self._bot_user_id is not None and author_id == self._bot_user_id:
            return ReplyAuthorType.BOT_SELF
        if getattr(getattr(referenced_message, "author", None), "bot", False):
            return ReplyAuthorType.OTHER_BOT
        return ReplyAuthorType.HUMAN

    @staticmethod
    def _usable_reply_context(reply_context: ReplyContext | None) -> ReplyContext | None:
        if reply_context is None:
            return None
        if reply_context.author_type in {
            ReplyAuthorType.BOT_SELF,
            ReplyAuthorType.HUMAN,
            ReplyAuthorType.OTHER_BOT,
            ReplyAuthorType.WEBHOOK,
        }:
            return reply_context
        return None

    def _explicit_mentions(
        self, message: discord.Message
    ) -> tuple[AddressingParticipant, ...]:
        """Copy authoritative current-message Discord mentions into plain values."""
        mentions: list[AddressingParticipant] = []
        seen_user_ids: set[int] = set()
        for mentioned_user in tuple(getattr(message, "mentions", ())):
            user_id = getattr(mentioned_user, "id", None)
            if type(user_id) is not int or user_id <= 0 or user_id in seen_user_ids:
                continue
            try:
                identity = DiscordUserIdentity.from_discord_user(mentioned_user)
            except (TypeError, ValueError):
                continue
            if self._bot_user_id is not None and user_id == self._bot_user_id:
                actor_type = DiscordActorType.BOT_SELF
            elif bool(getattr(mentioned_user, "bot", False)):
                actor_type = DiscordActorType.OTHER_BOT
            else:
                actor_type = DiscordActorType.HUMAN
            mentions.append(
                AddressingParticipant(
                    user_id=identity.user_id,
                    display_name=identity.display_name,
                    actor_type=actor_type,
                )
            )
            seen_user_ids.add(user_id)
        return tuple(mentions)

    def _addressing_context(
        self,
        *,
        identity: DiscordUserIdentity,
        explicit_mentions: tuple[AddressingParticipant, ...],
        trigger_sources: tuple[TriggerSource, ...],
        self_addressed: bool,
        reply_target: ReplyContext | None,
    ) -> AddressingContext | None:
        """Build request-local addressing when the trusted self ID is available."""
        if self._bot_user_id is None:
            return None
        self_bot = AddressingParticipant(
            user_id=self._bot_user_id,
            display_name=self._message_trigger.names[0],
            actor_type=DiscordActorType.BOT_SELF,
        )
        canonical_mentions = tuple(
            self_bot if participant.user_id == self._bot_user_id else participant
            for participant in explicit_mentions
        )
        return AddressingContext(
            requester=AddressingParticipant(
                user_id=identity.user_id,
                display_name=identity.display_name,
                actor_type=DiscordActorType.HUMAN,
            ),
            self_bot=self_bot,
            trigger_sources=trigger_sources,
            self_addressed=self_addressed,
            explicit_mentions=canonical_mentions,
            reply_target=reply_target,
        )

    def _leading_self_mention_end(self, content: str) -> int | None:
        """Return the trusted direct-address offset after leading self mentions."""
        if self._bot_user_id is None:
            return None
        offset = len(content) - len(content.lstrip())
        tokens = (f"<@{self._bot_user_id}>", f"<@!{self._bot_user_id}>")
        removed_self_mention = False
        while True:
            token = next(
                (item for item in tokens if content.startswith(item, offset)),
                None,
            )
            if token is None:
                break
            removed_self_mention = True
            offset += len(token)
            while offset < len(content) and content[offset].isspace():
                offset += 1
        return offset if removed_self_mention else None

    @staticmethod
    def _has_author_id(message: object) -> bool:
        return type(getattr(getattr(message, "author", None), "id", None)) is int

    @classmethod
    def _has_complete_reply_message(cls, message: object) -> bool:
        """Require attachment metadata too, so a sparse resolved reply is fetched once."""
        return cls._has_author_id(message) and hasattr(message, "attachments")

    @staticmethod
    def _cached_reply_message(reference: object) -> object | None:
        """Read Discord's request-local cached reply target without trusting failures."""
        try:
            return getattr(reference, "cached_message", None)
        except Exception:
            return None

    @staticmethod
    def _trigger_type(
        name_match: TriggerMatch | None,
        reply_context: ReplyContext | None,
        self_mentioned: bool,
    ) -> str:
        if reply_context is not None and reply_context.author_type is ReplyAuthorType.BOT_SELF:
            return "reply_to_bot"
        if name_match is not None and reply_context is not None:
            return "name_with_user_reply"
        if self_mentioned and name_match is None:
            return "self_mention"
        return "name"

    def _log_success(
        self,
        *,
        message: discord.Message,
        identity: DiscordUserIdentity,
        key: object,
        trigger_type: str,
        name_match: TriggerMatch | None,
        reply_context: ReplyContext | None,
        reply_resolution_outcome: ReplyResolutionOutcome,
        reply_deduplicated_from_ambient: bool,
        ambient_messages: tuple[AmbientMessage, ...],
        current_image_count: int,
        reply_image_count: int,
        reply_images_failed: bool,
        delivered_chunks: int,
    ) -> None:
        logger.info(
            "Natural message trigger handled trigger_type=%s trigger_name=%s "
            "trigger_mode=%s ambient_message_count_requested=%d "
            "ambient_message_count_loaded=%d reply_context_present=%s "
            "reply_author_type=%s reply_author_id=%s reply_text_length=%d "
            "reply_resolution_status=%s reply_target_retrieved=%s "
            "reply_deduplicated_from_ambient=%s current_image_count=%d "
            "reply_image_count=%d reply_images_failed=%s image_source_order=reply_then_current "
            "guild_id=%s "
            "channel_id=%s requester_user_id=%s key_hash=%s response_chunk_count=%d",
            trigger_type,
            name_match.matched_name if name_match is not None else None,
            self._message_trigger.mode.value,
            self._ambient_context_loader.message_count,
            len(ambient_messages),
            reply_context is not None,
            reply_context.author_type.value if reply_context is not None else None,
            reply_context.author_id if reply_context is not None else None,
            len(reply_context.content) if reply_context is not None else 0,
            reply_resolution_outcome.status.value,
            reply_resolution_outcome.target_retrieved,
            reply_deduplicated_from_ambient,
            current_image_count,
            reply_image_count,
            reply_images_failed,
            message.guild.id if message.guild is not None else None,
            message.channel.id,
            identity.user_id,
            _key_hash(key),
            delivered_chunks,
        )


def _deduplicate_reply_from_ambient(
    ambient_messages: tuple[AmbientMessage, ...],
    reply_context: ReplyContext | None,
) -> tuple[tuple[AmbientMessage, ...], bool]:
    """Keep an explicit reply quote and remove its ambient duplicate deterministically."""
    if reply_context is None:
        return ambient_messages, False
    filtered_messages: list[AmbientMessage] = []
    removed = False
    for ambient in ambient_messages:
        if _same_reply_source(ambient, reply_context):
            removed = True
            continue
        filtered_messages.append(ambient)
    return tuple(filtered_messages), removed


def _same_reply_source(ambient: AmbientMessage, reply_context: ReplyContext) -> bool:
    if ambient.message_id == reply_context.message_id:
        return True
    if ambient.author_id != reply_context.author_id:
        return False
    if _normalize_message_content(ambient.content) != _normalize_message_content(
        reply_context.content
    ):
        return False
    if ambient.created_at is None or reply_context.created_at is None:
        return False
    return abs((ambient.created_at - reply_context.created_at).total_seconds()) <= 300


def _normalize_message_content(content: str) -> str:
    return " ".join(content.split())


def _key_hash(key: object) -> str:
    return hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:12]
