"""Discord slash-command transport adapter for the shared chat service."""

import logging
import math
import re

import discord

from services.chat_service import (
    ApplicationDrainingChatError,
    ChatRequest,
    ChatProviderError,
    ChatService,
    ChatServiceError,
    ContextMemoryLoadChatError,
    ChatTimeoutError,
    CostLimitExceededError,
    DailyChatQuotaExceededError,
    DailyImageQuotaExceededError,
    EmptyChatResponseError,
    ImageAnalysisError,
    ProviderQueueTimeoutChatError,
    RateLimitedChatError,
    SearchInsufficientEvidenceChatError,
    SearchExecutionChatError,
    SearchQuotaChatError,
    SearchProviderUnavailableChatError,
    ImageResearchInsufficientChatError,
    ImageResearchOutputTruncatedChatError,
    ImageResearchProviderChatError,
    ImageResearchProviderTimeoutChatError,
    ImageResearchSchemaInvalidChatError,
    ImageResearchSearchChatError,
    image_research_insufficient_fallback_message,
    image_research_search_fallback_message,
)
from services.llm.provider_error_classification import ProviderFailureCode
from services.context_key_factory import ContextKeyFactory
from services.context_manager import ContextManager, ConversationKey
from services.context_scope import ContextScope
from services.conversation_formatter import ConversationFormatter
from services.discord_identity import DiscordUserIdentity
from services.llm.base import LLMProvider
from services.prompt_budget import (
    PromptBudgetManager,
    PromptTooLargeError,
    UserInputTooLargeError,
)
from services.prompt_builder import PromptBuilder
from services.summary_coordinator import SummaryCoordinator
from services.maintenance.guard import MaintenanceModeActiveError, MaintenanceRequestGuard


DEFAULT_REQUEST_TIMEOUT_SECONDS = 30.0
DISCORD_MESSAGE_LIMIT = 2000
_CODE_FENCE_PATTERN = re.compile(r"(?m)^[ \t]*```[^\r\n]*")
logger = logging.getLogger(__name__)


class ChatHandler:
    """Adapt `/ask` interactions to one transport-independent ChatService."""

    def __init__(
        self,
        chat_service_or_provider: ChatService | LLMProvider,
        prompt_builder: PromptBuilder | None = None,
        context_manager: ContextManager | None = None,
        prompt_budget_manager: PromptBudgetManager | None = None,
        summary_coordinator: SummaryCoordinator | None = None,
        *,
        request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        context_key_factory: ContextKeyFactory | None = None,
        conversation_formatter: ConversationFormatter | None = None,
        maintenance_guard: MaintenanceRequestGuard | None = None,
    ) -> None:
        if isinstance(chat_service_or_provider, ChatService):
            self._chat_service = chat_service_or_provider
            self._legacy_context_manager = None
            self._maintenance_guard = maintenance_guard
            return

        if (
            prompt_builder is None
            or context_manager is None
            or prompt_budget_manager is None
        ):
            raise ValueError("Legacy dependency construction requires all chat dependencies.")
        factory = context_key_factory or ContextKeyFactory(ContextScope.USER_CHANNEL)
        formatter = conversation_formatter or ConversationFormatter()
        self._chat_service = ChatService(
            chat_service_or_provider,
            prompt_builder,
            context_manager,
            prompt_budget_manager,
            summary_coordinator,
            factory,
            formatter,
            request_timeout_seconds=request_timeout_seconds,
        )
        self._legacy_context_manager = context_manager
        self._maintenance_guard = maintenance_guard

    async def handle_ask(
        self, interaction: discord.Interaction, message: str
    ) -> None:
        """Generate one response using the shared core and interaction defer/followup."""
        if self._maintenance_guard is not None:
            try:
                self._maintenance_guard.check_available()
            except MaintenanceModeActiveError:
                await interaction.response.send_message(
                    self._maintenance_guard.public_message, ephemeral=True
                )
                return
        if not message.strip():
            await interaction.response.send_message("請輸入要詢問的內容。", ephemeral=True)
            return

        identity = DiscordUserIdentity.from_discord_user(interaction.user)
        key = self._conversation_key(interaction, identity)
        if key is None:
            await interaction.response.send_message(
                "無法辨識目前頻道，請稍後再試。", ephemeral=True
            )
            return

        request = ChatRequest(
            conversation_key=key,
            user_identity=identity,
            raw_user_message=message,
            trigger_type="admin_slash",
            source_message_id=getattr(interaction, "id", None),
            source_message_occurred_at_utc=getattr(interaction, "created_at", None),
        )
        try:
            request = await self._chat_service.preflight(request)
        except ApplicationDrainingChatError:
            await interaction.response.send_message(
                "AMaS 正在重新啟動或維護中，請稍後再試。", ephemeral=True
            )
            return
        except RateLimitedChatError as error:
            seconds = max(1, math.ceil(error.decision.retry_after_seconds or 1))
            message_text = (
                f"圖片分析請求過於頻繁，請在約 {seconds} 秒後再試。"
                if error.decision.reason == "user_images_per_minute"
                else f"訊息有點太快了，請在約 {seconds} 秒後再試。"
            )
            await interaction.response.send_message(message_text, ephemeral=True)
            return
        except DailyImageQuotaExceededError as error:
            await interaction.response.send_message(
                "你今天的圖片分析配額已用完，請明天再試。"
                if error.reason == "user_daily_image_quota"
                else "此伺服器今天的圖片分析配額已用完，請明天再試。",
                ephemeral=True,
            )
            return
        except DailyChatQuotaExceededError as error:
            await interaction.response.send_message(
                _daily_chat_quota_message(error.reason), ephemeral=True
            )
            return
        except CostLimitExceededError:
            await interaction.response.send_message(
                "今日 AI 使用預算已達設定上限，請稍後再試。",
                ephemeral=True,
            )
            return
        except ChatServiceError:
            await interaction.response.send_message(
                "抱歉，目前無法取得 AI 回覆，請稍後再試。", ephemeral=True
            )
            return

        await interaction.response.defer(thinking=True)
        try:
            result = await self._chat_service.chat(request)
        except ApplicationDrainingChatError:
            await interaction.followup.send("AMaS 正在重新啟動或維護中，請稍後再試。")
            return
        except ContextMemoryLoadChatError:
            await interaction.followup.send("目前無法載入此頻道的對話記憶，請稍後再試。")
            return
        except DailyChatQuotaExceededError as error:
            await interaction.followup.send(_daily_chat_quota_message(error.reason))
            return
        except SearchProviderUnavailableChatError:
            await interaction.followup.send("Web Search 目前尚未設定可用的搜尋服務。")
            return
        except ImageResearchInsufficientChatError as error:
            await interaction.followup.send(
                image_research_insufficient_fallback_message(
                    error.fallback_entity_type
                )
            )
            return
        except ImageResearchOutputTruncatedChatError:
            await interaction.followup.send(
                "圖片分析輸出未完整完成，暫時無法進行可靠搜尋，請稍後再試。"
            )
            return
        except ImageResearchSchemaInvalidChatError:
            await interaction.followup.send(
                "圖片分析結果格式異常，暫時無法完成辨識。"
            )
            return
        except (ImageResearchProviderTimeoutChatError, ImageResearchProviderChatError):
            await interaction.followup.send("圖片分析暫時失敗，請稍後再試。")
            return
        except ImageResearchSearchChatError as error:
            await interaction.followup.send(
                image_research_search_fallback_message(error.fallback_entity_type)
            )
            return
        except SearchInsufficientEvidenceChatError:
            await interaction.followup.send(
                "目前資訊不足以進行可靠搜尋，請提供更明確的名稱、型號或可見文字。"
            )
            return
        except SearchQuotaChatError as error:
            await interaction.followup.send(
                "你今天的 Web Search 配額已用完。"
                if error.reason == "user_daily_search_quota"
                else "此伺服器今天的 Web Search 配額已用完。"
                if error.reason == "guild_daily_search_quota"
                else "Web Search 請求過於頻繁，請稍後再試。"
            )
            return
        except SearchExecutionChatError:
            await interaction.followup.send("這次搜尋沒有成功完成，請稍後再試。")
            return
        except UserInputTooLargeError:
            logger.warning("User input rejected because it exceeded the configured limit.")
            await interaction.followup.send("你的訊息太長，請縮短後再試。")
            return
        except PromptTooLargeError:
            logger.error("Prompt rejected because it exceeded the available input budget.")
            await interaction.followup.send(
                "目前提示詞長度超出可用範圍，請聯絡 Bot 管理者調整設定。"
            )
            return
        except ChatTimeoutError:
            logger.error("LLM request timed out; details were logged by ChatService.")
            await interaction.followup.send("抱歉，回覆逾時，請稍後再試。")
            return
        except ChatProviderError as error:
            logger.error(
                "LLM provider request failed failure_code=%s.",
                error.failure_code.value,
            )
            await interaction.followup.send(
                _provider_failure_message(error.failure_code, image=isinstance(error, ImageAnalysisError))
            )
            return
        except ProviderQueueTimeoutChatError:
            await interaction.followup.send("目前 AI 請求較多，請稍後再試。")
            return
        except EmptyChatResponseError:
            logger.error("LLM returned an empty response.")
            await interaction.followup.send("目前沒有可用回覆，請稍後再試。")
            return
        except ChatServiceError:
            logger.error("LLM request failed; details were logged by ChatService.")
            await interaction.followup.send("抱歉，目前無法取得 AI 回覆，請稍後再試。")
            return

        for chunk in split_discord_message(result.response_text):
            await interaction.followup.send(chunk)

    async def handle_clear(self, interaction: discord.Interaction) -> None:
        """Legacy helper retained only for pre-Phase-10 unit-test compatibility."""
        if self._legacy_context_manager is None:
            raise RuntimeError("Context clearing is handled by the guarded admin command.")
        identity = DiscordUserIdentity.from_discord_user(interaction.user)
        key = self._conversation_key(interaction, identity)
        if key is None:
            await interaction.response.send_message(
                "無法辨識目前頻道，請稍後再試。", ephemeral=True
            )
            return
        await interaction.response.defer()
        async with self._legacy_context_manager.request_scope(key):
            await self._legacy_context_manager.clear(key)
        await interaction.followup.send("已清除目前對話的短期上下文。")

    def _conversation_key(
        self, interaction: discord.Interaction, identity: DiscordUserIdentity
    ) -> ConversationKey | None:
        if interaction.channel_id is None:
            return None
        return self._chat_service.context_key_factory.create(
            guild_id=interaction.guild_id,
            channel_id=interaction.channel_id,
            identity=identity,
        )


def _daily_chat_quota_message(reason: str) -> str:
    if reason == "user_daily_chat_quota":
        return "你今天的一般聊天額度已用完，將於明天 00:00（台北時間）重設。"
    if reason in {"user_daily_input_token_quota", "user_daily_output_token_quota"}:
        return "你今天的文字 Token 額度已用完，將於明天 00:00（台北時間）重設。"
    return "目前服務的全域使用額度已達設定上限，請稍後再試。"


def _provider_failure_message(code: ProviderFailureCode, *, image: bool) -> str:
    if code in {ProviderFailureCode.QUOTA_EXHAUSTED, ProviderFailureCode.BILLING_DISABLED}:
        return "圖片理解服務目前額度不足，暫時無法分析圖片。" if image else "目前文字模型的 API 額度已用完，暫時無法產生回答。"
    if code is ProviderFailureCode.AUTHENTICATION_FAILED:
        return "AI 服務設定暫時不可用，請通知管理者。"
    if code is ProviderFailureCode.RATE_LIMITED:
        return "AI 服務目前請求較多，請稍後再試。"
    if code in {ProviderFailureCode.TIMEOUT, ProviderFailureCode.NETWORK_ERROR, ProviderFailureCode.PROVIDER_UNAVAILABLE}:
        return "AI 服務暫時不可用，請稍後再試。"
    return "抱歉，目前無法取得 AI 回覆，請稍後再試。"


def split_discord_message(
    content: str, *, limit: int = DISCORD_MESSAGE_LIMIT
) -> list[str]:
    """Split text into Discord-safe messages while balancing fenced code blocks."""
    if limit < 10:
        raise ValueError("limit must be at least 10 characters.")
    if not content:
        return [content]

    chunks: list[str] = []
    remaining = content
    open_fence: str | None = None
    while remaining:
        prefix = f"{open_fence}\n" if open_fence is not None else ""
        body_limit = limit - len(prefix) - 4
        if body_limit <= 0:
            raise ValueError("limit is too short for the active code fence.")
        if len(remaining) <= body_limit:
            body = remaining
            remaining = ""
        else:
            split_at = _find_split_position(remaining, body_limit)
            body = remaining[:split_at]
            remaining = remaining[split_at:]
        open_fence = _updated_open_fence(body, open_fence)
        chunk = f"{prefix}{body}"
        if open_fence is not None:
            chunk = f"{chunk}\n```"
        chunks.append(chunk)
    return chunks


def _find_split_position(content: str, maximum: int) -> int:
    newline_position = content.rfind("\n", 0, maximum)
    if newline_position >= 0:
        return newline_position + 1
    space_position = content.rfind(" ", 0, maximum)
    if space_position >= 0:
        return space_position + 1
    return maximum


def _updated_open_fence(content: str, open_fence: str | None) -> str | None:
    for match in _CODE_FENCE_PATTERN.finditer(content):
        open_fence = match.group(0).strip() if open_fence is None else None
    return open_fence
