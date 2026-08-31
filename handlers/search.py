"""Discord slash-command adapter for the Phase 17A search policy baseline."""

from datetime import datetime, timezone
from uuid import uuid4

import discord

from handlers.chat import split_discord_message
from services.chat_service import (
    ChatRequest, ChatService, ChatServiceError, SearchExecutionChatError,
    SearchInsufficientEvidenceChatError, SearchProviderUnavailableChatError,
    SearchQuotaChatError,
)
from services.discord_identity import DiscordUserIdentity
from services.image_attachment_service import ImageAttachmentError, ImageAttachmentService
from services.search.models import (
    SearchExecutionContext,
    SearchOverride,
    SearchPolicyInput,
)
from services.search.search_orchestrator import (
    SearchDisabledError,
    SearchExecutionFailedError,
    SearchInsufficientEvidenceError,
    SearchOrchestrator,
    SearchProviderUnavailableError,
)
from services.maintenance.guard import MaintenanceModeActiveError, MaintenanceRequestGuard


SEARCH_DISABLED_MESSAGE = "Web Search 目前未啟用。"
SEARCH_UNAVAILABLE_MESSAGE = "Web Search 目前尚未設定可用的搜尋服務。"
SEARCH_INSUFFICIENT_MESSAGE = "目前資訊不足以進行可靠搜尋，請提供更明確的名稱、型號或可見文字。"
SEARCH_FAILED_MESSAGE = "這次搜尋沒有成功完成，請稍後再試。"


class SearchHandler:
    """Run `/search` without mutating conversation, summary, or memory state."""

    def __init__(
        self,
        orchestrator: SearchOrchestrator | ChatService,
        image_attachment_service: ImageAttachmentService | None = None,
        maintenance_guard: MaintenanceRequestGuard | None = None,
    ) -> None:
        self._orchestrator = orchestrator
        self._image_attachment_service = image_attachment_service
        self._maintenance_guard = maintenance_guard

    async def handle_search(
        self,
        interaction: discord.Interaction,
        query: str,
        image: discord.Attachment | None = None,
    ) -> None:
        if self._maintenance_guard is not None:
            try:
                self._maintenance_guard.check_available()
            except MaintenanceModeActiveError:
                await interaction.response.send_message(
                    self._maintenance_guard.public_message, ephemeral=True
                )
                return
        if isinstance(self._orchestrator, ChatService):
            await self._handle_chat_search(interaction, query, image)
            return
        if not query.strip():
            await interaction.response.send_message("請輸入要搜尋的內容。", ephemeral=True)
            return
        identity = DiscordUserIdentity.from_discord_user(interaction.user)
        images = ()
        if image is not None:
            if self._image_attachment_service is None:
                await interaction.response.send_message(
                    "目前無法處理搜尋附帶的圖片。", ephemeral=True
                )
                return
            try:
                images = await self._image_attachment_service.extract_from_attachments(
                    (image,),
                    source_message_id=interaction.id,
                    source_author_id=identity.user_id,
                )
            except ImageAttachmentError:
                await interaction.response.send_message(
                    "圖片無法安全讀取，請確認格式與大小後再試。", ephemeral=True
                )
                return
        await interaction.response.defer(thinking=True)
        try:
            result = await self._orchestrator.run(
                SearchPolicyInput(
                    user_text=query,
                    has_images=bool(images),
                    image_count=len(images),
                    is_explicit_search_command=True,
                ),
                SearchExecutionContext(
                    request_id=str(uuid4()),
                    guild_id=interaction.guild_id,
                    channel_id=interaction.channel_id,
                    user_id=identity.user_id,
                    started_at_utc=datetime.now(timezone.utc),
                ),
                override=SearchOverride.FORCE_SEARCH,
                images=images,
            )
        except SearchDisabledError:
            await interaction.followup.send(SEARCH_DISABLED_MESSAGE, ephemeral=True)
            return
        except SearchProviderUnavailableError:
            await interaction.followup.send(SEARCH_UNAVAILABLE_MESSAGE, ephemeral=True)
            return
        except SearchInsufficientEvidenceError:
            await interaction.followup.send(SEARCH_INSUFFICIENT_MESSAGE, ephemeral=True)
            return
        except SearchExecutionFailedError:
            await interaction.followup.send(SEARCH_FAILED_MESSAGE, ephemeral=True)
            return

        # Phase 17A can show fixture data only; it deliberately makes no final LLM call.
        items = [item for response in result.scratch.responses for item in response.items]
        if not items:
            await interaction.followup.send("搜尋完成，但沒有找到測試資料。")
            return
        rendered = "\n".join(
            f"{index}. {item.title}\n{item.url}\n{item.snippet}"
            for index, item in enumerate(items, start=1)
        )
        for chunk in split_discord_message(rendered):
            await interaction.followup.send(chunk)

    async def _handle_chat_search(
        self, interaction: discord.Interaction, query: str, image: discord.Attachment | None
    ) -> None:
        """Phase 17B path: force policy search, then let ChatService do one final turn."""
        if not query.strip():
            await interaction.response.send_message("請輸入要搜尋的內容。", ephemeral=True)
            return
        if interaction.channel_id is None:
            await interaction.response.send_message("此指令只能在 Discord 頻道中使用。", ephemeral=True)
            return
        assert isinstance(self._orchestrator, ChatService)
        identity = DiscordUserIdentity.from_discord_user(interaction.user)
        images = ()
        if image is not None:
            if self._image_attachment_service is None:
                await interaction.response.send_message("目前無法處理搜尋附帶的圖片。", ephemeral=True)
                return
            try:
                images = await self._image_attachment_service.extract_from_attachments(
                    (image,), source_message_id=interaction.id, source_author_id=identity.user_id
                )
            except ImageAttachmentError:
                await interaction.response.send_message("圖片無法安全讀取，請確認格式與大小後再試。", ephemeral=True)
                return
        request = ChatRequest(
            conversation_key=self._orchestrator.context_key_factory.create(
                guild_id=interaction.guild_id, channel_id=interaction.channel_id, identity=identity
            ),
            user_identity=identity, raw_user_message=query, images=images,
            trigger_type="search_slash", source_message_id=getattr(interaction, "id", None),
            source_message_occurred_at_utc=getattr(interaction, "created_at", None),
            search_override=SearchOverride.FORCE_SEARCH,
        )
        try:
            request = await self._orchestrator.preflight(request)
        except ChatServiceError:
            await interaction.response.send_message("目前無法開始 Web Search，請稍後再試。", ephemeral=True)
            return
        await interaction.response.defer(thinking=True)
        try:
            result = await self._orchestrator.chat(request)
        except SearchProviderUnavailableChatError:
            await interaction.followup.send(SEARCH_UNAVAILABLE_MESSAGE)
            return
        except SearchInsufficientEvidenceChatError:
            await interaction.followup.send(SEARCH_INSUFFICIENT_MESSAGE)
            return
        except SearchExecutionChatError:
            await interaction.followup.send(SEARCH_FAILED_MESSAGE)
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
        except ChatServiceError:
            await interaction.followup.send(SEARCH_FAILED_MESSAGE)
            return
        for chunk in split_discord_message(result.response_text):
            await interaction.followup.send(chunk)
