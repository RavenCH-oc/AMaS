"""Guarded Discord transport for the explicitly requested GPT Premium command."""

import logging
from types import SimpleNamespace

import discord

from handlers.chat import split_discord_message
from handlers.ambient_context_loader import AmbientContextLoader
from handlers.reply_attachment_loader import ReplyAttachmentLoader
from services.chat_service import ChatRequest, ChatService, ChatServiceError
from services.config_loader import GPTPremiumSettings
from services.discord_identity import DiscordUserIdentity
from services.image_attachment_service import ImageAttachmentError, ImageAttachmentService
from services.llm.provider_router import ProviderIntent
from services.transient_context import ReplyAuthorType, ReplyContext
from services.maintenance.guard import MaintenanceModeActiveError, MaintenanceRequestGuard


logger = logging.getLogger(__name__)


class GPTHandler:
    """Build one explicit Premium request; it never listens to normal messages."""

    def __init__(
        self,
        chat_service: ChatService,
        image_attachment_service: ImageAttachmentService,
        premium_settings: GPTPremiumSettings,
        maintenance_guard: MaintenanceRequestGuard | None = None,
    ) -> None:
        self._chat_service = chat_service
        self._image_attachment_service = image_attachment_service
        self._premium_settings = premium_settings
        self._maintenance_guard = maintenance_guard
        self._reply_attachment_loader = ReplyAttachmentLoader(image_attachment_service)
        self._ambient_context_loader = AmbientContextLoader(
            premium_settings.ambient_message_count
        )

    async def handle_gpt(
        self,
        interaction: discord.Interaction,
        prompt: str,
        *,
        image: discord.Attachment | None = None,
        image2: discord.Attachment | None = None,
        image3: discord.Attachment | None = None,
        image4: discord.Attachment | None = None,
        target_message_id: int | None = None,
    ) -> None:
        """Run GPT only after this command has explicitly opted into its route."""
        if self._maintenance_guard is not None:
            try:
                self._maintenance_guard.check_available()
            except MaintenanceModeActiveError:
                await interaction.response.send_message(
                    self._maintenance_guard.public_message, ephemeral=True
                )
                return
        if not prompt.strip():
            await interaction.response.send_message("請輸入 GPT Premium 的問題。", ephemeral=True)
            return
        if interaction.channel_id is None:
            await interaction.response.send_message("此指令只能在 Discord 頻道中使用。", ephemeral=True)
            return
        supplied = tuple(item for item in (image, image2, image3, image4) if item is not None)
        if supplied and not self._premium_settings.allow_images:
            await interaction.response.send_message("GPT Premium 目前未開放圖片輸入。", ephemeral=True)
            return
        identity = DiscordUserIdentity.from_discord_user(interaction.user)
        try:
            images = await self._image_attachment_service.extract_from_attachments(
                supplied, source_message_id=interaction.id, source_author_id=identity.user_id
            )
            reply_context, reply_attachment_context = await self._load_target(
                interaction, target_message_id
            )
        except (ImageAttachmentError, ValueError):
            await interaction.response.send_message("圖片或目標訊息無法安全讀取。", ephemeral=True)
            return
        except Exception as error:
            logger.warning(
                "GPT Premium attachment or target lookup failed error_type=%s.",
                type(error).__name__,
            )
            await interaction.response.send_message("圖片或目標訊息無法安全讀取。", ephemeral=True)
            return
        ambient_messages = await self._ambient_context_loader.load_before(
            SimpleNamespace(
                id=interaction.id,
                channel=interaction.channel,
                author=interaction.user,
                created_at=interaction.created_at,
            )
        )
        key = self._chat_service.context_key_factory.create(
            guild_id=interaction.guild_id, channel_id=interaction.channel_id, identity=identity
        )
        request = ChatRequest(
            conversation_key=key,
            user_identity=identity,
            raw_user_message=prompt,
            ambient_messages=ambient_messages,
            images=images,
            reply_context=reply_context,
            reply_attachment_context=reply_attachment_context,
            trigger_type="gpt_premium_slash",
            provider_intent=ProviderIntent.PREMIUM_GPT,
            source_message_id=getattr(interaction, "id", None),
            source_message_occurred_at_utc=getattr(interaction, "created_at", None),
        )
        try:
            request = await self._chat_service.preflight(request)
        except ChatServiceError as error:
            logger.info("GPT Premium admission denied error_type=%s.", type(error).__name__)
            await interaction.response.send_message("GPT Premium 目前無法使用，請稍後再試。", ephemeral=True)
            return
        await interaction.response.defer(thinking=True)
        try:
            result = await self._chat_service.chat(request)
        except ChatServiceError as error:
            logger.error("GPT Premium request failed error_type=%s.", type(error).__name__)
            await interaction.followup.send("GPT Premium 暫時無法完成這次請求，請稍後再試。")
            return
        for chunk in split_discord_message(result.response_text):
            await interaction.followup.send(chunk)

    async def _load_target(
        self, interaction: discord.Interaction, target_message_id: int | None
    ) -> tuple[ReplyContext | None, object | None]:
        if target_message_id is None:
            return None, None
        if type(target_message_id) is not int or target_message_id <= 0:
            raise ValueError("target_message_id must be a positive integer.")
        channel = interaction.channel
        fetch_message = getattr(channel, "fetch_message", None)
        if not callable(fetch_message):
            raise ValueError("Current channel cannot fetch messages.")
        message = await fetch_message(target_message_id)
        if getattr(getattr(message, "channel", None), "id", interaction.channel_id) != interaction.channel_id:
            raise ValueError("Target message must be in the current channel.")
        author = getattr(message, "author", None)
        author_id = getattr(author, "id", None)
        if type(author_id) is not int or author_id <= 0:
            raise ValueError("Target message author is invalid.")
        author_type = (
            ReplyAuthorType.WEBHOOK if getattr(message, "webhook_id", None) else
            ReplyAuthorType.OTHER_BOT if getattr(author, "bot", False) else
            ReplyAuthorType.HUMAN
        )
        reply = ReplyContext(
            message_id=target_message_id,
            author_id=author_id,
            content=str(getattr(message, "content", "")),
            author_display_name=str(getattr(author, "display_name", "")),
            author_type=author_type,
            created_at=getattr(message, "created_at", None),
        )
        loaded = await self._reply_attachment_loader.load(message, reply)
        return reply, loaded.attachment_context
