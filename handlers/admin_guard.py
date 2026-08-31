"""Reusable server-side guard for privileged Discord slash commands."""

import logging

import discord

from services.admin_access import (
    AdminAccessControl,
    AdminAccessDeniedError,
    InvalidAdminChannelError,
    NotOwnerError,
)


logger = logging.getLogger(__name__)
ACCESS_DENIED_MESSAGE = "你沒有權限在此處使用這個管理指令。"


class AdminCommandGuard:
    """Authorize a command once before its callback performs any operation."""

    def __init__(self, access_control: AdminAccessControl) -> None:
        self._access_control = access_control

    async def authorize(
        self, interaction: discord.Interaction, command_name: str
    ) -> bool:
        """Send a safe ephemeral denial and return False when authorization fails."""
        user_id = interaction.user.id
        channel_id = interaction.channel_id
        try:
            self._access_control.require_authorized(user_id, channel_id)
        except AdminAccessDeniedError as error:
            reason = self._reason_code(error)
            logger.warning(
                "Admin command denied command=%s requester_user_id=%s channel_id=%s "
                "guild_id=%s reason=%s",
                command_name,
                user_id,
                channel_id,
                interaction.guild_id,
                reason,
            )
            await send_ephemeral(interaction, ACCESS_DENIED_MESSAGE)
            return False
        return True

    async def authorize_admin_channel(
        self, interaction: discord.Interaction, command_name: str
    ) -> bool:
        """Authorize a trusted Creator route without conflating owner settings.

        Maintenance controls perform their own configured-Creator identity check;
        this method retains the existing dedicated-admin-channel requirement.
        """
        channel_id = interaction.channel_id
        if (
            interaction.guild_id is None
            or channel_id is None
            or not self._access_control.is_admin_channel(channel_id)
        ):
            logger.warning(
                "Admin command denied command=%s channel_id=%s guild_id=%s reason=wrong_admin_channel.",
                command_name,
                channel_id,
                interaction.guild_id,
            )
            await send_ephemeral(interaction, ACCESS_DENIED_MESSAGE)
            return False
        return True

    @staticmethod
    def _reason_code(error: AdminAccessDeniedError) -> str:
        if isinstance(error, NotOwnerError):
            return "not_owner"
        if isinstance(error, InvalidAdminChannelError):
            return "wrong_admin_channel"
        return "access_denied"


async def send_ephemeral(
    interaction: discord.Interaction,
    content: str,
    *,
    allowed_mentions: discord.AllowedMentions | None = None,
) -> None:
    """Reply ephemerally regardless of whether this interaction was deferred."""
    response = interaction.response
    is_done = getattr(response, "is_done", None)
    options = {"ephemeral": True}
    if allowed_mentions is not None:
        options["allowed_mentions"] = allowed_mentions
    if callable(is_done) and is_done():
        await interaction.followup.send(content, **options)
        return
    await response.send_message(content, **options)
