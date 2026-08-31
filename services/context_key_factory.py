"""Create scope-aware conversation keys from Discord identifier values."""

from services.context_manager import ConversationKey
from services.context_scope import ContextScope
from services.discord_identity import DiscordUserIdentity


class ContextKeyFactory:
    """Translate Discord IDs into deterministic, configured context keys."""

    def __init__(self, scope: ContextScope) -> None:
        self._scope = scope

    @property
    def scope(self) -> ContextScope:
        """Return the immutable scope selected during bot startup."""
        return self._scope

    def create(
        self,
        *,
        guild_id: int | None,
        channel_id: int,
        identity: DiscordUserIdentity,
    ) -> ConversationKey:
        """Create one key, applying a safe per-user fallback for guild-scope DMs."""
        if channel_id <= 0:
            raise ValueError("Discord channel_id must be positive.")

        if guild_id is None:
            return self._create_dm_key(channel_id, identity.user_id)

        if self._scope is ContextScope.CHANNEL:
            return ConversationKey(
                guild_id=guild_id,
                channel_id=channel_id,
                user_id=None,
                scope=ContextScope.CHANNEL,
            )
        if self._scope is ContextScope.GUILD:
            return ConversationKey(
                guild_id=guild_id,
                channel_id=None,
                user_id=None,
                scope=ContextScope.GUILD,
            )
        return ConversationKey(
            guild_id=guild_id,
            channel_id=channel_id,
            user_id=identity.user_id,
            scope=ContextScope.USER_CHANNEL,
        )

    def _create_dm_key(self, channel_id: int, user_id: int) -> ConversationKey:
        if self._scope is ContextScope.CHANNEL:
            # Discord DM channel IDs are unique; this keeps each DM channel isolated.
            return ConversationKey(
                guild_id=None,
                channel_id=channel_id,
                user_id=None,
                scope=ContextScope.CHANNEL,
            )

        # A guild-wide key with guild_id=None would join unrelated DMs.  Guild scope
        # therefore safely degrades to user_channel scope for all direct messages.
        return ConversationKey(
            guild_id=None,
            channel_id=channel_id,
            user_id=user_id,
            scope=ContextScope.USER_CHANNEL,
        )
