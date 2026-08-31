"""Discord-independent confirmation boundary for the remove-last mutation."""

from dataclasses import dataclass, field

import discord

from handlers.admin_context import AdminContextHandler
from services.context_manager import ConversationKey
from services.context_mutation import (
    ContextMutationOperation,
    ContextMutationResult,
    ContextMutationService,
    ContextMutationStatus,
)
from services.context_mutation_confirmation import (
    CONTEXT_MUTATION_CONFIRMATION_TTL_SECONDS,
    ContextMutationConfirmationStore,
)


class InvalidContextMutationConfirmationError(ValueError):
    """Raised when a confirmation code is invalid, expired, or bound elsewhere."""


@dataclass(frozen=True, slots=True)
class ContextRemoveLastPreparation:
    """Content-free result for the first step of a remove-last command."""

    key: ConversationKey = field(repr=False)
    guild_id: int
    channel_id: int
    status: ContextMutationStatus
    selected_source: str
    retained_message_count: int
    confirmation_code: str | None = field(default=None, repr=False)
    confirmation_ttl_seconds: int | None = None

    def __post_init__(self) -> None:
        if self.status is ContextMutationStatus.READY:
            if self.confirmation_code is None:
                raise ValueError("A ready preparation requires a confirmation code.")
            if self.confirmation_ttl_seconds != CONTEXT_MUTATION_CONFIRMATION_TTL_SECONDS:
                raise ValueError("A ready preparation requires the fixed confirmation TTL.")
        elif self.confirmation_code is not None or self.confirmation_ttl_seconds is not None:
            raise ValueError("Only a ready preparation may contain confirmation metadata.")


@dataclass(frozen=True, slots=True)
class ContextRemoveLastApplyResult:
    """Content-free mutation result paired with the actual resolved target key."""

    key: ConversationKey = field(repr=False)
    result: ContextMutationResult


class AdminContextMutationHandler:
    """Use existing target validation and the 3B primitive behind a confirmation gate."""

    def __init__(
        self,
        admin_context_handler: AdminContextHandler,
        mutation_service: ContextMutationService,
        confirmation_store: ContextMutationConfirmationStore,
    ) -> None:
        self._admin_context_handler = admin_context_handler
        self._mutation_service = mutation_service
        self._confirmation_store = confirmation_store

    @staticmethod
    def is_well_formed_confirmation_code(value: str | None) -> bool:
        """Expose code-shape validation for the command's no-fallback boundary."""
        return ContextMutationConfirmationStore.is_well_formed_code(value)

    async def prepare_remove_last_exchange(
        self, interaction: discord.Interaction, target_channel: discord.TextChannel
    ) -> ContextRemoveLastPreparation:
        """Prepare one content-free, short-lived remove-last confirmation."""
        key, guild_id, channel_id = self._admin_context_handler.resolve_target_key(
            interaction, target_channel
        )
        preparation = await self._mutation_service.prepare_remove_last_exchange(
            key, guild_id=guild_id, channel_id=channel_id
        )
        if preparation.status is not ContextMutationStatus.READY:
            return ContextRemoveLastPreparation(
                key=key,
                guild_id=guild_id,
                channel_id=channel_id,
                status=preparation.status,
                selected_source=preparation.selected_source,
                retained_message_count=0,
            )

        assert preparation.precondition is not None
        confirmation = await self._confirmation_store.issue(
            requester_user_id=interaction.user.id,
            guild_id=guild_id,
            channel_id=channel_id,
            operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
            precondition=preparation.precondition,
        )
        return ContextRemoveLastPreparation(
            key=key,
            guild_id=guild_id,
            channel_id=channel_id,
            status=preparation.status,
            selected_source=preparation.selected_source,
            retained_message_count=preparation.precondition.retained_message_count,
            confirmation_code=confirmation.confirmation_code,
            confirmation_ttl_seconds=CONTEXT_MUTATION_CONFIRMATION_TTL_SECONDS,
        )

    async def apply_remove_last_exchange(
        self,
        interaction: discord.Interaction,
        target_channel: discord.TextChannel,
        *,
        confirmation_code: str,
    ) -> ContextRemoveLastApplyResult:
        """Consume one bound code before applying its original precondition."""
        key, guild_id, channel_id = self._admin_context_handler.resolve_target_key(
            interaction, target_channel
        )
        confirmation = await self._confirmation_store.consume(
            confirmation_code,
            requester_user_id=interaction.user.id,
            guild_id=guild_id,
            channel_id=channel_id,
            operation=ContextMutationOperation.REMOVE_LAST_EXCHANGE,
        )
        if confirmation is None:
            raise InvalidContextMutationConfirmationError(
                "Confirmation is invalid, expired, or does not match this request."
            )
        result = await self._mutation_service.remove_last_exchange(
            key,
            guild_id=guild_id,
            channel_id=channel_id,
            precondition=confirmation.precondition,
        )
        return ContextRemoveLastApplyResult(key=key, result=result)
