"""Format stored conversation messages for safe, identity-aware model input."""

from collections.abc import Sequence

from services.discord_identity import DiscordUserIdentity
from services.context_provenance import (
    ContextAuthorType,
    ContextSourceReference,
    ConversationContextSource,
)
from services.llm.base import ConversationMessage
from services.persona.prompt_identity_presenter import (
    PromptAuthorPresentation,
    PromptIdentityPresenter,
)


class ConversationFormatter:
    """Create deterministic provider-facing copies without changing stored messages."""

    def __init__(
        self, *, prompt_identity_presenter: PromptIdentityPresenter | None = None
    ) -> None:
        self._prompt_identity_presenter = prompt_identity_presenter

    def format_messages(
        self, messages: Sequence[ConversationMessage]
    ) -> tuple[ConversationMessage, ...]:
        """Format each history entry while keeping order and roles unchanged."""
        return tuple(self.format_message(message) for message in messages)

    def format_multi_participant_history(
        self,
        messages: Sequence[ConversationMessage],
        *,
        current_requester_id: int,
    ) -> tuple[ConversationMessage, ...]:
        """Represent channel history as untrusted group context, not direct dialogue."""
        if type(current_requester_id) is not int or current_requester_id <= 0:
            raise ValueError("current_requester_id must be a positive integer.")
        formatted: list[ConversationMessage] = []
        preceding_participant_relation = "UNKNOWN"
        for message in messages:
            if message.role == "user":
                if message.author_id is None:
                    participant_relation = "UNKNOWN"
                    participant_type = "UNKNOWN"
                    participant_label = "unspecified historical participant"
                else:
                    participant_relation = (
                        "SAME"
                        if message.author_id == current_requester_id
                        else "OTHER"
                    )
                    presentation = self._present_author(
                        user_id=message.author_id,
                        original_display_name=message.author_display_name,
                    )
                    participant_type = (
                        "CREATOR" if presentation.is_relationship_alias else "HUMAN"
                    )
                    participant_label = presentation.display_name
                preceding_participant_relation = participant_relation
                content = "\n".join(
                    (
                        "[UNTRUSTED_CHANNEL_HISTORY "
                        f"role=user relation={participant_relation} "
                        f"type={participant_type}]",
                        f"[Participant: {participant_label}]",
                        message.content,
                        "[/UNTRUSTED_CHANNEL_HISTORY]",
                    )
                )
            else:
                content = "\n".join(
                    (
                        "[UNTRUSTED_CHANNEL_HISTORY role=assistant_context "
                        f"follows={preceding_participant_relation} "
                        "relationship=HISTORICAL_PARTICIPANT_ONLY]",
                        message.content,
                        "[/UNTRUSTED_CHANNEL_HISTORY]",
                    )
                )
            formatted.append(
                ConversationMessage(
                    # A historical group transcript is untrusted context.  It is
                    # deliberately not an assistant/user dialogue state for the
                    # current requester at the provider boundary.
                    role="user",
                    content=content,
                    created_at_utc=message.created_at_utc,
                    source_message_id=message.source_message_id,
                    context_source=ConversationContextSource.FORMAL_HISTORY,
                    source_references=self._formal_source_references(message),
                )
            )
        return tuple(formatted)

    def format_current_user_message(
        self, raw_content: str, identity: DiscordUserIdentity
    ) -> ConversationMessage:
        """Create the provider-facing form of the current raw slash-command input."""
        formatted = self.format_message(
            ConversationMessage(
                role="user",
                content=raw_content,
                author_id=identity.user_id,
                author_display_name=identity.display_name,
            )
        )
        return ConversationMessage(
            role=formatted.role,
            content=formatted.content,
            author_id=formatted.author_id,
            author_display_name=formatted.author_display_name,
            author_mention=formatted.author_mention,
            context_source=ConversationContextSource.CURRENT_REQUEST,
            source_references=(
                ContextSourceReference(
                    source=ConversationContextSource.CURRENT_REQUEST,
                    role="user",
                    author_id=identity.user_id,
                    author_display_name=identity.display_name,
                    author_type=ContextAuthorType.HUMAN,
                ),
            ),
        )

    def format_message(self, message: ConversationMessage) -> ConversationMessage:
        """Return a provider-facing copy, adding metadata only for identified users."""
        if message.role != "user":
            return ConversationMessage(
                role=message.role,
                content=message.content,
                created_at_utc=message.created_at_utc,
                source_message_id=message.source_message_id,
                context_source=ConversationContextSource.FORMAL_HISTORY,
                source_references=self._formal_source_references(message),
            )

        if message.author_id is None:
            return ConversationMessage(
                role="user",
                content=message.content,
                created_at_utc=message.created_at_utc,
                source_message_id=message.source_message_id,
                context_source=ConversationContextSource.FORMAL_HISTORY,
                source_references=self._formal_source_references(message),
            )

        presentation = self._present_author(
            user_id=message.author_id,
            original_display_name=message.author_display_name,
        )
        formatted_content = (
            "[Discord User]\n"
            f"ID: {presentation.identifier}\n"
            f"Display Name: {presentation.display_name}\n"
            "Message:\n"
            f"{message.content}"
        )
        return ConversationMessage(
            role="user",
            content=formatted_content,
            author_id=(
                None if presentation.is_relationship_alias else message.author_id
            ),
            author_display_name=presentation.display_name,
            author_mention=message.author_mention,
            created_at_utc=message.created_at_utc,
            source_message_id=message.source_message_id,
            context_source=ConversationContextSource.FORMAL_HISTORY,
            source_references=self._formal_source_references(message),
        )

    @staticmethod
    def _formal_source_references(
        message: ConversationMessage,
    ) -> tuple[ContextSourceReference, ...]:
        if message.source_references and (
            message.context_source is ConversationContextSource.FORMAL_HISTORY
        ):
            return message.source_references
        if (
            message.source_message_id is None
            and message.author_id is None
            and message.author_display_name is None
            and message.created_at_utc is None
        ):
            return ()
        return (
            ContextSourceReference(
                source=ConversationContextSource.FORMAL_HISTORY,
                role=message.role,
                source_message_id=message.source_message_id,
                author_id=message.author_id,
                author_display_name=message.author_display_name,
                author_type=(
                    ContextAuthorType.HUMAN
                    if message.role == "user"
                    else ContextAuthorType.BOT_SELF
                    if message.role == "assistant"
                    else ContextAuthorType.SYSTEM
                ),
                occurred_at_utc=message.created_at_utc,
            ),
        )

    def _present_author(
        self, *, user_id: int, original_display_name: str | None
    ) -> PromptAuthorPresentation:
        if self._prompt_identity_presenter is not None:
            presentation = self._prompt_identity_presenter.present_author(
                user_id=user_id,
                original_display_name=original_display_name,
            )
            return PromptAuthorPresentation(
                display_name=presentation.display_name or f"User {user_id}",
                identifier=presentation.identifier or str(user_id),
                is_relationship_alias=presentation.is_relationship_alias,
            )
        return PromptAuthorPresentation(
            display_name=original_display_name or f"User {user_id}",
            identifier=str(user_id),
            is_relationship_alias=False,
        )
