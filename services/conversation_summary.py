"""Immutable data structures for RAM-only conversation summaries."""

from dataclasses import dataclass, field

from services.context_provenance import ConversationContextSource


@dataclass(frozen=True, slots=True)
class ConversationSummary:
    """One validated summary belonging to a single conversation key."""

    text: str
    source_message_count: int
    revision: int
    context_source: ConversationContextSource = field(
        init=False, default=ConversationContextSource.SUMMARY
    )

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("Conversation summary text must not be blank.")
        if self.source_message_count < 1:
            raise ValueError("Conversation summary must reference at least one message.")
        if self.revision < 1:
            raise ValueError("Conversation summary revision must be at least 1.")
