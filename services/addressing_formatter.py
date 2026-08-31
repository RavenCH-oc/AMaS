"""Render bounded provider-neutral current-message addressing metadata."""

from services.addressing import AddressingContext


MAX_PROVIDER_MENTION_COUNT = 99


class AddressingFormatter:
    """Convert deterministic addressing facts to one compact provider block."""

    def format(self, context: AddressingContext | None) -> str | None:
        if context is None:
            return None

        lines = [
            "<current_request_addressing>",
            f"Self Addressed: {'yes' if context.self_addressed else 'no'}",
            "Trigger Sources: "
            + ", ".join(source.value for source in context.trigger_sources),
        ]
        if context.explicit_self_mentioned:
            lines.append("Explicit Self Mention: yes")
        if context.mentioned_users:
            lines.append(
                "Mentioned Humans: "
                + self._bounded_count(len(context.mentioned_users))
            )
        if context.mentioned_other_bots:
            lines.append(
                "Mentioned Other Bots: "
                + self._bounded_count(len(context.mentioned_other_bots))
            )
        if context.reply_target is not None:
            reply_type = (
                "self"
                if context.reply_target.author_id == context.self_bot.user_id
                else context.reply_target.author_type.value
            )
            lines.append(f"Reply Target Type: {reply_type}")
        lines.append("</current_request_addressing>")
        return "\n".join(lines)

    @staticmethod
    def _bounded_count(count: int) -> str:
        return (
            f"{MAX_PROVIDER_MENTION_COUNT}+"
            if count > MAX_PROVIDER_MENTION_COUNT
            else str(count)
        )
