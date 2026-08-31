"""Present trusted relationship aliases only while building final chat prompts."""

from __future__ import annotations

from dataclasses import dataclass


_CREATOR_PROMPT_ADDRESS = "父親"
_CREATOR_PROMPT_IDENTIFIER = "CREATOR"


@dataclass(frozen=True, slots=True)
class PromptAuthorPresentation:
    """A transient author label for provider-facing prompt data only."""

    display_name: str
    identifier: str
    is_relationship_alias: bool


class PromptIdentityPresenter:
    """Map only the configured creator ID to a controlled prompt alias."""

    def __init__(self, *, creator_user_id: int) -> None:
        if type(creator_user_id) is not int or creator_user_id <= 0:
            raise ValueError("creator_user_id must be a positive integer.")
        self._creator_user_id = creator_user_id

    def present_author(
        self,
        *,
        user_id: int | None,
        original_display_name: str | None,
    ) -> PromptAuthorPresentation:
        """Return a presentation-only name without changing source metadata."""
        if user_id == self._creator_user_id:
            return PromptAuthorPresentation(
                display_name=_CREATOR_PROMPT_ADDRESS,
                identifier=_CREATOR_PROMPT_IDENTIFIER,
                is_relationship_alias=True,
            )
        return PromptAuthorPresentation(
            display_name=original_display_name if isinstance(original_display_name, str) else "",
            identifier=str(user_id) if type(user_id) is int else "",
            is_relationship_alias=False,
        )
