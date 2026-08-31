"""Composition helpers for operationally distinct Qwen providers."""

import inspect
import logging
from collections.abc import Callable
from typing import TypeVar

from services.config_loader import (
    QwenCharacterSettings,
    QwenTextSettings,
    QwenVisionSettings,
)

from .qwen_character_provider import QwenCharacterProvider
from .qwen_text_provider import QwenTextProvider
from .qwen_vision_provider import QwenVisionProvider


logger = logging.getLogger(__name__)

_TextProvider = TypeVar("_TextProvider")
_VisionProvider = TypeVar("_VisionProvider")
_CharacterProvider = TypeVar("_CharacterProvider")


async def build_qwen_operational_providers(
    *,
    text_settings: QwenTextSettings,
    vision_settings: QwenVisionSettings,
    character_settings: QwenCharacterSettings | None = None,
    text_factory: Callable[[QwenTextSettings], _TextProvider] = (
        QwenTextProvider.from_environment
    ),
    vision_factory: Callable[[QwenVisionSettings], _VisionProvider] = (
        QwenVisionProvider.from_environment
    ),
    character_factory: Callable[[QwenCharacterSettings], _CharacterProvider] = (
        QwenCharacterProvider.from_environment
    ),
) -> tuple[_TextProvider, _VisionProvider, _CharacterProvider | None]:
    """Build operational Qwen providers without making Character a normal route."""
    text_provider = text_factory(text_settings)
    try:
        vision_provider = vision_factory(vision_settings)
    except Exception:
        await _safe_close(text_provider)
        raise
    if character_settings is None or not character_settings.enabled:
        return text_provider, vision_provider, None
    try:
        character_provider = character_factory(character_settings)
    except Exception as error:
        # Character is an explicitly selected, optional route.  Its absence must
        # not prevent the known-good Assistant text and vision routes from
        # starting, including when a persisted mode request still says Character.
        logger.warning(
            "Qwen Character provider unavailable; Assistant routes remain active "
            "error_type=%s.",
            type(error).__name__,
        )
        return text_provider, vision_provider, None
    return text_provider, vision_provider, character_provider


async def _safe_close(resource: object) -> None:
    close = getattr(resource, "aclose", None)
    if not callable(close):
        return
    try:
        result = close()
        if inspect.isawaitable(result):
            await result
    except Exception as error:
        logger.warning(
            "Qwen startup cleanup failed component=%s error_type=%s.",
            type(resource).__name__,
            type(error).__name__,
        )
