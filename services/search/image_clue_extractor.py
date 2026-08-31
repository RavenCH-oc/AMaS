"""Bounded image-clue extraction interfaces and deterministic test fake."""

from typing import Protocol

from .models import (
    ImageClueExtractionRequest,
    ImageClueExtractionResult,
    ImageClueExtractionStatus,
    ImageSearchClue,
)


class ImageClueExtractor(Protocol):
    async def extract(
        self, request: ImageClueExtractionRequest
    ) -> ImageClueExtractionResult:
        """Return directly visible clues only; never make a network request."""


class FakeImageClueExtractor:
    """A fixture-driven fake used solely by tests and development composition."""

    def __init__(self, fixtures: dict[str, ImageClueExtractionResult] | None = None) -> None:
        self._fixtures = dict(fixtures or {})

    async def extract(
        self, request: ImageClueExtractionRequest
    ) -> ImageClueExtractionResult:
        key = request.images[0].filename
        result = self._fixtures.get(key)
        if result is not None:
            return result
        return ImageClueExtractionResult(
            status=ImageClueExtractionStatus.INSUFFICIENT,
            clues=(),
            suggested_queries=(),
            visible_evidence_summary="",
            insufficient_reason="No deterministic fake fixture matched this image.",
        )


def validate_visible_clues(result: ImageClueExtractionResult) -> ImageClueExtractionResult:
    """Reject inferred clues before they can become a search query."""
    if result.status is ImageClueExtractionStatus.SUFFICIENT and any(
        not clue.directly_visible for clue in result.clues
    ):
        raise ValueError("Sufficient image clues must be directly visible.")
    visible_texts = tuple(
        clue.text.casefold() for clue in result.clues if clue.directly_visible
    )
    if any(
        not any(visible in query.casefold() for visible in visible_texts)
        for query in result.suggested_queries
    ):
        raise ValueError("Suggested queries must be derived from directly visible clues.")
    return result
