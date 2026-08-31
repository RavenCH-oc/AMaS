"""Immutable, request-local evidence extracted directly from submitted images.

These models deliberately contain no image bytes, file names, URLs, model
answers, or persistence hooks.  ``directly_visible`` distinguishes an observed
fact from a model inference before any search query can be constructed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum


REGION_HINTS = frozenset({
    "top_left", "top_right", "center", "bottom_left", "bottom_right",
    "full_image", "unknown",
})


class VisualEvidenceStatus(str, Enum):
    SUFFICIENT = "sufficient"
    PARTIAL = "partial"
    INSUFFICIENT = "insufficient"


def _nonblank(value: str, field_name: str, *, maximum: int = 2_000) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-blank string.")
    if len(value) > maximum:
        raise ValueError(f"{field_name} exceeds its maximum length.")


def _confidence(value: float, field_name: str = "confidence") -> None:
    if type(value) not in (int, float) or not 0 <= float(value) <= 1:
        raise ValueError(f"{field_name} must be a number from 0 through 1.")


def _image_index(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("source_image_index must be a non-negative integer.")


def _region(value: str) -> None:
    if value not in REGION_HINTS:
        raise ValueError("region_hint is invalid.")


@dataclass(frozen=True, slots=True)
class VisualTextItem:
    text: str
    normalized_text: str
    confidence: float
    source_image_index: int
    region_hint: str
    directly_visible: bool
    searchable: bool

    def __post_init__(self) -> None:
        _nonblank(self.text, "text")
        _nonblank(self.normalized_text, "normalized_text")
        _confidence(self.confidence)
        _image_index(self.source_image_index)
        _region(self.region_hint)
        if type(self.directly_visible) is not bool or type(self.searchable) is not bool:
            raise TypeError("directly_visible and searchable must be booleans.")
        if self.searchable and not self.directly_visible:
            raise ValueError("Only directly visible text may be searchable.")


@dataclass(frozen=True, slots=True)
class VisualObjectClue:
    category: str
    visible_description: str
    confidence: float
    source_image_index: int
    region_hint: str
    directly_visible: bool

    def __post_init__(self) -> None:
        _nonblank(self.category, "category", maximum=120)
        _nonblank(self.visible_description, "visible_description")
        _confidence(self.confidence)
        _image_index(self.source_image_index)
        _region(self.region_hint)
        if type(self.directly_visible) is not bool:
            raise TypeError("directly_visible must be a boolean.")


@dataclass(frozen=True, slots=True)
class DistinctiveVisualFeature:
    feature_type: str
    description: str
    confidence: float
    source_image_index: int
    region_hint: str

    def __post_init__(self) -> None:
        _nonblank(self.feature_type, "feature_type", maximum=120)
        _nonblank(self.description, "description")
        _confidence(self.confidence)
        _image_index(self.source_image_index)
        _region(self.region_hint)


@dataclass(frozen=True, slots=True)
class VisualDateClue:
    raw_text: str
    parsed_date: date | None
    confidence: float
    source_image_index: int
    directly_visible: bool

    def __post_init__(self) -> None:
        _nonblank(self.raw_text, "raw_text", maximum=160)
        if self.parsed_date is not None and type(self.parsed_date) is not date:
            raise TypeError("parsed_date must be a date or None.")
        _confidence(self.confidence)
        _image_index(self.source_image_index)
        if type(self.directly_visible) is not bool:
            raise TypeError("directly_visible must be a boolean.")


@dataclass(frozen=True, slots=True)
class VisualEvidenceReport:
    status: VisualEvidenceStatus
    visible_text_items: tuple[VisualTextItem, ...]
    object_clues: tuple[VisualObjectClue, ...]
    distinctive_features: tuple[DistinctiveVisualFeature, ...]
    date_clues: tuple[VisualDateClue, ...]
    visible_brand_candidates: tuple[str, ...]
    visible_model_candidates: tuple[str, ...]
    visible_version_candidates: tuple[str, ...]
    image_count: int
    evidence_summary: str
    uncertainty_notes: tuple[str, ...]
    generated_at_utc: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.status, VisualEvidenceStatus):
            raise TypeError("status must be VisualEvidenceStatus.")
        tuple_types = (
            ("visible_text_items", VisualTextItem),
            ("object_clues", VisualObjectClue),
            ("distinctive_features", DistinctiveVisualFeature),
            ("date_clues", VisualDateClue),
        )
        for name, item_type in tuple_types:
            value = getattr(self, name)
            if not isinstance(value, tuple) or not all(isinstance(item, item_type) for item in value):
                raise TypeError(f"{name} must be a tuple of {item_type.__name__} values.")
        for name in (
            "visible_brand_candidates", "visible_model_candidates",
            "visible_version_candidates", "uncertainty_notes",
        ):
            value = getattr(self, name)
            if not isinstance(value, tuple) or not all(isinstance(item, str) and item.strip() for item in value):
                raise TypeError(f"{name} must be a tuple of non-blank strings.")
        if type(self.image_count) is not int or self.image_count <= 0:
            raise ValueError("image_count must be a positive integer.")
        if any(
            item.source_image_index >= self.image_count
            for item in (*self.visible_text_items, *self.object_clues, *self.distinctive_features, *self.date_clues)
        ):
            raise ValueError("A visual clue references an image outside this report.")
        if not isinstance(self.evidence_summary, str) or len(self.evidence_summary) > 1_200:
            raise ValueError("evidence_summary must be a string of at most 1200 characters.")
        if self.generated_at_utc.tzinfo is None or self.generated_at_utc.utcoffset() is None:
            raise ValueError("generated_at_utc must be timezone-aware.")
        visible_normalized = tuple(item.normalized_text.casefold() for item in self.visible_text_items if item.directly_visible)
        for value in (*self.visible_brand_candidates, *self.visible_model_candidates, *self.visible_version_candidates):
            if not any(value.casefold() in direct_text for direct_text in visible_normalized):
                raise ValueError("Visible candidate values must originate in directly visible text.")
        if self.status is VisualEvidenceStatus.SUFFICIENT and not self.searchable_text_items:
            raise ValueError("A sufficient report requires at least one searchable visible text item.")

    @property
    def searchable_text_items(self) -> tuple[VisualTextItem, ...]:
        return tuple(item for item in self.visible_text_items if item.searchable)

    @classmethod
    def insufficient(cls, *, image_count: int, reason: str) -> "VisualEvidenceReport":
        """Create a valid non-persistent insufficient result after a safe failure."""
        return cls(
            status=VisualEvidenceStatus.INSUFFICIENT,
            visible_text_items=(), object_clues=(), distinctive_features=(), date_clues=(),
            visible_brand_candidates=(), visible_model_candidates=(),
            visible_version_candidates=(), image_count=image_count,
            evidence_summary="", uncertainty_notes=(reason,),
            generated_at_utc=datetime.now(timezone.utc),
        )
