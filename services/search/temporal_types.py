"""Small immutable vocabulary for request-local temporal search evidence."""

from enum import Enum


class DateConfidence(str, Enum):
    """How confidently a source date was obtained without inventing one."""

    METADATA = "metadata"
    EXPLICIT_PREDICTION_TEXT = "explicit_prediction_text"
    UNAVAILABLE = "unavailable"


class TemporalStatus(str, Enum):
    """Safe temporal classification for an individual search source."""

    CURRENT = "current"
    RECENT = "recent"
    OLD = "old"
    EXPIRED_PREDICTION = "expired_prediction"
    UNDATED = "undated"
