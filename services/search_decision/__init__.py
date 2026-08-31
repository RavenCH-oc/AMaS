"""Provider-independent AMaS search-decision foundation."""

from .classifier import SearchDecisionClassifier, SearchDecisionClassifierResult
from .deepseek_classifier import DeepSeekSearchDecisionClassifier
from .errors import (
    RequiredSearchQueryResolutionError,
    SearchDecisionClassifierError,
    SearchDecisionClassifierFailure,
)
from .models import (
    DecisionSource,
    ResearchFreshness,
    SearchDecision,
    SearchDecisionAuthorKind,
    SearchDecisionClassifierInput,
    SearchDecisionContextRole,
    SearchDecisionContextTurn,
    SearchDecisionInput,
    SearchDecisionMode,
    SearchDecisionOverride,
    SearchDecisionReason,
    SearchDecisionReplyContext,
    SourcePreference,
)
from .policy import SearchDecisionPolicy

__all__ = [
    "DecisionSource",
    "DeepSeekSearchDecisionClassifier",
    "RequiredSearchQueryResolutionError",
    "ResearchFreshness",
    "SearchDecision",
    "SearchDecisionAuthorKind",
    "SearchDecisionClassifier",
    "SearchDecisionClassifierError",
    "SearchDecisionClassifierFailure",
    "SearchDecisionClassifierInput",
    "SearchDecisionClassifierResult",
    "SearchDecisionContextRole",
    "SearchDecisionContextTurn",
    "SearchDecisionInput",
    "SearchDecisionMode",
    "SearchDecisionOverride",
    "SearchDecisionPolicy",
    "SearchDecisionReason",
    "SearchDecisionReplyContext",
    "SourcePreference",
]
