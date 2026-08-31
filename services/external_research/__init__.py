"""Provider-independent external research evidence and accounting foundation."""

from .adapter import ExternalResearchEvidenceAdapter
from .budget import ExternalResearchBudgetResult, ExternalResearchEvidenceBudgeter
from .coordinator import (
    TextResearchCoordinationResult,
    TextResearchCoordinator,
    TextResearchRuntimeDisposition,
)
from .errors import (
    ExternalResearchEvidenceAdapterError,
    ExternalResearchEvidenceBudgetError,
    ExternalResearchEvidenceError,
    ExternalResearchIntegrationError,
    RequiredExternalResearchError,
)
from .finalizer import (
    ExternalResearchAnswerFinalization,
    ExternalResearchAnswerFinalizationError,
    ExternalResearchAnswerFinalizer,
)
from .health import ExternalResearchHealthSnapshot, external_research_health_snapshot
from .models import (
    ExternalResearchCitation,
    ExternalResearchEvidence,
    ExternalResearchSource,
)
from .observability import (
    ExternalResearchEvidenceMetrics,
    ExternalResearchEvidenceObserver,
)
from .outcome import (
    ExternalResearchDisposition,
    ExternalResearchPlan,
    plan_external_research_evidence,
)
from .prompt import ExternalResearchPromptStatus, external_research_prompt_rules
from .renderer import ExternalResearchEvidenceRenderer
from .usage import (
    REQUEST_LEVEL_QUOTA_POLICY,
    USAGE_INTEGRATION,
    USAGE_SCHEMA_CONSTRAINT,
    ExternalResearchOperation,
    ExternalResearchUsageObservation,
    ExternalResearchUsageOutcome,
)

__all__ = (
    "REQUEST_LEVEL_QUOTA_POLICY",
    "USAGE_INTEGRATION",
    "USAGE_SCHEMA_CONSTRAINT",
    "ExternalResearchBudgetResult",
    "ExternalResearchCitation",
    "ExternalResearchAnswerFinalization",
    "ExternalResearchAnswerFinalizationError",
    "ExternalResearchAnswerFinalizer",
    "ExternalResearchDisposition",
    "ExternalResearchEvidence",
    "ExternalResearchEvidenceAdapter",
    "ExternalResearchEvidenceAdapterError",
    "ExternalResearchEvidenceBudgetError",
    "ExternalResearchEvidenceBudgeter",
    "ExternalResearchEvidenceError",
    "ExternalResearchEvidenceMetrics",
    "ExternalResearchEvidenceObserver",
    "ExternalResearchEvidenceRenderer",
    "ExternalResearchHealthSnapshot",
    "ExternalResearchIntegrationError",
    "ExternalResearchOperation",
    "ExternalResearchPlan",
    "ExternalResearchPromptStatus",
    "ExternalResearchSource",
    "ExternalResearchUsageObservation",
    "ExternalResearchUsageOutcome",
    "RequiredExternalResearchError",
    "TextResearchCoordinationResult",
    "TextResearchCoordinator",
    "TextResearchRuntimeDisposition",
    "external_research_health_snapshot",
    "external_research_prompt_rules",
    "plan_external_research_evidence",
)
