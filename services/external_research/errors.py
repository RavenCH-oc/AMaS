"""Typed failures for provider-independent external research evidence."""

from __future__ import annotations


class ExternalResearchEvidenceError(RuntimeError):
    """Base failure at the normalized external-research evidence boundary."""


class ExternalResearchEvidenceAdapterError(ExternalResearchEvidenceError):
    """A normalized research result cannot enter the evidence boundary."""


class ExternalResearchEvidenceBudgetError(ExternalResearchEvidenceError):
    """Atomic external evidence cannot fit the caller's request-local budget."""

    def __init__(self, *, max_evidence_chars: int, minimum_chars: int) -> None:
        self.max_evidence_chars = max_evidence_chars
        self.minimum_chars = minimum_chars
        super().__init__(
            "External research evidence cannot fit without slicing an atomic component."
        )


class ExternalResearchIntegrationError(ExternalResearchEvidenceError):
    """Search-decision and external-evidence state are incompatible."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__("External research integration state is invalid.")


class RequiredExternalResearchError(ExternalResearchEvidenceError):
    """A SEARCH_REQUIRED request has no usable bounded grounded evidence."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__("Required external research evidence is unavailable.")
