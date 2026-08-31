"""Program-owned source finalization for external research answers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from .models import ExternalResearchEvidence, ExternalResearchSource


_SOURCE_LABEL = re.compile(r"\[(R[1-9][0-9]*)\]")
_MAX_PROGRAM_FOOTER_SOURCES = 6


class ExternalResearchAnswerFinalizationError(RuntimeError):
    """Raised when an explicit verification answer has no real source to render."""


@dataclass(frozen=True, slots=True)
class ExternalResearchAnswerFinalization:
    """One deterministic post-model source presentation result."""

    text: str
    valid_model_source_ids: tuple[str, ...]
    invalid_model_source_ids: tuple[str, ...]
    program_footer_source_ids: tuple[str, ...]
    footer_added: bool


class ExternalResearchAnswerFinalizer:
    """Validate reserved external labels and own explicit-verification footers."""

    MAX_PROGRAM_FOOTER_SOURCES = _MAX_PROGRAM_FOOTER_SOURCES

    def finalize(
        self,
        model_text: str,
        final_evidence: ExternalResearchEvidence,
        *,
        explicit_verification: bool,
    ) -> ExternalResearchAnswerFinalization:
        if not isinstance(model_text, str):
            raise TypeError("model_text must be a string")
        if not isinstance(final_evidence, ExternalResearchEvidence):
            raise TypeError("final_evidence must be ExternalResearchEvidence")
        if type(explicit_verification) is not bool:
            raise TypeError("explicit_verification must be a boolean")

        sources_by_id = {
            source.presentation_id: source for source in final_evidence.sources
        }
        valid_ids, invalid_ids = self._model_source_ids(model_text, sources_by_id)
        sanitized_text = self._strip_invalid_markers(model_text, invalid_ids)
        if not explicit_verification:
            return ExternalResearchAnswerFinalization(
                text=sanitized_text,
                valid_model_source_ids=valid_ids,
                invalid_model_source_ids=invalid_ids,
                program_footer_source_ids=(),
                footer_added=False,
            )

        footer_sources = self._footer_sources(
            final_evidence.sources,
            valid_model_source_ids=valid_ids,
        )
        if not footer_sources:
            raise ExternalResearchAnswerFinalizationError("no_renderable_source_evidence")
        footer = self._format_footer(footer_sources)
        return ExternalResearchAnswerFinalization(
            text="\n\n".join((sanitized_text.rstrip(), footer)),
            valid_model_source_ids=valid_ids,
            invalid_model_source_ids=invalid_ids,
            program_footer_source_ids=tuple(
                source.presentation_id for source in footer_sources
            ),
            footer_added=True,
        )

    @staticmethod
    def _model_source_ids(
        model_text: str, sources_by_id: dict[str, ExternalResearchSource]
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        valid: list[str] = []
        invalid: list[str] = []
        for match in _SOURCE_LABEL.finditer(model_text):
            source_id = match.group(1)
            destination = valid if source_id in sources_by_id else invalid
            if source_id not in destination:
                destination.append(source_id)
        return tuple(valid), tuple(invalid)

    @staticmethod
    def _strip_invalid_markers(model_text: str, invalid_ids: tuple[str, ...]) -> str:
        invalid = frozenset(invalid_ids)
        if not invalid:
            return model_text
        return _SOURCE_LABEL.sub(
            lambda match: "" if match.group(1) in invalid else match.group(0),
            model_text,
        )

    def _footer_sources(
        self,
        sources: tuple[ExternalResearchSource, ...],
        *,
        valid_model_source_ids: tuple[str, ...],
    ) -> tuple[ExternalResearchSource, ...]:
        cited = frozenset(valid_model_source_ids)
        selected = (
            tuple(source for source in sources if source.presentation_id in cited)
            if cited
            else sources
        )
        renderable = tuple(source for source in selected if _source_uri(source) is not None)
        return renderable[: self.MAX_PROGRAM_FOOTER_SOURCES]

    @staticmethod
    def _format_footer(sources: tuple[ExternalResearchSource, ...]) -> str:
        return "\n".join(
            (
                "查證來源：",
                *(f"[{source.presentation_id}] {_source_uri(source)}" for source in sources),
            )
        )


def _source_uri(source: ExternalResearchSource) -> str | None:
    """Return only a complete normalized HTTP(S) URI suitable for a footer."""

    uri = source.uri
    if uri is None or any(character.isspace() for character in uri):
        return None
    parsed = urlsplit(uri)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None
    return uri
