"""Private async Gemini Search adapter for the research boundary."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import re
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit

from .errors import (
    ResearchAuthenticationError,
    ResearchConfigurationError,
    ResearchError,
    ResearchInvalidRequestError,
    ResearchMalformedResponseError,
    ResearchRateLimitError,
    ResearchTimeoutError,
    ResearchTransientError,
)
from .models import ResearchCitation, ResearchRequest, ResearchResult, ResearchSource

_LOGGER = logging.getLogger(__name__)
_MODEL = "gemini-3.7-flash"
_THINKING_LEVELS = frozenset({"low", "medium", "high"})
_SAFE_REQUEST_ID = re.compile(r"\A[A-Za-z0-9._:-]{1,128}\Z")
_RECOGNIZED_STEP_TYPES = frozenset(
    {"google_search_call", "google_search_result", "model_output", "thought"}
)
_RESEARCH_WORKER_INSTRUCTION = (
    "You are a public-web research worker for another model.\n"
    "Research the supplied query using Google Search grounding.\n"
    "Summarize grounded findings for a downstream model to evaluate.\n"
    "Prefer current, primary, and authoritative sources where relevant.\n"
    "Preserve uncertainty and source conflicts.\n"
    "Do not fabricate source metadata or address the end user."
)


@dataclass(frozen=True, slots=True)
class GeminiSearchSettings:
    """Provider-local settings; not connected to production configuration in SC1-7B."""

    api_key: str | None = field(default=None, repr=False)
    model: str = _MODEL
    timeout_seconds: float = 45.0
    thinking_level: str = "low"

    def __post_init__(self) -> None:
        if self.model != _MODEL:
            raise ValueError(f"Gemini search model must be {_MODEL}")
        if isinstance(self.timeout_seconds, bool) or not isinstance(
            self.timeout_seconds, (int, float)
        ):
            raise TypeError("Gemini search timeout must be numeric")
        if not 1 <= float(self.timeout_seconds) <= 300:
            raise ValueError("Gemini search timeout must be between 1 and 300 seconds")
        object.__setattr__(self, "timeout_seconds", float(self.timeout_seconds))
        thinking_level = _normalize_optional_text(self.thinking_level)
        if thinking_level not in _THINKING_LEVELS:
            raise ValueError("Gemini thinking level must be low, medium, or high")
        object.__setattr__(self, "thinking_level", thinking_level)
        if self.api_key is not None and (not isinstance(self.api_key, str) or not self.api_key.strip()):
            raise ValueError("Gemini API key must be a non-blank string when provided")


@dataclass(frozen=True, slots=True)
class GeminiInteractionObservation:
    """Content-free structural facts from the most recent successful response."""

    interaction_type: str
    interaction_id_present: bool
    status: str | None
    output_text_available: bool
    step_count: int
    step_types: tuple[str, ...]
    google_search_call_count: int
    google_search_result_count: int
    model_output_count: int
    search_query_count: int
    url_citation_count: int
    usable_google_evidence: bool


class GeminiSearchProvider:
    """Execute one stateless Gemini Interactions request and normalize its result."""

    provider_name = "gemini"

    def __init__(
        self,
        settings: GeminiSearchSettings | None = None,
        client: object | None = None,
        *,
        owns_client: bool | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self.settings = settings or GeminiSearchSettings()
        if client is None:
            self._client = self._create_client(self.settings)
            self._owns_client = True
        else:
            self._client = client
            self._owns_client = bool(owns_client) if owns_client is not None else False
        self._monotonic = monotonic
        self._logger = logger
        self._closed = False
        self._last_observation: GeminiInteractionObservation | None = None

    @property
    def last_observation(self) -> GeminiInteractionObservation | None:
        return self._last_observation

    @staticmethod
    def _create_client(settings: GeminiSearchSettings) -> object:
        if settings.api_key is None:
            raise ResearchConfigurationError("Gemini credentials are not configured")
        try:
            from google import genai
        except ImportError:
            raise ResearchConfigurationError("google-genai SDK dependency is unavailable") from None
        return genai.Client(api_key=settings.api_key)

    async def research(self, request: ResearchRequest) -> ResearchResult:
        if not isinstance(request, ResearchRequest):
            raise ResearchInvalidRequestError("research request contract is invalid")
        if self._closed:
            raise ResearchConfigurationError("Gemini research provider is closed")
        create = _field(_field(_field(self._client, "aio"), "interactions"), "create")
        if not callable(create):
            raise ResearchConfigurationError("Gemini async Interactions client is unavailable")

        payload = self._request_payload(request)
        started = self._monotonic()
        _log_event(
            self._logger,
            logging.INFO,
            "research_request_started",
            provider=self.provider_name,
            model=self.settings.model,
            thinking_level=self.settings.thinking_level,
        )
        try:
            async with asyncio.timeout(self.settings.timeout_seconds):
                interaction = await create(**payload)
            result, observation = _normalize_interaction(
                interaction,
                request,
                model=self.settings.model,
            )
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            error: ResearchError = ResearchTimeoutError("Gemini research request timed out")
        except ResearchError as exc:
            error = exc
        # The SDK exposes several transport-specific exception families. This
        # boundary must convert all of them into the stable application errors.
        except Exception as exc:  # noqa: BLE001
            error = _map_provider_error(exc)
        else:
            self._last_observation = observation
            _log_event(
                self._logger,
                logging.INFO,
                "research_request_completed",
                provider=self.provider_name,
                model=self.settings.model,
                thinking_level=self.settings.thinking_level,
                provider_request_id=result.provider_request_id,
                duration_ms=round((self._monotonic() - started) * 1000, 1),
                search_used=result.search_used,
                grounded=result.grounded,
                search_query_count=len(result.search_queries),
                source_count=len(result.sources),
                citation_count=len(result.citations),
                warning_count=len(result.warnings),
            )
            return result

        _log_event(
            self._logger,
            logging.ERROR,
            "research_request_failed",
            provider=self.provider_name,
            model=self.settings.model,
            thinking_level=self.settings.thinking_level,
            duration_ms=round((self._monotonic() - started) * 1000, 1),
            failure_class=error.failure_class.value,
        )
        raise error

    async def close(self) -> None:
        """Idempotently close only clients owned by this provider."""

        if self._closed:
            return
        self._closed = True
        if not self._owns_client:
            return
        async_client = _field(self._client, "aio")
        close = _field(async_client, "aclose")
        if not callable(close):
            close = _field(self._client, "aclose")
        if not callable(close):
            close = _field(self._client, "close")
        if not callable(close):
            return
        result = close()
        if inspect.isawaitable(result):
            await result

    def _request_payload(self, request: ResearchRequest) -> dict[str, object]:
        return {
            "model": self.settings.model,
            "input": (
                f"{_RESEARCH_WORKER_INSTRUCTION}\n\n"
                f"Research query:\n{request.original_query}"
            ),
            "tools": [{"type": "google_search"}],
            "store": False,
            "timeout": self.settings.timeout_seconds,
            "generation_config": {"thinking_level": self.settings.thinking_level},
        }


def _normalize_interaction(
    interaction: object,
    request: ResearchRequest,
    *,
    model: str,
) -> tuple[ResearchResult, GeminiInteractionObservation]:
    warnings = _WarningCollector()
    sources = _SourceRegistry(warnings)
    steps = _sequence(_field(interaction, "steps"))
    step_types: list[str] = []
    queries: list[str] = []
    seen_queries: set[str] = set()
    fallback_text: list[str] = []
    citations: list[ResearchCitation] = []
    search_call_count = 0
    search_result_count = 0
    model_output_count = 0
    url_citation_count = 0

    for step in steps:
        step_type = _normalize_optional_text(_field(step, "type"))
        step_types.append(step_type if step_type in _RECOGNIZED_STEP_TYPES else "unknown")
        if step_type == "google_search_call":
            search_call_count += 1
            _append_search_queries(step, queries, seen_queries)
        elif step_type == "google_search_result":
            search_result_count += 1
            _normalize_search_result(step, sources, warnings)
        elif step_type == "model_output":
            model_output_count += 1
            texts, normalized_citations, count = _normalize_model_output(step, sources, warnings)
            fallback_text.extend(texts)
            citations.extend(normalized_citations)
            url_citation_count += count
        elif step_type == "thought":
            continue
        else:
            warnings.add("unknown_step_type")

    grounded_text = _provider_text(_field(interaction, "output_text"))
    if grounded_text is None and fallback_text:
        grounded_text = "\n\n".join(fallback_text)
    if grounded_text is None:
        raise ResearchMalformedResponseError("Gemini returned no usable research output")

    search_used = search_call_count > 0
    linked_citations = sum(citation.source_id is not None for citation in citations)
    usable_google_evidence = bool(sources.values) or linked_citations > 0
    grounded = search_used and usable_google_evidence
    if search_used and linked_citations == 0:
        warnings.add("no_linked_url_citations")

    provider_request_id = _safe_provider_request_id(_field(interaction, "id"))
    status = _safe_structural_text(_field(interaction, "status"))
    observation = GeminiInteractionObservation(
        interaction_type=f"{type(interaction).__module__}.{type(interaction).__name__}",
        interaction_id_present=provider_request_id is not None,
        status=status,
        output_text_available=True,
        step_count=len(steps),
        step_types=tuple(step_types),
        google_search_call_count=search_call_count,
        google_search_result_count=search_result_count,
        model_output_count=model_output_count,
        search_query_count=len(queries),
        url_citation_count=url_citation_count,
        usable_google_evidence=usable_google_evidence,
    )
    return (
        ResearchResult(
            original_query=request.original_query,
            grounded_text=grounded_text,
            provider="gemini",
            model=model,
            search_queries=tuple(queries),
            sources=tuple(sources.values),
            citations=tuple(citations),
            warnings=tuple(warnings.values),
            searched_at=datetime.now(timezone.utc),
            search_used=search_used,
            grounded=grounded,
            provider_request_id=provider_request_id,
        ),
        observation,
    )


def _append_search_queries(step: object, output: list[str], seen: set[str]) -> None:
    arguments = _field(step, "arguments")
    raw_queries = _sequence(_field(arguments, "queries"))
    if not raw_queries:
        raw_queries = (_field(arguments, "query"),)
    for value in raw_queries:
        query = _normalize_optional_text(value)
        if query is not None and query not in seen:
            seen.add(query)
            output.append(query)


def _normalize_search_result(
    step: object,
    sources: _SourceRegistry,
    warnings: _WarningCollector,
) -> None:
    if _field(step, "is_error") is True:
        warnings.add("search_result_error")
        return
    entries = _entry_sequence(_field(step, "result"))
    found_suggestion = False
    found_source = False
    found_partial = False
    for entry in entries:
        uri = _normalize_url(_field(entry, "url"))
        title = _normalize_optional_text(_field(entry, "title"))
        if uri is not None:
            sources.upsert(uri, title)
            found_source = True
            continue
        if _normalize_optional_text(_field(entry, "search_suggestions")) is not None:
            found_suggestion = True
            continue
        if any(_field(entry, name) is not None for name in ("url", "title", "snippet")):
            found_partial = True
    if found_suggestion:
        warnings.add("search_suggestions_ignored")
    if found_suggestion and not found_source:
        warnings.add("search_suggestions_only")
    if found_partial:
        warnings.add("search_result_metadata_incomplete")
    if not entries:
        warnings.add("empty_search_result")


def _normalize_model_output(
    step: object,
    sources: _SourceRegistry,
    warnings: _WarningCollector,
) -> tuple[list[str], list[ResearchCitation], int]:
    texts: list[str] = []
    citations: list[ResearchCitation] = []
    citation_count = 0
    for block in _sequence(_field(step, "content")):
        if _normalize_optional_text(_field(block, "type")) != "text":
            continue
        text = _provider_text(_field(block, "text"))
        if text is None:
            continue
        texts.append(text)
        for annotation in _sequence(_field(block, "annotations")):
            annotation_type = _normalize_optional_text(_field(annotation, "type"))
            if annotation_type == "url_citation":
                citation_count += 1
                citations.append(_normalize_url_citation(annotation, text, sources, warnings))
            elif annotation_type is None:
                warnings.add("citation_metadata_incomplete")
            else:
                warnings.add("unknown_annotation_type")
    return texts, citations, citation_count


def _normalize_url_citation(
    annotation: object,
    text: str,
    sources: _SourceRegistry,
    warnings: _WarningCollector,
) -> ResearchCitation:
    start_index, end_index = _validated_utf8_range(annotation, text, warnings)
    uri = _normalize_url(_field(annotation, "url"))
    source_id: str | None = None
    if uri is None:
        warnings.add("citation_url_missing_or_invalid")
    else:
        title = _normalize_optional_text(_field(annotation, "title"))
        source = sources.upsert(uri, title)
        source_id = source.source_id
    if start_index is None:
        return ResearchCitation(source_id=source_id)
    return ResearchCitation(
        source_id=source_id,
        text=text,
        start_index=start_index,
        end_index=end_index,
        offset_unit="utf8_byte",
    )


def _validated_utf8_range(
    annotation: object,
    text: str,
    warnings: _WarningCollector,
) -> tuple[int | None, int | None]:
    start_index = _integer(_field(annotation, "start_index"))
    end_index = _integer(_field(annotation, "end_index"))
    if start_index is None and end_index is None:
        return None, None
    if start_index is None or end_index is None:
        warnings.add("citation_range_incomplete")
        return None, None
    encoded = text.encode("utf-8")
    if (
        start_index < 0
        or end_index < start_index
        or end_index > len(encoded)
        or not _is_utf8_boundary(encoded, start_index)
        or not _is_utf8_boundary(encoded, end_index)
    ):
        warnings.add("citation_range_invalid")
        return None, None
    return start_index, end_index


def _is_utf8_boundary(value: bytes, index: int) -> bool:
    try:
        value[:index].decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


@dataclass(slots=True)
class _SourceRegistry:
    warnings: _WarningCollector
    values: list[ResearchSource] = field(init=False, default_factory=list)
    _positions: dict[str, int] = field(init=False, default_factory=dict)

    def upsert(self, uri: str, title: str | None) -> ResearchSource:
        position = self._positions.get(uri)
        if position is not None:
            current = self.values[position]
            if current.title is None and title is not None:
                current = replace(current, title=title)
                self.values[position] = current
            return current
        if title is None:
            self.warnings.add("source_metadata_incomplete")
        source = ResearchSource(
            source_id=f"gemini-url-{hashlib.sha256(uri.encode('utf-8')).hexdigest()[:16]}",
            title=title,
            uri=uri,
            domain=_url_domain(uri),
        )
        self._positions[uri] = len(self.values)
        self.values.append(source)
        return source


@dataclass(slots=True)
class _WarningCollector:
    values: list[str] = field(init=False, default_factory=list)
    _seen: set[str] = field(init=False, default_factory=set)

    def add(self, warning: str) -> None:
        if warning not in self._seen:
            self._seen.add(warning)
            self.values.append(warning)


def _normalize_url(value: object) -> str | None:
    raw = _normalize_optional_text(value)
    if raw is None:
        return None
    try:
        parsed = urlsplit(raw)
        if parsed.scheme.casefold() not in {"http", "https"} or parsed.hostname is None:
            return None
        if parsed.username is not None or parsed.password is not None:
            return None
        hostname = parsed.hostname.casefold()
        port = parsed.port
    except ValueError:
        return None
    host = f"[{hostname}]" if ":" in hostname else hostname
    netloc = f"{host}:{port}" if port is not None else host
    return urlunsplit((parsed.scheme.casefold(), netloc, parsed.path, parsed.query, ""))


def _url_domain(uri: str) -> str | None:
    try:
        return urlsplit(uri).hostname
    except ValueError:
        return None


def _map_provider_error(exc: Exception) -> ResearchError:
    status_code = _status_code(exc)
    type_name = type(exc).__name__.casefold()
    if status_code in {401, 403} or any(
        marker in type_name for marker in ("auth", "permission", "unauthorized")
    ):
        return ResearchAuthenticationError("Gemini authentication failed")
    if status_code == 429 or any(
        marker in type_name for marker in ("ratelimit", "quota", "resourceexhausted")
    ):
        return ResearchRateLimitError("Gemini rate limit was reached")
    if status_code is not None and 400 <= status_code < 500:
        return ResearchInvalidRequestError("Gemini rejected the research request")
    if isinstance(exc, TimeoutError) or "timeout" in type_name:
        return ResearchTimeoutError("Gemini research request timed out")
    if status_code is not None and status_code >= 500:
        return ResearchTransientError("Gemini service is temporarily unavailable")
    if any(marker in type_name for marker in ("connection", "network", "server", "transport")):
        return ResearchTransientError("Gemini network or service failure")
    return ResearchTransientError("Gemini provider request failed")


def _status_code(exc: Exception) -> int | None:
    value = _field(exc, "status_code")
    if value is None:
        value = _field(exc, "code")
    if value is None:
        value = _field(_field(exc, "response"), "status_code")
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _log_event(logger: logging.Logger, level: int, event: str, **fields: object) -> None:
    safe_fields = {key: value for key, value in fields.items() if value is not None}
    logger.log(level, event, extra={"research_event": event, "research_fields": safe_fields})


def _field(value: object, name: str) -> object:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _sequence(value: object) -> tuple[object, ...]:
    if value is None or isinstance(value, (str, bytes, bytearray, Mapping)):
        return ()
    if isinstance(value, Sequence):
        return tuple(value)
    try:
        return tuple(value)
    except TypeError:
        return ()


def _entry_sequence(value: object) -> tuple[object, ...]:
    if isinstance(value, Mapping):
        return (value,)
    return _sequence(value)


def _normalize_optional_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = " ".join(unicodedata.normalize("NFKC", value).split())
    return normalized or None


def _provider_text(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value


def _integer(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _safe_provider_request_id(value: object) -> str | None:
    normalized = _normalize_optional_text(value)
    if normalized is None or _SAFE_REQUEST_ID.fullmatch(normalized) is None:
        return None
    return normalized


def _safe_structural_text(value: object) -> str | None:
    normalized = _normalize_optional_text(value)
    if normalized is None or _SAFE_REQUEST_ID.fullmatch(normalized) is None:
        return None
    return normalized
