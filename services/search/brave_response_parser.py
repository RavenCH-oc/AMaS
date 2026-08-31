"""Parse Brave Web Search JSON into safe immutable values without retaining JSON."""

import re
from datetime import datetime, timezone
from typing import Any, Mapping
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .brave_errors import SearchInvalidResponseError
from .models import SearchQuery, SearchResultItem


_TRACKING_PARAMETERS = frozenset({
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "gclid", "fbclid",
})
_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def parse_brave_web_response(
    payload: Mapping[str, Any],
    *,
    query: SearchQuery,
    snippet_character_limit: int,
) -> tuple[SearchResultItem, ...]:
    """Read only ``web.results`` and discard malformed individual results.

    A legitimate empty result list, including a successful response without a
    ``web.results`` collection, is returned as ``()``.  Explicitly malformed
    containers remain invalid rather than silently used.
    """
    if not isinstance(payload, Mapping):
        raise SearchInvalidResponseError(
            "Brave returned an invalid JSON object.",
            error_category="schema_mismatch",
            json_parse_success=True,
        )
    if "error" in payload or "errors" in payload:
        raise SearchInvalidResponseError(
            "Brave returned a provider error payload.",
            error_category="provider_error_payload",
            json_parse_success=True,
            provider_error_code=_safe_provider_error_code(payload),
        )
    if "web" not in payload:
        return ()
    web = payload["web"]
    if not isinstance(web, Mapping):
        raise SearchInvalidResponseError(
            "Brave response web result container was invalid.",
            error_category="schema_mismatch",
            json_parse_success=True,
        )
    if "results" not in web:
        return ()
    raw_results = web["results"]
    if not isinstance(raw_results, list):
        raise SearchInvalidResponseError(
            "Brave response web results were invalid.",
            error_category="schema_mismatch",
            json_parse_success=True,
        )
    if type(snippet_character_limit) is not int or snippet_character_limit <= 0:
        raise ValueError("snippet_character_limit must be positive.")

    retrieved_at = datetime.now(timezone.utc)
    items: list[SearchResultItem] = []
    for api_rank, raw in enumerate(raw_results, start=1):
        if not isinstance(raw, Mapping):
            continue
        title = _clean_text(raw.get("title"))
        url = normalize_result_url(raw.get("url"))
        if not title or url is None:
            continue
        snippet = _snippet(raw, limit=snippet_character_limit)
        domain = _source_domain(url)
        if domain is None:
            continue
        result_id = raw.get("id")
        if not isinstance(result_id, str) or not result_id.strip():
            result_id = f"{query.query_id}:{api_rank}"
        items.append(SearchResultItem(
            result_id=result_id.strip()[:2_000], title=title[:2_000], url=url,
            snippet=snippet, source_domain=domain, published_at=_published_at(raw),
            retrieved_at_utc=retrieved_at, rank=api_rank, source_type="unknown",
            provider_name="brave", updated_at=_updated_at(raw),
        ))
    return tuple(items)


def normalize_result_url(raw_url: object) -> str | None:
    """Permit only public credential-free HTTP(S) URLs and remove known trackers."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        return None
    try:
        parsed = urlsplit(raw_url.strip())
    except ValueError:
        return None
    if parsed.scheme.casefold() not in {"http", "https"} or not parsed.hostname:
        return None
    hostname = parsed.hostname.casefold().rstrip(".")
    if hostname == "localhost" or parsed.username is not None or parsed.password is not None:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    query = urlencode(
        [(key, value) for key, value in parse_qsl(parsed.query, keep_blank_values=True)
         if key.casefold() not in _TRACKING_PARAMETERS],
        doseq=True,
    )
    host = hostname if port is None else f"{hostname}:{port}"
    return urlunsplit((parsed.scheme.casefold(), host, parsed.path or "/", query, ""))


def _source_domain(url: str) -> str | None:
    try:
        hostname = urlsplit(url).hostname
    except ValueError:
        return None
    return hostname.casefold().rstrip(".") if hostname else None


def _snippet(raw: Mapping[str, Any], *, limit: int) -> str:
    parts = [_clean_text(raw.get("description"))]
    extras = raw.get("extra_snippets")
    if isinstance(extras, list):
        parts.extend(_clean_text(item) for item in extras)
    text = "\n".join(part for part in parts if part)
    return text[:limit]


def _clean_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return _CONTROL_CHARACTERS.sub("", value).strip()


def _safe_provider_error_code(payload: Mapping[str, Any]) -> str | None:
    """Return only a bounded code marker, never provider error text."""
    error = payload.get("error")
    if isinstance(error, Mapping):
        value = error.get("code")
    else:
        value = payload.get("code")
    if not isinstance(value, str):
        return "present"
    candidate = value.strip()
    if not candidate or len(candidate) > 64:
        return "present"
    if re.fullmatch(r"[A-Za-z0-9_.-]+", candidate) is None:
        return "present"
    return candidate


def _published_at(raw: Mapping[str, Any]) -> datetime | None:
    """Only parse explicit ISO/RFC-like page dates; never invent one from ``age``."""
    return _metadata_datetime(raw, ("page_age", "published_at", "date"))


def _updated_at(raw: Mapping[str, Any]) -> datetime | None:
    """Read an explicit provider update timestamp when it is available."""
    return _metadata_datetime(raw, ("updated_at", "last_updated", "date_modified"))


def _metadata_datetime(raw: Mapping[str, Any], names: tuple[str, ...]) -> datetime | None:
    for name in names:
        value = raw.get(name)
        if not isinstance(value, str) or not value.strip():
            continue
        text = value.strip().replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            continue
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            continue
        return parsed.astimezone(timezone.utc)
    return None
