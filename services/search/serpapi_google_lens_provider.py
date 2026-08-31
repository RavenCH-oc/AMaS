"""Async SerpApi Google Lens transport and privacy-preserving normalization.

This Phase 19A adapter is intentionally not wired into image-research routing.
It can only operate on a request-local, public HTTPS image URL and never keeps
the raw provider payload, thumbnails, image bytes, or API key.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from collections.abc import Mapping
from dataclasses import replace
from urllib.parse import urlsplit

import httpx

from services.config_loader import SerpApiLensSettings

from .serpapi_lens_models import (
    NormalizedLensVisualMatch,
    SerpApiLensRelatedContent,
    SerpApiLensResult,
)
from .external_http_attempt import ExternalHttpAttempt
from .url_safety_validator import UrlSafetyValidator


logger = logging.getLogger(__name__)

_ENDPOINT = "https://serpapi.com/search.json"
_TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
_LANGUAGE_CODE = re.compile(r"^[A-Za-z]{2}$")


class SerpApiGoogleLensProvider:
    """One bounded Google Lens call using SerpApi's documented REST endpoint."""

    provider_name = "serpapi_google_lens"

    def __init__(
        self,
        settings: SerpApiLensSettings,
        *,
        api_key: str | None,
        client: httpx.AsyncClient | None = None,
        url_safety_validator: UrlSafetyValidator | None = None,
    ) -> None:
        if not isinstance(settings, SerpApiLensSettings):
            raise TypeError("settings must be SerpApiLensSettings.")
        self._settings = settings
        self._api_key = api_key.strip() if isinstance(api_key, str) else ""
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(settings.timeout_seconds), trust_env=False
        )
        self._owns_client = client is None
        self._url_safety_validator = url_safety_validator or UrlSafetyValidator(
            allow_http=False,
        )
        self._closed = False

    @classmethod
    def from_environment(
        cls,
        settings: SerpApiLensSettings,
        *,
        environment: Mapping[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
        url_safety_validator: UrlSafetyValidator | None = None,
    ) -> "SerpApiGoogleLensProvider":
        source = os.environ if environment is None else environment
        return cls(
            settings,
            api_key=source.get(settings.api_key_env),
            client=client,
            url_safety_validator=url_safety_validator,
        )

    @property
    def available(self) -> bool:
        return bool(self._settings.enabled and self._api_key and not self._closed)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_client:
            await self._client.aclose()

    async def search(
        self,
        image_url: str | None,
        country: str,
        language: str | None,
        auto_crop: bool,
        max_visual_matches: int,
        *,
        route_reason: str = "phase19a_direct",
    ) -> SerpApiLensResult:
        """Submit one safe URL-based Lens request, with at most one retry."""
        started = time.monotonic()
        if not self._settings.enabled:
            return self._unavailable("disabled", started)
        if not self._api_key:
            return self._unavailable("missing_api_key", started)
        if self._closed:
            return self._unavailable("provider_closed", started, "transport_error")
        if image_url is None or not isinstance(image_url, str) or not image_url.strip():
            return self._unavailable("missing_public_image_url", started)
        if not _is_https_url(image_url):
            return self._unavailable("invalid_image_url", started)
        if not isinstance(country, str) or not _LANGUAGE_CODE.fullmatch(country):
            return self._unavailable("invalid_image_url", started)
        if type(auto_crop) is not bool:
            raise TypeError("auto_crop must be a boolean.")
        if (
            type(max_visual_matches) is not int
            or not 1 <= max_visual_matches <= self._settings.max_visual_matches
        ):
            raise ValueError("max_visual_matches is outside the configured bound.")

        safety = await self._url_safety_validator.validate(image_url, emit_log=False)
        if not safety.allowed or safety.normalized_url is None:
            return self._unavailable("unsafe_image_url", started)

        parameters = {
            "engine": "google_lens",
            "url": safety.normalized_url,
            "type": self._settings.search_type,
            "country": country.upper(),
            "auto_crop": "true" if auto_crop else "false",
            "safe": self._settings.safe,
            "api_key": self._api_key,
        }
        # SerpApi documents ``hl`` as a two-letter language code.  Never send a
        # locale-shaped value such as zh-TW that this endpoint does not promise.
        if isinstance(language, str) and _LANGUAGE_CODE.fullmatch(language):
            parameters["hl"] = language.casefold()

        retries = 0
        # All local validation and URL safety checks finish above.  Preserve
        # a separate content-free summary for every actual transport call.
        attempts: list[ExternalHttpAttempt] = []
        while True:
            attempt_started = time.monotonic()
            attempt_index = len(attempts) + 1
            try:
                response = await self._client.get(
                    _ENDPOINT,
                    params=parameters,
                    timeout=self._settings.timeout_seconds,
                )
            except httpx.TimeoutException:
                response = None
                category = "timeout"
            except httpx.RequestError:
                response = None
                category = "transport_error"
            else:
                category = None

            if response is None:
                attempts.append(_failed_attempt(
                    attempt_index, category or "transport_error", attempt_started
                ))
                if retries < self._retry_limit:
                    retries += 1
                    continue
                return self._unavailable(
                    category or "transport_error", started, retry_count=retries,
                    attempts=tuple(attempts),
                )
            try:
                payload, json_error = _safe_json(response)
                if response.status_code in _TRANSIENT_HTTP_STATUSES:
                    category = "rate_limited" if response.status_code == 429 else "provider_5xx"
                    attempts.append(_failed_attempt(attempt_index, category, attempt_started))
                    if retries < self._retry_limit:
                        retries += 1
                        continue
                    return self._unavailable(
                        category, started, retry_count=retries, attempts=tuple(attempts)
                    )
                if not 200 <= response.status_code <= 299:
                    category = _http_error_category(response.status_code)
                    attempts.append(_failed_attempt(attempt_index, category, attempt_started))
                    return self._unavailable(
                        category, started, retry_count=retries, attempts=tuple(attempts)
                    )
                if json_error or not isinstance(payload, Mapping):
                    attempts.append(_failed_attempt(attempt_index, "invalid_json", attempt_started))
                    return self._unavailable(
                        "invalid_json", started, retry_count=retries, attempts=tuple(attempts)
                    )
                normalized = _normalize_response(
                    payload,
                    maximum_visual_matches=max_visual_matches,
                    maximum_related_content=self._settings.max_related_content,
                    maximum_per_domain=self._settings.max_results_per_domain,
                    duration_ms=_duration_ms(started),
                    retry_count=retries,
                    http_attempted=True,
                )
                attempts.append(_result_attempt(attempt_index, normalized, attempt_started))
                result = replace(
                    normalized,
                    http_attempted=True,
                    http_attempts=tuple(attempts),
                )
                self._log_result(result, route_reason=route_reason)
                return result
            except Exception:
                attempts.append(_failed_attempt(
                    attempt_index, "internal_response_processing_error", attempt_started
                ))
                return self._unavailable(
                    "internal_response_processing_error",
                    started,
                    retry_count=retries,
                    attempts=tuple(attempts),
                )

    @property
    def _retry_limit(self) -> int:
        return min(self._settings.max_retries, 1)

    def _unavailable(
        self,
        reason: str,
        started: float,
        error_category: str | None = None,
        *,
        retry_count: int = 0,
        attempts: tuple[ExternalHttpAttempt, ...] = (),
    ) -> SerpApiLensResult:
        result = SerpApiLensResult.unavailable(
            reason=reason,
            error_category=error_category,
            duration_ms=_duration_ms(started),
            retry_count=retry_count,
            http_attempted=bool(attempts),
            http_attempts=attempts,
        )
        self._log_result(result, route_reason="phase19a_direct")
        return result
    def _log_result(self, result: SerpApiLensResult, *, route_reason: str) -> None:
        """Emit content-free operational metadata only."""
        domains = {match.source_domain for match in result.visual_matches}
        logger.info(
            "SerpApi Lens provider_available=%s search_invoked=%s route_reason=%s "
            "search_status=%s raw_visual_match_count=%d retained_visual_match_count=%d "
            "related_content_count=%d unique_domain_count=%d exact_match_result_count=%d "
            "quota_decision=not_routed retry_count=%d error_category=%s duration_ms=%d.",
            result.provider_available,
            result.search_invoked,
            _safe_route_reason(route_reason),
            result.search_status,
            result.raw_visual_match_count,
            len(result.visual_matches),
            len(result.related_content),
            len(domains),
            sum(match.exact_match for match in result.visual_matches),
            result.retry_count,
            result.error_category,
            result.duration_ms,
        )


def _failed_attempt(
    attempt_index: int, category: str, started: float
) -> ExternalHttpAttempt:
    return ExternalHttpAttempt(
        attempt_index=attempt_index,
        outcome="timeout" if category == "timeout" else "provider_error",
        error_category=category,
        duration_ms=_duration_ms(started),
        result_count=0,
        usable_result_count=0,
    )


def _result_attempt(
    attempt_index: int,
    result: SerpApiLensResult,
    started: float,
) -> ExternalHttpAttempt:
    return ExternalHttpAttempt(
        attempt_index=attempt_index,
        outcome=(
            "success"
            if result.error_category in {None, "empty_result"}
            else "timeout" if result.error_category == "timeout" else "provider_error"
        ),
        error_category=result.error_category,
        duration_ms=_duration_ms(started),
        result_count=result.raw_visual_match_count,
        usable_result_count=len(result.visual_matches),
    )


def _normalize_response(
    payload: Mapping[str, object],
    *,
    maximum_visual_matches: int,
    maximum_related_content: int,
    maximum_per_domain: int,
    duration_ms: int,
    retry_count: int,
    http_attempted: bool,
) -> SerpApiLensResult:
    metadata = payload.get("search_metadata")
    if not isinstance(metadata, Mapping):
        return SerpApiLensResult.unavailable(
            reason="malformed_response",
            error_category="malformed_response",
            duration_ms=duration_ms,
            retry_count=retry_count,
            http_attempted=http_attempted,
        )
    status = _bounded_text(metadata.get("status"), maximum=80)
    search_id = _bounded_text(metadata.get("id"), maximum=160)
    if status is None:
        return SerpApiLensResult.unavailable(
            reason="malformed_response",
            error_category="malformed_response",
            duration_ms=duration_ms,
            retry_count=retry_count,
            http_attempted=http_attempted,
        )
    if status.casefold() in {"error", "failed"} or payload.get("error") is not None:
        return SerpApiLensResult.unavailable(
            reason="search_failed",
            error_category=_payload_error_category(payload),
            duration_ms=duration_ms,
            retry_count=retry_count,
            http_attempted=http_attempted,
        )
    raw_matches = payload.get("visual_matches")
    if raw_matches is None:
        raw_matches = ()
    if not isinstance(raw_matches, list):
        return SerpApiLensResult.unavailable(
            reason="malformed_response",
            error_category="malformed_response",
            duration_ms=duration_ms,
            retry_count=retry_count,
            http_attempted=http_attempted,
        )
    visual_matches = _normalize_visual_matches(
        raw_matches,
        maximum=maximum_visual_matches,
        maximum_per_domain=maximum_per_domain,
    )
    related_content = _normalize_related_content(
        payload.get("related_content"), maximum=maximum_related_content
    )
    return SerpApiLensResult(
        search_status=status.casefold(),
        search_id=search_id,
        duration_ms=duration_ms,
        visual_matches=visual_matches,
        related_content=related_content,
        knowledge_graph_present=isinstance(payload.get("knowledge_graph"), Mapping),
        ai_overview_available=isinstance(payload.get("ai_overview"), Mapping),
        raw_visual_match_count=len(raw_matches),
        provider_available=True,
        search_invoked=True,
        http_attempted=http_attempted,
        retry_count=retry_count,
        error_category=None if visual_matches else "empty_result",
    )


def _normalize_visual_matches(
    raw_matches: list[object], *, maximum: int, maximum_per_domain: int,
) -> tuple[NormalizedLensVisualMatch, ...]:
    retained: list[NormalizedLensVisualMatch] = []
    domains: dict[str, int] = {}
    titles: set[str] = set()
    for item in raw_matches:
        if not isinstance(item, Mapping):
            continue
        position = item.get("position")
        title = _bounded_text(item.get("title"), maximum=500)
        target_url = _safe_https_url(item.get("link"))
        if type(position) is not int or position < 0 or title is None or target_url is None:
            continue
        domain = _target_domain(target_url)
        if domain is None:
            continue
        title_key = " ".join(title.casefold().split())
        if title_key in titles or domains.get(domain, 0) >= maximum_per_domain:
            continue
        source = _bounded_text(item.get("source"), maximum=300) or domain
        result_type = _bounded_text(item.get("type"), maximum=80) or "visual_match"
        exact_match = (
            item.get("exact_match") is True
            or result_type.casefold() == "exact_match"
        )
        retained.append(NormalizedLensVisualMatch(
            position=position,
            title=title,
            source=source,
            source_domain=domain,
            target_url=target_url,
            exact_match=exact_match,
            result_type=result_type.casefold(),
        ))
        titles.add(title_key)
        domains[domain] = domains.get(domain, 0) + 1
        if len(retained) >= maximum:
            break
    return tuple(retained)


def _normalize_related_content(
    raw_related: object, *, maximum: int,
) -> tuple[SerpApiLensRelatedContent, ...]:
    if not isinstance(raw_related, list):
        return ()
    retained: list[SerpApiLensRelatedContent] = []
    seen: set[tuple[str, str | None]] = set()
    for item in raw_related:
        if not isinstance(item, Mapping):
            continue
        query = _bounded_text(item.get("query"), maximum=500)
        if query is None:
            continue
        target_url = _safe_https_url(item.get("link"))
        domain = _target_domain(target_url) if target_url is not None else None
        key = (query.casefold(), domain)
        if key in seen:
            continue
        seen.add(key)
        retained.append(SerpApiLensRelatedContent(query=query, target_domain=domain))
        if len(retained) >= maximum:
            break
    return tuple(retained)


def _safe_json(response: httpx.Response) -> tuple[object | None, bool]:
    try:
        return response.json(), False
    except (ValueError, TypeError):
        return None, True


def _http_error_category(status_code: int) -> str:
    if status_code in {401, 403}:
        return "authentication_error"
    if status_code == 402:
        return "quota_exceeded"
    if status_code == 429:
        return "rate_limited"
    if 500 <= status_code <= 599:
        return "provider_5xx"
    return "provider_4xx"


def _payload_error_category(payload: Mapping[str, object]) -> str:
    value = payload.get("error")
    if isinstance(value, str):
        lowered = value.casefold()
        if "quota" in lowered or "credit" in lowered:
            return "quota_exceeded"
        if "auth" in lowered or "api key" in lowered:
            return "authentication_error"
    return "search_failed"


def _is_https_url(value: str) -> bool:
    try:
        parsed = urlsplit(value.strip())
    except ValueError:
        return False
    return parsed.scheme.casefold() == "https" and bool(parsed.hostname)


def _safe_https_url(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip() or len(value) > 2_048:
        return None
    if not _is_https_url(value):
        return None
    return value.strip()


def _target_domain(value: str) -> str | None:
    try:
        host = urlsplit(value).hostname
    except ValueError:
        return None
    if host is None:
        return None
    domain = host.casefold().rstrip(".")
    return domain if domain else None


def _bounded_text(value: object, *, maximum: int) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = " ".join(value.split())
    return normalized if normalized and len(normalized) <= maximum else None


def _duration_ms(started: float) -> int:
    return max(0, round((time.monotonic() - started) * 1000))


def _safe_route_reason(value: str) -> str:
    return value if value in {
        "phase19a_direct",
        "future_fallback",
        "not_routed",
        "unavailable_for_request",
        "serpapi_lens",
        "low_identifying_signal",
        "current_pipeline_insufficient",
    } else "unspecified"
