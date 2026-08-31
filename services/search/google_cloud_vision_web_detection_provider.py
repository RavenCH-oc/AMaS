"""Async Google Cloud Vision Web Detection reverse-image provider.

This adapter intentionally uses the REST API with an API key in the request
header.  It does not use Google SDKs, service accounts, ADC, image URLs, or
durable storage.  Returned values are bounded request-local hints only.
"""

from __future__ import annotations

import asyncio
import base64
import html
import os
import re
import time
from collections.abc import Mapping
from dataclasses import replace
from urllib.parse import urlsplit

import httpx

from services.config_loader import ReverseImageSearchSettings

from .reverse_image_search_provider import (
    ReverseImageEntityHint,
    ReverseImageMatchingPage,
    ReverseImageSearchAvailability,
    ReverseImageSearchProvider,
    ReverseImageSearchResponse,
)
from .external_http_attempt import ExternalHttpAttempt


_ENDPOINT = "https://vision.googleapis.com/v1/images:annotate"
_HTML_TAG = re.compile(r"<[^>]*>")
_TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})


class GoogleCloudVisionWebDetectionProvider(ReverseImageSearchProvider):
    """One bounded `WEB_DETECTION` call with at most one transient retry."""

    provider_name = "google_cloud_vision"

    def __init__(
        self,
        settings: ReverseImageSearchSettings,
        *,
        api_key: str | None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not isinstance(settings, ReverseImageSearchSettings):
            raise TypeError("settings must be ReverseImageSearchSettings.")
        if settings.provider != self.provider_name:
            raise ValueError("Google Cloud Vision requires the google_cloud_vision provider setting.")
        self._settings = settings
        self._api_key = api_key.strip() if isinstance(api_key, str) else ""
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(settings.timeout_seconds),
            trust_env=False,
        )
        self._owns_client = client is None
        self._closed = False

    @classmethod
    def from_environment(
        cls,
        settings: ReverseImageSearchSettings,
        *,
        environment: Mapping[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> "GoogleCloudVisionWebDetectionProvider":
        source = os.environ if environment is None else environment
        return cls(settings, api_key=source.get("GOOGLE_CLOUD_VISION_API_KEY"), client=client)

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
        self, image_bytes: bytes, media_type: str, max_results: int
    ) -> ReverseImageSearchResponse:
        if not self._settings.enabled:
            return ReverseImageSearchResponse.unavailable(
                provider_name=self.provider_name,
                reason="disabled",
            )
        if not self._api_key:
            return ReverseImageSearchResponse.unavailable(
                provider_name=self.provider_name,
                reason="missing_api_key",
                error_category="missing_api_key",
            )
        if self._closed:
            return ReverseImageSearchResponse.unavailable(
                provider_name=self.provider_name,
                reason="provider_closed",
                error_category="transport_error",
            )
        if type(image_bytes) is not bytes or not image_bytes:
            raise ValueError("image_bytes must be non-empty bytes.")
        if not isinstance(media_type, str) or not media_type.strip():
            raise ValueError("media_type must be a non-blank string.")
        if type(max_results) is not int or not 1 <= max_results <= 20:
            raise ValueError("max_results must be from 1 through 20.")

        encoded = base64.b64encode(image_bytes).decode("ascii")
        request_body = {
            "requests": [{
                "image": {"content": encoded},
                "features": [{"type": "WEB_DETECTION", "maxResults": max_results}],
            }],
        }
        started = time.monotonic()
        retries = 0
        # Local validation finishes above.  Each operation below records its
        # own transport boundary, including a transient retry.
        attempts: list[ExternalHttpAttempt] = []
        while True:
            attempt_started = time.monotonic()
            attempt_index = len(attempts) + 1
            try:
                response = await self._client.post(
                    _ENDPOINT,
                    headers={
                        "X-goog-api-key": self._api_key,
                        "Content-Type": "application/json",
                    },
                    json=request_body,
                    timeout=self._settings.timeout_seconds,
                )
            except httpx.TimeoutException:
                category = "timeout"
                response = None
            except httpx.RequestError:
                category = "transport_error"
                response = None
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
                    category or "transport_error", retries, started, tuple(attempts)
                )
            try:
                payload, json_error = _safe_json(response)
                if response.status_code in _TRANSIENT_HTTP_STATUSES:
                    category = (
                        "rate_limited" if response.status_code == 429 else "provider_5xx"
                    )
                    attempts.append(_failed_attempt(attempt_index, category, attempt_started))
                    if retries < self._retry_limit:
                        retries += 1
                        continue
                    return self._unavailable(category, retries, started, tuple(attempts))
                if not 200 <= response.status_code <= 299:
                    category = _error_category_for_http(response.status_code, payload)
                    attempts.append(_failed_attempt(attempt_index, category, attempt_started))
                    return self._unavailable(category, retries, started, tuple(attempts))
                if json_error or not isinstance(payload, Mapping):
                    attempts.append(_failed_attempt(attempt_index, "invalid_json", attempt_started))
                    return self._unavailable("invalid_json", retries, started, tuple(attempts))
                normalized = _parse_web_detection_response(
                    payload,
                    provider_name=self.provider_name,
                    max_results=max_results,
                    retry_count=retries,
                    duration_ms=_duration_ms(started),
                    http_attempted=True,
                )
                attempts.append(_result_attempt(attempt_index, normalized, attempt_started))
                return replace(
                    normalized,
                    http_attempted=True,
                    http_attempts=tuple(attempts),
                )
            except Exception:
                # A post-HTTP parse/normalisation defect remains an attempted
                # provider operation.  Convert it here so the router has a
                # complete, safe attempt ledger rather than guessing from an
                # arbitrary exception attribute.
                attempts.append(_failed_attempt(
                    attempt_index, "internal_response_processing_error", attempt_started
                ))
                return self._unavailable(
                    "internal_response_processing_error", retries, started, tuple(attempts)
                )

    @property
    def _retry_limit(self) -> int:
        return min(self._settings.max_retries, 1)

    def _unavailable(
        self,
        category: str,
        retry_count: int,
        started: float,
        attempts: tuple[ExternalHttpAttempt, ...],
    ) -> ReverseImageSearchResponse:
        return ReverseImageSearchResponse.unavailable(
            provider_name=self.provider_name,
            reason=category,
            error_category=category,
            retry_count=retry_count,
            duration_ms=_duration_ms(started),
            http_attempted=bool(attempts),
            http_attempts=attempts,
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
    response: ReverseImageSearchResponse,
    started: float,
) -> ExternalHttpAttempt:
    outcome = (
        "success"
        if response.error_category in {None, "empty_result"}
        else "timeout" if response.error_category == "timeout" else "provider_error"
    )
    return ExternalHttpAttempt(
        attempt_index=attempt_index,
        outcome=outcome,
        error_category=response.error_category,
        duration_ms=_duration_ms(started),
        result_count=(
            len(response.results) + len(response.matching_pages)
            + len(response.full_matching_images) + len(response.partial_matching_images)
            + len(response.visually_similar_images)
        ),
        usable_result_count=len(response.entity_hints) + len(response.matching_pages),
    )


def _safe_json(response: httpx.Response) -> tuple[object | None, bool]:
    try:
        return response.json(), False
    except (ValueError, TypeError):
        return None, True


def _error_category_for_http(status_code: int, payload: object | None) -> str:
    codes = _safe_error_codes(payload)
    if "BILLING_DISABLED" in codes:
        return "billing_disabled"
    if "SERVICE_DISABLED" in codes:
        return "service_disabled"
    if "API_KEY_INVALID" in codes:
        return "api_key_invalid"
    if "API_KEY_RESTRICTED" in codes or "API_KEY_SERVICE_BLOCKED" in codes:
        return "api_key_restricted"
    if status_code == 403 or "PERMISSION_DENIED" in codes:
        return "permission_denied"
    if status_code == 401:
        return "api_key_invalid"
    if status_code == 400:
        return "malformed_response"
    return "provider_5xx" if 500 <= status_code <= 599 else "malformed_response"


def _safe_error_codes(payload: object | None) -> frozenset[str]:
    if not isinstance(payload, Mapping):
        return frozenset()
    error = payload.get("error")
    if not isinstance(error, Mapping):
        return frozenset()
    values: set[str] = set()
    for value in (error.get("status"), error.get("reason")):
        if isinstance(value, str) and len(value) <= 80:
            values.add(value.upper())
    details = error.get("details")
    if isinstance(details, list):
        for detail in details:
            if not isinstance(detail, Mapping):
                continue
            for value in (detail.get("reason"), detail.get("errorCode")):
                if isinstance(value, str) and len(value) <= 80:
                    values.add(value.upper())
    return frozenset(values)


def _parse_web_detection_response(
    payload: Mapping[str, object],
    *,
    provider_name: str,
    max_results: int,
    retry_count: int,
    duration_ms: int,
    http_attempted: bool,
) -> ReverseImageSearchResponse:
    responses = payload.get("responses")
    if not isinstance(responses, list) or not responses or not isinstance(responses[0], Mapping):
        return ReverseImageSearchResponse.unavailable(
            provider_name=provider_name,
            reason="malformed_response",
            error_category="malformed_response",
            retry_count=retry_count,
            duration_ms=duration_ms,
            http_attempted=http_attempted,
        )
    first = responses[0]
    if isinstance(first.get("error"), Mapping):
        return ReverseImageSearchResponse.unavailable(
            provider_name=provider_name,
            reason=_error_category_for_http(403, {"error": first["error"]}),
            error_category=_error_category_for_http(403, {"error": first["error"]}),
            retry_count=retry_count,
            duration_ms=duration_ms,
            http_attempted=http_attempted,
        )
    detection = first.get("webDetection")
    if detection is None:
        return _empty_response(provider_name, retry_count, duration_ms, http_attempted)
    if not isinstance(detection, Mapping):
        return ReverseImageSearchResponse.unavailable(
            provider_name=provider_name,
            reason="malformed_response",
            error_category="malformed_response",
            retry_count=retry_count,
            duration_ms=duration_ms,
            http_attempted=http_attempted,
        )

    labels = _labels(detection.get("bestGuessLabels"), max_results)
    web_entities = _entity_hints(detection.get("webEntities"), max_results)
    pages, page_title_hints = _matching_pages(detection.get("pagesWithMatchingImages"), max_results)
    hints = _dedupe_hints((*labels, *web_entities, *page_title_hints), maximum=5)
    full = _urls(detection.get("fullMatchingImages"), max_results)
    partial = _urls(detection.get("partialMatchingImages"), max_results)
    similar = _urls(detection.get("visuallySimilarImages"), max_results)
    if not any((hints, pages, full, partial, similar)):
        return _empty_response(provider_name, retry_count, duration_ms, http_attempted)
    return ReverseImageSearchResponse(
        availability=ReverseImageSearchAvailability.AVAILABLE,
        provider_name=provider_name,
        entity_hints=hints,
        matching_pages=pages,
        full_matching_images=full,
        partial_matching_images=partial,
        visually_similar_images=similar,
        best_guess_labels=tuple(hint.name for hint in labels),
        retry_count=retry_count,
        duration_ms=duration_ms,
        http_attempted=http_attempted,
    )


def _empty_response(
    provider_name: str,
    retry_count: int,
    duration_ms: int,
    http_attempted: bool,
) -> ReverseImageSearchResponse:
    return ReverseImageSearchResponse(
        availability=ReverseImageSearchAvailability.AVAILABLE,
        provider_name=provider_name,
        error_category="empty_result",
        retry_count=retry_count,
        duration_ms=duration_ms,
        http_attempted=http_attempted,
    )


def _labels(value: object, maximum: int) -> tuple[ReverseImageEntityHint, ...]:
    labels: list[ReverseImageEntityHint] = []
    if not isinstance(value, list):
        return ()
    for item in value:
        if not isinstance(item, Mapping):
            continue
        label = _bounded_text(item.get("label"))
        if label is not None:
            labels.append(ReverseImageEntityHint(label, 0.65, "best_guess_label"))
        if len(labels) >= maximum:
            break
    return _dedupe_hints(tuple(labels), maximum=maximum)


def _entity_hints(value: object, maximum: int) -> tuple[ReverseImageEntityHint, ...]:
    entities: list[ReverseImageEntityHint] = []
    if not isinstance(value, list):
        return ()
    for item in value:
        if not isinstance(item, Mapping):
            continue
        description = _bounded_text(item.get("description"))
        score = item.get("score")
        if description is None or type(score) not in (int, float):
            continue
        entities.append(ReverseImageEntityHint(
            description,
            max(0.0, min(1.0, float(score))),
            "web_entity",
        ))
        if len(entities) >= maximum:
            break
    return _dedupe_hints(tuple(entities), maximum=maximum)


def _matching_pages(
    value: object, maximum: int,
) -> tuple[tuple[ReverseImageMatchingPage, ...], tuple[ReverseImageEntityHint, ...]]:
    pages: list[ReverseImageMatchingPage] = []
    title_hints: list[ReverseImageEntityHint] = []
    if not isinstance(value, list):
        return (), ()
    seen_urls: set[str] = set()
    for item in value:
        if not isinstance(item, Mapping):
            continue
        url = _safe_http_url(item.get("url"))
        if url is None or url in seen_urls:
            continue
        seen_urls.add(url)
        title = _strip_html_title(item.get("pageTitle"))
        domain = urlsplit(url).hostname
        if domain is None:
            continue
        pages.append(ReverseImageMatchingPage(url, title, domain.casefold()))
        if title:
            title_hints.append(ReverseImageEntityHint(title, 0.40, "matching_page_title"))
        if len(pages) >= maximum:
            break
    return tuple(pages), _dedupe_hints(tuple(title_hints), maximum=maximum)


def _urls(value: object, maximum: int) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    urls: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, Mapping):
            continue
        url = _safe_http_url(item.get("url"))
        if url is None or url in seen:
            continue
        seen.add(url)
        urls.append(url)
        if len(urls) >= maximum:
            break
    return tuple(urls)


def _dedupe_hints(
    values: tuple[ReverseImageEntityHint, ...], *, maximum: int,
) -> tuple[ReverseImageEntityHint, ...]:
    selected: list[ReverseImageEntityHint] = []
    seen: set[str] = set()
    for item in values:
        key = " ".join(item.name.casefold().split())
        if not key or key in seen:
            continue
        seen.add(key)
        selected.append(item)
        if len(selected) >= maximum:
            break
    return tuple(selected)


def _bounded_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    return text[:500] if text else None


def _strip_html_title(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    # This is sanitization, not HTML rendering.  The title is never executed.
    return _bounded_text(html.unescape(_HTML_TAG.sub(" ", value)))


def _safe_http_url(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip() or len(value) > 2_048:
        return None
    try:
        parsed = urlsplit(value.strip())
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    return value.strip()


def _duration_ms(started: float) -> int:
    return max(0, round((time.monotonic() - started) * 1000))
