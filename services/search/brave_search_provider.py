"""Async, single-provider adapter for Brave Web Search API."""

import asyncio
import logging
import os
import time
from collections.abc import Mapping

import httpx

from services.config_loader import BraveSearchProviderSettings, SearchExecutionSettings

from .brave_errors import (
    SearchAuthenticationError, SearchBadRequestError, SearchConnectionError,
    SearchInvalidResponseError, SearchPermissionError, SearchProviderError,
    SearchRateLimitError, SearchServerError, SearchTimeoutError,
)
from .brave_response_parser import parse_brave_web_response
from .models import SearchExecutionContext, SearchQuery, SearchResponse


_WEB_SEARCH_PATH = "/res/v1/web/search"
logger = logging.getLogger(__name__)


class BraveSearchProvider:
    """Perform bounded Web Search requests without Discord or LLM dependencies."""

    provider_name = "brave"

    def __init__(
        self,
        settings: BraveSearchProviderSettings,
        execution: SearchExecutionSettings,
        *,
        api_key: str,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not isinstance(settings, BraveSearchProviderSettings):
            raise TypeError("settings must be BraveSearchProviderSettings.")
        if not settings.enabled:
            raise ValueError("A disabled Brave provider must not be constructed.")
        if not isinstance(execution, SearchExecutionSettings):
            raise TypeError("execution must be SearchExecutionSettings.")
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("BRAVE_SEARCH_API_KEY is required when Brave search is enabled.")
        self._settings = settings
        self._execution = execution
        self._api_key = api_key.strip()
        self._client = client or httpx.AsyncClient(timeout=settings.timeout_seconds)
        self._owns_client = client is None
        self._semaphore = asyncio.Semaphore(execution.max_concurrent)
        self._closed = False

    @classmethod
    def from_environment(
        cls,
        settings: BraveSearchProviderSettings,
        execution: SearchExecutionSettings,
        *,
        environment: Mapping[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> "BraveSearchProvider":
        environment = os.environ if environment is None else environment
        key = environment.get("BRAVE_SEARCH_API_KEY", "")
        return cls(settings, execution, api_key=key, client=client)

    async def aclose(self) -> None:
        """Close the one composition-root client once; safe during repeated shutdown."""
        if self._closed:
            return
        self._closed = True
        if self._owns_client:
            await self._client.aclose()

    async def search(self, query: SearchQuery, context: SearchExecutionContext) -> SearchResponse:
        """Issue one logical query with bounded retries for transient transport faults."""
        if self._closed:
            raise SearchConnectionError("Brave search client is closed.")
        started = time.monotonic()
        attempts = 0
        retry_limit = min(self._settings.max_retries, 1)
        while True:
            try:
                (
                    payload,
                    http_status,
                    response_content_type,
                    response_body_present,
                ) = await self._request_payload(query)
                try:
                    items = parse_brave_web_response(
                        payload,
                        query=query,
                        snippet_character_limit=self._execution.max_snippet_characters_per_result,
                    )
                except SearchInvalidResponseError as error:
                    self._attach_response_metadata(
                        error,
                        http_status=http_status,
                        response_content_type=response_content_type,
                        response_body_present=response_body_present,
                    )
                    raise
                response = SearchResponse(
                    query=query, items=items, provider_name=self.provider_name,
                    request_duration_ms=round((time.monotonic() - started) * 1000),
                    success=True,
                )
                self._log_query_diagnostics(
                    context,
                    http_status=http_status,
                    response_content_type=response_content_type,
                    response_body_present=response_body_present,
                    json_parse_success=True,
                    provider_error_code=None,
                    expected_web_results_present=_has_web_result_list(payload),
                    error_category="empty_query_result" if not items else None,
                )
                logger.info(
                    "Brave search completed provider=%s query_index=%d "
                    "query_count_total=%d http_status=%d result_count=%d duration_ms=%d.",
                    self.provider_name,
                    context.query_index,
                    context.query_count_total,
                    http_status,
                    len(response.items),
                    response.request_duration_ms,
                )
                return response
            except SearchProviderError as error:
                self._log_query_diagnostics(
                    context,
                    http_status=error.http_status,
                    response_content_type=error.response_content_type,
                    response_body_present=error.response_body_present,
                    json_parse_success=error.json_parse_success,
                    provider_error_code=error.provider_error_code,
                    expected_web_results_present=error.expected_web_results_present,
                    error_category=error.error_category,
                )
                if not self._is_retryable(error) or attempts >= retry_limit:
                    raise
                attempts += 1

    @staticmethod
    def _is_retryable(error: SearchProviderError) -> bool:
        return isinstance(
            error,
            (
                SearchTimeoutError,
                SearchConnectionError,
                SearchServerError,
                SearchRateLimitError,
            ),
        ) or (
            isinstance(error, SearchInvalidResponseError)
            and error.error_category == "empty_response"
        )

    @staticmethod
    def _attach_response_metadata(
        error: SearchInvalidResponseError,
        *,
        http_status: int,
        response_content_type: str | None,
        response_body_present: bool,
    ) -> None:
        error.http_status = http_status
        error.response_content_type = response_content_type
        error.response_body_present = response_body_present

    def _log_query_diagnostics(
        self,
        context: SearchExecutionContext,
        *,
        http_status: int | None,
        response_content_type: str | None,
        response_body_present: bool,
        json_parse_success: bool,
        provider_error_code: str | None,
        expected_web_results_present: bool,
        error_category: str | None,
    ) -> None:
        logger.info(
            "Brave search query diagnostic provider=%s query_index=%d "
            "query_count_total=%d http_status=%s response_content_type=%s "
            "response_body_present=%s json_parse_success=%s "
            "provider_error_code=%s expected_web_results_present=%s "
            "error_category=%s",
            self.provider_name,
            context.query_index,
            context.query_count_total,
            http_status,
            response_content_type,
            response_body_present,
            json_parse_success,
            provider_error_code,
            expected_web_results_present,
            error_category,
        )

    async def _request_payload(
        self, query: SearchQuery
    ) -> tuple[Mapping[str, object], int, str | None, bool]:
        try:
            await asyncio.wait_for(
                self._semaphore.acquire(), timeout=self._execution.queue_timeout_seconds
            )
        except asyncio.TimeoutError as error:
            raise SearchTimeoutError("Brave search queue wait timed out.") from error
        try:
            params: dict[str, object] = {
                "q": query.text,
                "count": self._settings.result_count,
                "search_lang": self._settings.search_lang,
                "ui_lang": self._settings.ui_lang,
                "safesearch": self._settings.safe_search,
                "extra_snippets": str(self._settings.extra_snippets).lower(),
            }
            if self._settings.country:
                params["country"] = self._settings.country
            if query.freshness is not None:
                params["freshness"] = query.freshness.brave_value(
                    start_date=query.freshness_start_date,
                    end_date=query.freshness_end_date,
                )
            response = await self._client.get(
                f"{self._settings.base_url}{_WEB_SEARCH_PATH}",
                params=params,
                headers={
                    "X-Subscription-Token": self._api_key,
                    "Accept": "application/json",
                },
                timeout=self._settings.timeout_seconds,
            )
        except (httpx.TimeoutException, asyncio.TimeoutError) as error:
            raise SearchTimeoutError("Brave search request timed out.") from error
        except httpx.RequestError as error:
            raise SearchConnectionError("Could not connect to Brave search.") from error
        finally:
            self._semaphore.release()
        response_content_type = _safe_content_type(response.headers.get("content-type"))
        response_body_present = bool(response.content)
        self._raise_for_status(
            response.status_code,
            response_content_type=response_content_type,
            response_body_present=response_body_present,
        )
        if not response_body_present:
            raise SearchInvalidResponseError(
                "Brave returned an empty response.",
                error_category="empty_response",
                http_status=response.status_code,
                response_content_type=response_content_type,
                response_body_present=False,
            )
        try:
            payload = response.json()
        except (ValueError, TypeError) as error:
            raise SearchInvalidResponseError(
                "Brave returned invalid JSON.",
                error_category="invalid_json",
                http_status=response.status_code,
                response_content_type=response_content_type,
                response_body_present=True,
            ) from error
        if not isinstance(payload, Mapping):
            raise SearchInvalidResponseError(
                "Brave returned an invalid JSON object.",
                error_category="schema_mismatch",
                http_status=response.status_code,
                response_content_type=response_content_type,
                response_body_present=True,
                json_parse_success=True,
            )
        return payload, response.status_code, response_content_type, response_body_present

    @staticmethod
    def _raise_for_status(
        status_code: int,
        *,
        response_content_type: str | None,
        response_body_present: bool,
    ) -> None:
        details = {
            "http_status": status_code,
            "response_content_type": response_content_type,
            "response_body_present": response_body_present,
        }
        if status_code == 400:
            raise SearchBadRequestError("Brave rejected the search request.", **details)
        if status_code == 401:
            raise SearchAuthenticationError(
                "Brave search authentication failed.", **details
            )
        if status_code == 403:
            raise SearchPermissionError("Brave search permission was denied.", **details)
        if status_code == 429:
            raise SearchRateLimitError(
                "Brave search rate limit was reached.", **details
            )
        if 500 <= status_code <= 599:
            raise SearchServerError("Brave search service failed.", **details)
        if not 200 <= status_code <= 299:
            raise SearchInvalidResponseError(
                "Brave returned an unexpected HTTP status.",
                error_category="http_error",
                **details,
            )


def _safe_content_type(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    media_type = value.split(";", 1)[0].strip().casefold()
    return media_type[:128] or None


def _has_web_result_list(payload: Mapping[str, object]) -> bool:
    """Report the documented result-list shape without retaining response data."""
    web = payload.get("web")
    return isinstance(web, Mapping) and isinstance(web.get("results"), list)
