"""A bounded, redirect-aware fetcher for selected Brave result pages only."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urljoin, urlsplit

import httpx

from services.config_loader import PageFetchSettings

from .content_decoder import ContentDecoder
from .models import SearchEvidenceItem
from .page_models import FetchedPage, PageFetchStatus
from .url_safety_validator import UrlSafetyValidator


logger = logging.getLogger(__name__)
_REDIRECTS = frozenset({301, 302, 303, 307, 308})


@dataclass(slots=True)
class _RequestByteBudget:
    maximum: int
    used: int = 0

    def can_reserve(self, amount: int) -> bool:
        return amount >= 0 and self.used + amount <= self.maximum

    def add(self, amount: int) -> bool:
        if amount < 0:
            return False
        if not self.can_reserve(amount):
            self.used = self.maximum
            return False
        self.used += amount
        return True


class SafePageFetcher:
    """Fetch only `SearchEvidenceItem` values selected from the current bundle."""

    def __init__(
        self,
        settings: PageFetchSettings,
        validator: UrlSafetyValidator,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not settings.enabled:
            raise ValueError("SafePageFetcher must not be constructed while disabled.")
        self._settings = settings
        self._validator = validator
        self._timeout = httpx.Timeout(
            settings.timeout_seconds, connect=settings.connect_timeout_seconds
        )
        self._client = client or httpx.AsyncClient(
            follow_redirects=False,
            trust_env=False,
            timeout=self._timeout,
        )
        self._owns_client = client is None
        self._semaphore = asyncio.Semaphore(settings.max_concurrent)
        self._closed = False

    @property
    def trust_environment_proxy(self) -> bool:
        return False

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._owns_client:
            await self._client.aclose()

    async def fetch_selected(
        self, selected: tuple[SearchEvidenceItem, ...]
    ) -> tuple[FetchedPage, ...]:
        """Use a request-local byte budget and never accept a raw user URL."""
        budget = _RequestByteBudget(self._settings.max_total_response_bytes)
        pages: list[FetchedPage] = []
        for item in selected[:self._settings.max_pages_per_request]:
            if budget.used >= budget.maximum:
                pages.append(self._failure(
                    item, f"page-{item.citation_id}", item.url, item.url,
                    PageFetchStatus.TOO_LARGE, time.monotonic(),
                    error_code="request_response_byte_limit",
                ))
                continue
            pages.append(await self._fetch_one(item, budget))
        return tuple(pages)

    async def _fetch_one(
        self, item: SearchEvidenceItem, budget: _RequestByteBudget
    ) -> FetchedPage:
        started = time.monotonic()
        fetched_at = datetime.now(timezone.utc)
        page_id = f"page-{item.citation_id}"
        original_url = item.url
        decision = await self._validator.validate(original_url)
        if not decision.allowed or decision.normalized_url is None:
            return self._failure(
                item, page_id, original_url, original_url, PageFetchStatus.BLOCKED_URL,
                started, error_code=decision.reason_code,
            )
        current_url = decision.normalized_url
        initial_host = decision.host
        seen_urls = {current_url}
        redirects = 0
        attempt = 0
        while True:
            try:
                response_result = await self._one_http_get(current_url, budget)
            except _ResponseTooLarge:
                return self._failure(
                    item, page_id, original_url, current_url, PageFetchStatus.TOO_LARGE,
                    started, redirect_count=redirects, error_code="response_byte_limit",
                )
            except asyncio.TimeoutError:
                if attempt < self._settings.max_retries:
                    attempt += 1
                    continue
                return self._failure(
                    item, page_id, original_url, current_url, PageFetchStatus.TIMEOUT,
                    started, redirect_count=redirects, error_code="timeout",
                )
            except httpx.TimeoutException:
                if attempt < self._settings.max_retries:
                    attempt += 1
                    continue
                return self._failure(
                    item, page_id, original_url, current_url, PageFetchStatus.TIMEOUT,
                    started, redirect_count=redirects, error_code="timeout",
                )
            except httpx.RequestError:
                if attempt < self._settings.max_retries:
                    attempt += 1
                    continue
                return self._failure(
                    item, page_id, original_url, current_url, PageFetchStatus.CONNECTION_ERROR,
                    started, redirect_count=redirects, error_code="connection_error",
                )
            status, headers, body = response_result
            if status in _REDIRECTS:
                if redirects >= self._settings.max_redirects:
                    return self._failure(
                        item, page_id, original_url, current_url, PageFetchStatus.REDIRECT_BLOCKED,
                        started, redirect_count=redirects, error_code="redirect_limit",
                    )
                location = headers.get("location")
                if not location:
                    return self._failure(
                        item, page_id, original_url, current_url, PageFetchStatus.INVALID_RESPONSE,
                        started, redirect_count=redirects, error_code="redirect_location_missing",
                    )
                candidate = urljoin(current_url, location)
                redirect_decision = await self._validator.validate(candidate)
                if not redirect_decision.allowed or redirect_decision.normalized_url is None:
                    return self._failure(
                        item, page_id, original_url, current_url, PageFetchStatus.REDIRECT_BLOCKED,
                        started, redirect_count=redirects, error_code=redirect_decision.reason_code,
                    )
                if not _redirect_domain_allowed(
                    initial_host, redirect_decision.host,
                    allow_cross=self._settings.allow_cross_domain_redirects,
                    allow_subdomain=self._settings.allow_subdomain_redirects,
                ):
                    return self._failure(
                        item, page_id, original_url, current_url, PageFetchStatus.REDIRECT_BLOCKED,
                        started, redirect_count=redirects, error_code="redirect_domain_blocked",
                    )
                current_url = redirect_decision.normalized_url
                if current_url in seen_urls:
                    return self._failure(
                        item, page_id, original_url, current_url, PageFetchStatus.REDIRECT_BLOCKED,
                        started, redirect_count=redirects, error_code="redirect_loop",
                    )
                seen_urls.add(current_url)
                redirects += 1
                attempt = 0
                continue
            if not 200 <= status <= 299 or status == 206:
                if 500 <= status <= 599 and attempt < self._settings.max_retries:
                    attempt += 1
                    continue
                return self._failure(
                    item, page_id, original_url, current_url, PageFetchStatus.HTTP_ERROR,
                    started, http_status=status, redirect_count=redirects,
                    error_code=f"http_{status}",
                )
            if status == 204:
                return self._failure(
                    item, page_id, original_url, current_url, PageFetchStatus.EMPTY_CONTENT,
                    started, http_status=status, redirect_count=redirects,
                    error_code="empty_content",
                )
            content_type, charset = _content_type(headers.get("content-type"))
            if content_type is None or content_type not in self._settings.allowed_content_types:
                return self._failure(
                    item, page_id, original_url, current_url,
                    PageFetchStatus.UNSUPPORTED_CONTENT_TYPE, started, http_status=status,
                    content_type=content_type, redirect_count=redirects,
                    error_code="unsupported_content_type",
                )
            if not body:
                return self._failure(
                    item, page_id, original_url, current_url, PageFetchStatus.EMPTY_CONTENT,
                    started, http_status=status, content_type=content_type,
                    charset=charset, redirect_count=redirects, error_code="empty_content",
                )
            decoder = ContentDecoder(max_characters=self._settings.max_html_characters)
            decoded = decoder.decode(
                body, declared_charset=charset, is_html=content_type == "text/html"
            )
            if decoded.text is None:
                return self._failure(
                    item, page_id, original_url, current_url, PageFetchStatus.EMPTY_CONTENT,
                    started, http_status=status, content_type=content_type,
                    charset=decoded.charset or charset, raw_bytes=len(body),
                    redirect_count=redirects, error_code=decoded.error_code,
                )
            return FetchedPage(
                page_id=page_id, source_result_id=item.result_id, original_url=original_url,
                final_url=current_url, source_domain=urlsplit(current_url).hostname or item.source_domain,
                status=PageFetchStatus.SUCCESS, http_status=status, content_type=content_type,
                charset=decoded.charset or charset, title=None, raw_byte_count=len(body),
                decoded_character_count=len(decoded.text), redirect_count=redirects,
                fetched_at_utc=fetched_at,
                duration_ms=_duration_ms(started), content=decoded.text, error_code=None,
                decode_warnings=decoded.warnings,
            )

    async def _one_http_get(
        self, url: str, budget: _RequestByteBudget
    ) -> tuple[int, dict[str, str], bytes]:
        try:
            await asyncio.wait_for(
                self._semaphore.acquire(), timeout=self._settings.queue_timeout_seconds
            )
        except asyncio.TimeoutError:
            raise asyncio.TimeoutError("page_fetch_queue_timeout") from None
        try:
            headers = {"User-Agent": self._settings.user_agent, "Accept-Encoding": "identity"}
            async with self._client.stream(
                "GET", url, headers=headers, follow_redirects=False, timeout=self._timeout
            ) as response:
                safe_headers = {
                    name.casefold(): value
                    for name, value in response.headers.items()
                    if name.casefold() in {"content-type", "content-length", "location"}
                }
                if response.status_code in _REDIRECTS or not 200 <= response.status_code <= 299 or response.status_code == 206:
                    return response.status_code, safe_headers, b""
                content_type, _ = _content_type(safe_headers.get("content-type"))
                if content_type is None or content_type not in self._settings.allowed_content_types:
                    # Reject PDF, images, archives and unknown bodies before a
                    # response body is iterated or retained in RAM.
                    return response.status_code, safe_headers, b""
                declared_length = _safe_content_length(safe_headers.get("content-length"))
                if declared_length is not None and (
                    declared_length > self._settings.max_response_bytes_per_page
                    or not budget.can_reserve(declared_length)
                ):
                    raise _ResponseTooLarge
                chunks: list[bytes] = []
                page_bytes = 0
                async for chunk in response.aiter_bytes():
                    page_bytes += len(chunk)
                    total_within_limit = budget.add(len(chunk))
                    if (
                        page_bytes > self._settings.max_response_bytes_per_page
                        or not total_within_limit
                    ):
                        raise _ResponseTooLarge
                    chunks.append(chunk)
                return response.status_code, safe_headers, b"".join(chunks)
        except _ResponseTooLarge:
            raise
        finally:
            self._semaphore.release()

    def _failure(
        self,
        item: SearchEvidenceItem,
        page_id: str,
        original_url: str,
        final_url: str,
        status: PageFetchStatus,
        started: float,
        *,
        http_status: int | None = None,
        content_type: str | None = None,
        charset: str | None = None,
        raw_bytes: int = 0,
        redirect_count: int = 0,
        error_code: str | None = None,
    ) -> FetchedPage:
        logger.info(
            "Page fetch source_result_id=%s source_domain=%s fetch_status=%s http_status=%s raw_bytes=%d redirect_count=%d duration_ms=%d.",
            item.result_id, item.source_domain, status.value, http_status, raw_bytes,
            redirect_count, _duration_ms(started),
        )
        return FetchedPage(
            page_id=page_id, source_result_id=item.result_id, original_url=original_url,
            final_url=final_url, source_domain=item.source_domain, status=status,
            http_status=http_status, content_type=content_type, charset=charset,
            title=None, raw_byte_count=raw_bytes, decoded_character_count=0,
            redirect_count=redirect_count, fetched_at_utc=datetime.now(timezone.utc),
            duration_ms=_duration_ms(started), content=None, error_code=error_code,
        )


class _ResponseTooLarge(Exception):
    pass


def _content_type(value: str | None) -> tuple[str | None, str | None]:
    if not value:
        return None, None
    main, *parameters = value.split(";")
    charset = None
    for parameter in parameters:
        name, separator, candidate = parameter.partition("=")
        if separator and name.strip().casefold() == "charset":
            charset = candidate.strip().strip('"') or None
    return main.strip().casefold() or None, charset


def _safe_content_length(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        parsed = int(value)
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def _redirect_domain_allowed(
    initial_host: str | None, redirected_host: str | None, *, allow_cross: bool, allow_subdomain: bool
) -> bool:
    if not initial_host or not redirected_host:
        return False
    if initial_host == redirected_host:
        return True
    related = initial_host.endswith(f".{redirected_host}") or redirected_host.endswith(f".{initial_host}")
    return allow_subdomain if related else allow_cross


def _duration_ms(started: float) -> int:
    return max(0, int((time.monotonic() - started) * 1000))
