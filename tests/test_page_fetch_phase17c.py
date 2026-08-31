from __future__ import annotations

from datetime import datetime, timezone
import unittest

import httpx

from services.config_loader import PageFetchSettings
from services.search.content_decoder import ContentDecoder
from services.search.models import SearchEvidenceItem, SourceType
from services.search.page_models import PageFetchStatus
from services.search.safe_page_fetcher import SafePageFetcher
from services.search.url_safety_validator import UrlSafetyValidator


async def _public_resolver(host: str, port: int) -> tuple[str, ...]:
    del host, port
    return ("93.184.216.34",)


async def _mixed_resolver(host: str, port: int) -> tuple[str, ...]:
    del host, port
    return ("93.184.216.34", "127.0.0.1")


def _settings(**changes: object) -> PageFetchSettings:
    values: dict[str, object] = {
        "enabled": True,
        "timeout_seconds": 2.0,
        "connect_timeout_seconds": 1.0,
        "max_retries": 1,
        "max_redirects": 2,
        "max_concurrent": 2,
        "queue_timeout_seconds": 1.0,
        "max_pages_per_request": 4,
        "max_response_bytes_per_page": 1000,
        "max_total_response_bytes": 2000,
        "max_html_characters": 1000,
        "max_extracted_characters_per_page": 800,
        "max_total_extracted_characters": 1600,
        "max_passages_per_page": 4,
        "max_total_passages": 8,
        "max_passage_characters": 300,
        "min_passage_characters": 40,
        "max_evidence_characters": 1000,
        "allowed_content_types": frozenset({"text/html", "text/plain"}),
        "user_agent": "AMI-DiscordBot/1.0",
        "trust_environment_proxy": False,
        "allow_cross_domain_redirects": True,
        "allow_subdomain_redirects": True,
        "reject_url_credentials": True,
        "reject_non_standard_ports": True,
        "enable_prompt_injection_detection": True,
    }
    values.update(changes)
    return PageFetchSettings(**values)  # type: ignore[arg-type]


def _item(url: str = "https://example.com/page") -> SearchEvidenceItem:
    return SearchEvidenceItem(
        citation_id=1,
        title="Example product release",
        source_domain="example.com",
        url=url,
        snippet="Example product release information.",
        published_at=None,
        rank=1,
        source_type=SourceType.OFFICIAL,
        originating_query_index=1,
        result_id="brave-result-1",
    )


class UrlSafetyValidatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_public_idna_url_removes_fragment_and_keeps_query(self) -> None:
        validator = UrlSafetyValidator(resolver=_public_resolver)
        result = await validator.validate("https://xn--bcher-kva.example/path?q=1#fragment")
        self.assertTrue(result.allowed)
        self.assertEqual("https://xn--bcher-kva.example/path?q=1", result.normalized_url)
        self.assertEqual(("93.184.216.34",), result.resolved_addresses)

    async def test_literal_private_and_mixed_dns_answers_are_blocked(self) -> None:
        public = UrlSafetyValidator(resolver=_public_resolver)
        private = await public.validate("http://127.0.0.1:80/private")
        self.assertFalse(private.allowed)
        self.assertEqual("ip_literal_blocked", private.reason_code)
        mixed = UrlSafetyValidator(resolver=_mixed_resolver)
        decision = await mixed.validate("https://example.com/")
        self.assertFalse(decision.allowed)
        self.assertEqual("dns_address_not_public", decision.reason_code)

    async def test_rejects_credentials_schemes_and_non_standard_ports(self) -> None:
        validator = UrlSafetyValidator(resolver=_public_resolver)
        for value in (
            "https://user:password@example.com/",
            "file:///etc/passwd",
            "data:text/plain,hello",
            "javascript:alert(1)",
            "https://example.com:8443/",
        ):
            with self.subTest(value=value):
                self.assertFalse((await validator.validate(value)).allowed)


class SafePageFetcherTests(unittest.IsolatedAsyncioTestCase):
    async def _fetcher(self, handler, **settings: object) -> tuple[SafePageFetcher, httpx.AsyncClient]:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        fetcher = SafePageFetcher(
            _settings(**settings), UrlSafetyValidator(resolver=_public_resolver), client=client
        )
        return fetcher, client

    async def test_safe_relative_redirect_then_html_is_decoded_once(self) -> None:
        seen: list[httpx.Request] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            if request.url.path == "/page":
                return httpx.Response(302, headers={"Location": "/article"})
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                content=b"<article><p>Release version 1.2.3 is current.</p></article>",
            )

        fetcher, client = await self._fetcher(handler)
        try:
            page = (await fetcher.fetch_selected((_item(),)))[0]
        finally:
            await client.aclose()
        self.assertEqual(PageFetchStatus.SUCCESS, page.status)
        self.assertEqual("https://example.com/article", page.final_url)
        self.assertEqual(1, page.redirect_count)
        self.assertEqual(2, len(seen))
        self.assertEqual("identity", seen[0].headers["accept-encoding"])
        self.assertNotIn("authorization", seen[0].headers)
        self.assertNotIn("cookie", seen[0].headers)

    async def test_redirect_to_localhost_is_blocked_before_second_http_request(self) -> None:
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(302, headers={"Location": "http://localhost/secret"})

        fetcher, client = await self._fetcher(handler)
        try:
            page = (await fetcher.fetch_selected((_item(),)))[0]
        finally:
            await client.aclose()
        self.assertEqual(PageFetchStatus.REDIRECT_BLOCKED, page.status)
        self.assertEqual(1, calls)

    async def test_unsupported_and_oversized_bodies_are_not_accepted(self) -> None:
        async def pdf_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, headers={"Content-Type": "application/pdf"}, content=b"%PDF")

        fetcher, client = await self._fetcher(pdf_handler)
        try:
            pdf = (await fetcher.fetch_selected((_item(),)))[0]
        finally:
            await client.aclose()
        self.assertEqual(PageFetchStatus.UNSUPPORTED_CONTENT_TYPE, pdf.status)
        self.assertIsNone(pdf.content)

        async def large_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/plain", "Content-Length": "1001"},
                content=b"x" * 1001,
            )

        fetcher, client = await self._fetcher(large_handler)
        try:
            large = (await fetcher.fetch_selected((_item(),)))[0]
        finally:
            await client.aclose()
        self.assertEqual(PageFetchStatus.TOO_LARGE, large.status)

    async def test_4xx_does_not_retry_and_client_close_is_idempotent(self) -> None:
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(404, content=b"not found")

        fetcher, client = await self._fetcher(handler)
        try:
            page = (await fetcher.fetch_selected((_item(),)))[0]
            await fetcher.aclose()
            await fetcher.aclose()
        finally:
            await client.aclose()
        self.assertEqual(PageFetchStatus.HTTP_ERROR, page.status)
        self.assertEqual(1, calls)

    async def test_5xx_retries_once_but_success_does_not_repeat(self) -> None:
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(503)
            return httpx.Response(200, headers={"Content-Type": "text/plain"}, content=b"usable text")

        fetcher, client = await self._fetcher(handler)
        try:
            page = (await fetcher.fetch_selected((_item(),)))[0]
        finally:
            await client.aclose()
        self.assertEqual(PageFetchStatus.SUCCESS, page.status)
        self.assertEqual(2, calls)


class ContentDecoderTests(unittest.TestCase):
    def test_header_and_meta_charset_are_bounded_without_binary_coercion(self) -> None:
        decoder = ContentDecoder(max_characters=30)
        header = decoder.decode("caf\xe9".encode("cp1252"), declared_charset="windows-1252", is_html=False)
        self.assertEqual("café", header.text)
        meta = ContentDecoder(max_characters=100).decode(
            b'<meta charset="windows-1252"><p>caf\xe9</p>',
            declared_charset=None, is_html=True,
        )
        self.assertIn("café", meta.text or "")
        nul = decoder.decode(b"text\x00" * 40, declared_charset="utf-8", is_html=False)
        self.assertIsNone(nul.text)
        self.assertEqual("binary_nul_content", nul.error_code)
