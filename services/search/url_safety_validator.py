"""Asynchronous, conservative URL validation for the page-fetch boundary.

DNS preflight cannot eliminate every DNS rebinding / TOCTOU possibility.  This
layer narrows exposure by accepting only selected Brave results, resolving every
hop, rejecting non-public addresses, and requiring a new check for redirects.
It deliberately does not claim to be a complete SSRF defence in isolation.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from urllib.parse import SplitResult, urlsplit, urlunsplit


logger = logging.getLogger(__name__)

Resolver = Callable[[str, int], Awaitable[tuple[str, ...]]]


@dataclass(frozen=True, slots=True)
class UrlSafetyDecision:
    allowed: bool
    normalized_url: str | None
    host: str | None
    port: int | None
    resolved_addresses: tuple[str, ...]
    reason_code: str | None


class UrlSafetyValidator:
    """Validate one source or redirect URL without blocking the event loop."""

    def __init__(
        self,
        *,
        reject_url_credentials: bool = True,
        reject_non_standard_ports: bool = True,
        dns_timeout_seconds: float = 5.0,
        allow_http: bool = True,
        resolver: Resolver | None = None,
    ) -> None:
        if type(reject_url_credentials) is not bool or type(reject_non_standard_ports) is not bool:
            raise TypeError("URL safety flags must be booleans.")
        if type(dns_timeout_seconds) not in (int, float) or dns_timeout_seconds <= 0:
            raise ValueError("dns_timeout_seconds must be positive.")
        if type(allow_http) is not bool:
            raise TypeError("allow_http must be a boolean.")
        self._reject_credentials = reject_url_credentials
        self._reject_non_standard_ports = reject_non_standard_ports
        self._dns_timeout_seconds = float(dns_timeout_seconds)
        self._allow_http = allow_http
        self._resolver = resolver or _resolve_public_candidates

    async def validate(self, url: str, *, emit_log: bool = True) -> UrlSafetyDecision:
        """Validate a URL; callers handling sensitive source URLs may suppress logs."""
        if type(emit_log) is not bool:
            raise TypeError("emit_log must be a boolean.")
        parsed, decision = self._normalize_syntactically(url)
        if decision is not None:
            if emit_log:
                self._log(decision, scheme=None)
            return decision
        assert parsed is not None
        host = parsed.hostname
        assert host is not None
        port = _effective_port(parsed)
        literal = _parse_ip_literal(host)
        if literal is not None:
            decision = UrlSafetyDecision(False, None, host, port, (), "ip_literal_blocked")
            if emit_log:
                self._log(decision, scheme=parsed.scheme)
            return decision
        try:
            addresses = await asyncio.wait_for(
                self._resolver(host, port), timeout=self._dns_timeout_seconds
            )
        except (asyncio.TimeoutError, OSError, socket.gaierror):
            decision = UrlSafetyDecision(False, None, host, port, (), "dns_resolution_failed")
            if emit_log:
                self._log(decision, scheme=parsed.scheme)
            return decision
        normalized_addresses = tuple(sorted({address for address in addresses if isinstance(address, str)}))
        if not normalized_addresses:
            decision = UrlSafetyDecision(False, None, host, port, (), "dns_resolution_failed")
            if emit_log:
                self._log(decision, scheme=parsed.scheme)
            return decision
        if any(not _is_public_address(address) for address in normalized_addresses):
            decision = UrlSafetyDecision(
                False, None, host, port, normalized_addresses, "dns_address_not_public"
            )
            if emit_log:
                self._log(decision, scheme=parsed.scheme)
            return decision
        normalized = _normalized_url(parsed, host)
        decision = UrlSafetyDecision(True, normalized, host, port, normalized_addresses, None)
        if emit_log:
            self._log(decision, scheme=parsed.scheme)
        return decision

    def _normalize_syntactically(
        self, url: str
    ) -> tuple[SplitResult | None, UrlSafetyDecision | None]:
        if not isinstance(url, str) or not url.strip() or len(url) > 8_192:
            return None, UrlSafetyDecision(False, None, None, None, (), "invalid_url")
        try:
            parsed = urlsplit(url.strip())
            port = _effective_port(parsed)
        except ValueError:
            return None, UrlSafetyDecision(False, None, None, None, (), "invalid_url")
        if parsed.scheme not in {"https", "http"}:
            return None, UrlSafetyDecision(False, None, None, None, (), "unsupported_scheme")
        if parsed.scheme == "http" and not self._allow_http:
            return None, UrlSafetyDecision(False, None, parsed.hostname, port, (), "http_not_allowed")
        if parsed.username is not None or parsed.password is not None:
            return None, UrlSafetyDecision(
                False, None, parsed.hostname, port, (), "url_credentials_blocked"
            )
        host = parsed.hostname
        if not host:
            return None, UrlSafetyDecision(False, None, None, port, (), "missing_host")
        try:
            normalized_host = host.encode("idna").decode("ascii").casefold().rstrip(".")
        except UnicodeError:
            return None, UrlSafetyDecision(False, None, None, port, (), "invalid_idna_host")
        if (
            not normalized_host
            or "%" in normalized_host
            or normalized_host in {"localhost", "localhost.localdomain"}
            or normalized_host.endswith(".localhost")
            or "." not in normalized_host
        ):
            return None, UrlSafetyDecision(False, None, normalized_host or None, port, (), "local_or_invalid_host")
        if self._reject_non_standard_ports:
            expected = 443 if parsed.scheme == "https" else 80
            if port != expected:
                return None, UrlSafetyDecision(False, None, normalized_host, port, (), "non_standard_port")
        return parsed._replace(netloc=_replace_netloc(parsed, normalized_host, port)), None

    @staticmethod
    def _log(decision: UrlSafetyDecision, *, scheme: str | None) -> None:
        # Intentionally no complete URL, query string, address, or redirect chain.
        logger.info(
            "Page URL safety scheme=%s domain=%s decision=%s reason_code=%s.",
            scheme, decision.host, "allowed" if decision.allowed else "blocked", decision.reason_code,
        )


def _effective_port(parsed: SplitResult) -> int:
    if parsed.port is not None:
        return parsed.port
    return 443 if parsed.scheme == "https" else 80


def _replace_netloc(parsed: SplitResult, host: str, port: int) -> str:
    default = 443 if parsed.scheme == "https" else 80
    return host if port == default else f"{host}:{port}"


def _normalized_url(parsed: SplitResult, host: str) -> str:
    return urlunsplit((
        parsed.scheme.casefold(), _replace_netloc(parsed, host, _effective_port(parsed)),
        parsed.path or "/", parsed.query, "",
    ))


async def _resolve_public_candidates(host: str, port: int) -> tuple[str, ...]:
    def lookup() -> tuple[str, ...]:
        answers = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        return tuple(answer[4][0] for answer in answers)

    return await asyncio.to_thread(lookup)


def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def _is_public_address(address: str) -> bool:
    try:
        parsed = ipaddress.ip_address(address)
    except ValueError:
        return False
    if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
        parsed = parsed.ipv4_mapped
    # is_global excludes loopback/private/link-local/multicast/unspecified,
    # documentation and reserved ranges, plus carrier-grade NAT in stdlib data.
    return parsed.is_global
