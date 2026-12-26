"""HTTP(S) URL validation and SSRF guards for tool-driven navigation."""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from urllib.parse import urlparse

# Schemes that must never reach the presentation iframe or fetch helpers.
_BLOCKED_SCHEMES = frozenset(
    {
        "file",
        "javascript",
        "data",
        "blob",
        "about",
        "chrome",
        "chrome-extension",
        "vbscript",
        "ws",
        "wss",
        "ftp",
        "ftps",
    }
)


@dataclass(frozen=True)
class UrlCheckResult:
    ok: bool
    url: str = ""
    host: str = ""
    error: str = ""


def _normalize_candidate(url: str) -> str:
    return (url or "").strip()


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Reject loopback, private, link-local, multicast, reserved, and unspecified."""
    if ip.is_loopback or ip.is_private or ip.is_link_local:
        return True
    if ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        return True
    # IPv4-mapped IPv6 (::ffff:x.x.x.x) — check the embedded v4.
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return _is_blocked_ip(ip.ipv4_mapped)
    # Carrier-grade NAT / benchmarking / documentation ranges often flagged for SSRF.
    if isinstance(ip, ipaddress.IPv4Address):
        if ip in ipaddress.ip_network("100.64.0.0/10"):
            return True
        if ip in ipaddress.ip_network("192.0.0.0/24"):
            return True
        if ip in ipaddress.ip_network("192.0.2.0/24"):
            return True
        if ip in ipaddress.ip_network("198.51.100.0/24"):
            return True
        if ip in ipaddress.ip_network("203.0.113.0/24"):
            return True
        if ip in ipaddress.ip_network("240.0.0.0/4"):
            return True
    return False


def _resolve_host_ips(host: str) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Resolve hostname; empty list if DNS fails."""
    # Literal IP in the host field.
    try:
        return [ipaddress.ip_address(host)]
    except ValueError:
        pass
    # Strip brackets from IPv6 literals that survived parsing quirks.
    bare = host[1:-1] if host.startswith("[") and host.endswith("]") else host
    try:
        return [ipaddress.ip_address(bare)]
    except ValueError:
        pass

    ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    try:
        for family, _type, _proto, _canon, sockaddr in socket.getaddrinfo(
            host, None, type=socket.SOCK_STREAM
        ):
            addr = sockaddr[0]
            try:
                ips.append(ipaddress.ip_address(addr))
            except ValueError:
                continue
    except socket.gaierror:
        return []
    return ips


def validate_public_http_url(
    url: str,
    *,
    resolve_dns: bool = True,
    allow_http: bool = True,
) -> UrlCheckResult:
    """Allow only http(s) URLs whose host resolves to non-blocked public addresses.

    When ``resolve_dns`` is False, only scheme/host shape and literal-IP checks run
    (useful for unit tests offline). Production ``open_url`` must resolve.
    """
    raw = _normalize_candidate(url)
    if not raw:
        return UrlCheckResult(ok=False, error="URL is empty")
    if len(raw) > 2048:
        return UrlCheckResult(ok=False, error="URL exceeds maximum length")

    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme in _BLOCKED_SCHEMES:
        return UrlCheckResult(ok=False, error=f"Blocked URL scheme: {scheme or '(none)'}")
    allowed = {"https", "http"} if allow_http else {"https"}
    if scheme not in allowed:
        return UrlCheckResult(ok=False, error="Only http(s) URLs are allowed")
    if not parsed.netloc:
        return UrlCheckResult(ok=False, error="URL missing host")
    if parsed.username or parsed.password:
        return UrlCheckResult(ok=False, error="URLs with embedded credentials are rejected")

    host = (parsed.hostname or "").strip().lower()
    if not host:
        return UrlCheckResult(ok=False, error="URL missing host")
    if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        return UrlCheckResult(ok=False, error="Local hostnames are blocked")

    # Reject obvious metadata / cloud SSRF targets by name.
    if host in {"metadata.google.internal", "metadata", "kubernetes.default", "kubernetes.default.svc"}:
        return UrlCheckResult(ok=False, error="Metadata hostnames are blocked")

    if not resolve_dns:
        # Still block literal private IPs without DNS.
        try:
            lit = ipaddress.ip_address(host[1:-1] if host.startswith("[") else host)
            if _is_blocked_ip(lit):
                return UrlCheckResult(ok=False, error="Address is not publicly routable")
        except ValueError:
            pass
        return UrlCheckResult(ok=True, url=parsed.geturl(), host=host)

    ips = _resolve_host_ips(host)
    if not ips:
        return UrlCheckResult(ok=False, error="Host could not be resolved")
    for ip in ips:
        if _is_blocked_ip(ip):
            return UrlCheckResult(ok=False, error=f"Resolved address is not publicly routable ({ip})")

    # Prefer the normalized geturl() so presentation sees a clean href.
    return UrlCheckResult(ok=True, url=parsed.geturl(), host=host)


def is_safe_redirect_target(url: str, *, resolve_dns: bool = True) -> bool:
    """Re-validate a redirect Location (same rules as the initial URL)."""
    return validate_public_http_url(url, resolve_dns=resolve_dns).ok
