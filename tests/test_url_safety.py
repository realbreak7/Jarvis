"""SSRF / scheme guards for tool-driven URLs."""

from __future__ import annotations

import unittest

from url_safety import is_safe_redirect_target, validate_public_http_url


class UrlSafetyTests(unittest.TestCase):
    def test_blocks_dangerous_schemes(self) -> None:
        for url in (
            "file:///etc/passwd",
            "javascript:alert(1)",
            "data:text/html,hi",
            "blob:https://example.com/1",
            "vbscript:msg",
        ):
            result = validate_public_http_url(url, resolve_dns=False)
            self.assertFalse(result.ok, url)

    def test_blocks_private_literals(self) -> None:
        for url in (
            "http://127.0.0.1/",
            "https://[::1]/",
            "http://10.0.0.1/admin",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://localhost/",
            "http://foo.localhost/",
        ):
            result = validate_public_http_url(url, resolve_dns=False)
            self.assertFalse(result.ok, url)

    def test_accepts_public_https_without_dns(self) -> None:
        result = validate_public_http_url("https://example.com/docs", resolve_dns=False)
        self.assertTrue(result.ok)
        self.assertEqual(result.host, "example.com")

    def test_rejects_empty_and_overlong(self) -> None:
        self.assertFalse(validate_public_http_url("", resolve_dns=False).ok)
        self.assertFalse(validate_public_http_url("https://example.com/" + ("a" * 3000), resolve_dns=False).ok)

    def test_rejects_embedded_credentials(self) -> None:
        result = validate_public_http_url("https://user:pass@example.com/", resolve_dns=False)
        self.assertFalse(result.ok)

    def test_redirect_helper(self) -> None:
        self.assertTrue(is_safe_redirect_target("https://example.com/x", resolve_dns=False))
        self.assertFalse(is_safe_redirect_target("http://127.0.0.1/", resolve_dns=False))


if __name__ == "__main__":
    unittest.main()
