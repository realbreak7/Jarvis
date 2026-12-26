"""Regression tests for safe drag-and-drop image ingest."""

from __future__ import annotations

import base64
import http.server
import ipaddress
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import drop_ingest
from drop_ingest import (
    _PinnedHTTPConnection,
    _PinnedHTTPSConnection,
    _PinnedHttpTarget,
    _assert_safe_http_url,
    _http_get_bytes,
    load_drop_image,
    normalize_drop_urls,
)
from memory_service import AttachmentValidationError


def _png(marker: bytes = b"x") -> bytes:
    return b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (b"\x00" * 13) + marker


class DropIngestTests(unittest.TestCase):
    def test_normalize_download_url_and_uri_list(self) -> None:
        urls = normalize_drop_urls(
            [
                "image/png:photo.png:https://example.com/a.png",
                "https://example.com/a.png",
                "<https://example.com/b.webp>",
                "ftp://evil.example/x.png",
            ]
        )
        self.assertEqual(
            urls,
            [
                "https://example.com/a.png",
                "https://example.com/b.webp",
                "ftp://evil.example/x.png",
            ],
        )

    def test_local_file_drop_within_home(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "drop.png"
            path.write_bytes(_png())
            with patch("drop_ingest._path_is_allowed", return_value=True):
                name, data = load_drop_image(path.as_uri())
            self.assertEqual(name, "drop.png")
            self.assertTrue(data.startswith(b"\x89PNG"))

    def test_rejects_non_image_and_outside_home(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "note.txt"
            bad.write_text("hello", encoding="utf-8")
            with patch("drop_ingest._path_is_allowed", return_value=True):
                with self.assertRaises(AttachmentValidationError):
                    load_drop_image(bad.as_uri())
        with self.assertRaises(AttachmentValidationError):
            load_drop_image("file:///etc/passwd")

    def test_gui_exposes_fetch_drop_images(self) -> None:
        root = Path(__file__).resolve().parents[1]
        bridge = (root / "gui.py").read_text(encoding="utf-8")
        frontend = "\n".join(
            (root / "assets" / "js" / name).read_text(encoding="utf-8")
            for name in ("markdown.js", "core3d.js", "chat.js", "views.js", "app.js")
        )
        self.assertIn("def fetchDropImages", bridge)
        self.assertIn("dropAttachments", bridge)
        self.assertIn("bridge.fetchDropImages", frontend)
        self.assertIn("extractDropUrls", frontend)
        self.assertIn("is-drop-target", frontend)
        self.assertIn("handleComposerDrop", frontend)
        self.assertIn("presentLocalPath", frontend)
        self.assertIn("PRESENTATION_DROP_RE", frontend)


class DropDownloadTests(unittest.TestCase):
    def test_remote_download_validates_bytes(self) -> None:
        png = _png(b"remote")

        class _Resp:
            status = 200
            headers: dict[str, str] = {}

            def geturl(self) -> str:
                return "https://cdn.example/img/noext"

            def read(self, _size: int = -1) -> bytes:
                if getattr(self, "_done", False):
                    return b""
                self._done = True
                return png

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        with patch("drop_ingest.urlopen", return_value=_Resp()), patch(
            "drop_ingest._assert_safe_http_url", return_value=None
        ):
            name, data = load_drop_image("https://cdn.example/img/noext")
        self.assertTrue(name.endswith(".png"))
        self.assertEqual(data, png)


class DropRedirectSecurityTests(unittest.TestCase):
    @staticmethod
    def _response(status: int, *, location: str | None = None, body: bytes | None = None):
        class _Resp:
            headers: dict[str, str] = {"Content-Type": "image/png"}

            def __init__(self) -> None:
                if location is not None:
                    self.headers = {"Location": location}
                self.status = status
                self._body = body or _png(b"redirect")
                self._done = False

            def geturl(self) -> str:
                return self.url

            def read(self, _size: int = -1) -> bytes:
                if self._done:
                    return b""
                self._done = True
                return self._body

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return _Resp()

    @staticmethod
    def _public_dns(host: str, port: int, **_kwargs):
        try:
            ipaddress.ip_address(host)
            return [(None, None, None, None, (host, port))]
        except ValueError:
            pass
        return [(None, None, None, None, ("93.184.216.34", port))]

    def _download_with_responses(self, start: str, *responses):
        calls = []

        def fake_open(request, **_kwargs):
            response = responses[len(calls)]
            response.url = request.full_url
            calls.append((request.full_url, request._jarvis_pinned_target))
            return response

        with patch("drop_ingest.socket.getaddrinfo", side_effect=self._public_dns), patch(
            "drop_ingest.urlopen", side_effect=fake_open
        ):
            result = _http_get_bytes(start)
        return result, calls

    def test_redirect_to_loopback_private_and_link_local_are_blocked(self) -> None:
        for location in ("http://127.0.0.1/image.png", "http://10.0.0.8/image.png", "http://169.254.169.254/meta"):
            with self.subTest(location=location), patch(
                "drop_ingest.socket.getaddrinfo", side_effect=self._public_dns
            ):
                first = self._response(302, location=location)

                def fake_open(request, **_kwargs):
                    first.url = request.full_url
                    return first

                with patch("drop_ingest.urlopen", side_effect=fake_open) as opener:
                    with self.assertRaises(AttachmentValidationError):
                        _http_get_bytes("https://public.example/a.png")
                    self.assertEqual(opener.call_count, 1)

    def test_public_and_relative_redirects_are_allowed(self) -> None:
        result, calls = self._download_with_responses(
            "https://public.example/images/start.png",
            self._response(302, location="../final.png"),
            self._response(200),
        )
        self.assertEqual(result[1], "https://public.example/final.png")
        self.assertEqual([url for url, _target in calls], [
            "https://public.example/images/start.png",
            "https://public.example/final.png",
        ])
        self.assertTrue(all(target.ip == "93.184.216.34" for _url, target in calls))

    def test_redirect_limit_is_three(self) -> None:
        responses = [self._response(302, location=f"https://public.example/{index}.png") for index in range(4)]
        with self.assertRaisesRegex(AttachmentValidationError, "Zu viele Weiterleitungen"):
            self._download_with_responses("https://public.example/start.png", *responses)

    def test_https_downgrade_is_blocked_before_next_request(self) -> None:
        with patch("drop_ingest.socket.getaddrinfo", side_effect=self._public_dns), patch(
            "drop_ingest.urlopen", side_effect=lambda request, **_kwargs: self._response(302, location="http://public.example/a.png")
        ) as opener:
            with self.assertRaisesRegex(AttachmentValidationError, "HTTPS-Drop"):
                _http_get_bytes("https://public.example/a.png")
            self.assertEqual(opener.call_count, 1)

    def test_dns_rebinding_cannot_change_the_connected_ip(self) -> None:
        target = _PinnedHttpTarget(host="public.example", port=443, ip="93.184.216.34")
        connection = _PinnedHTTPConnection(target, "public.example", 443, timeout=1)
        sock = Mock()
        with patch("drop_ingest.socket.create_connection", return_value=sock) as connect:
            connection.connect()
        connect.assert_called_once_with(("93.184.216.34", 443), 1, None)

    def test_unpinned_transport_is_rejected(self) -> None:
        request = drop_ingest.Request("https://public.example/a.png")
        with self.assertRaisesRegex(AttachmentValidationError, "ohne geprüfte Ziel-IP"):
            drop_ingest.urlopen(request, timeout=1)

    def test_real_transport_does_not_follow_redirects(self) -> None:
        requests: list[str] = []

        class RedirectHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                requests.append(self.path)
                self.send_response(302)
                self.send_header("Location", "/final.png")
                self.end_headers()

            def log_message(self, _format: str, *_args) -> None:
                pass

        try:
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
        except PermissionError as error:
            self.skipTest(f"Sandbox erlaubt keinen lokalen Testserver: {error}")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            target = _PinnedHttpTarget(host="example.test", port=server.server_port, ip="127.0.0.1")
            request = drop_ingest.Request("http://example.test/start.png")
            request._jarvis_pinned_target = target
            with drop_ingest.urlopen(request, timeout=1) as response:
                self.assertEqual(response.status, 302)
                self.assertEqual(response.headers.get("Location"), "/final.png")
            self.assertEqual(requests, ["/start.png"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=1)

    def test_mixed_public_and_private_dns_answers_are_rejected(self) -> None:
        answers = [
            (None, None, None, None, ("93.184.216.34", 443)),
            (None, None, None, None, ("10.0.0.8", 443)),
        ]
        with patch("drop_ingest.socket.getaddrinfo", return_value=answers):
            with self.assertRaises(AttachmentValidationError):
                _assert_safe_http_url("https://public.example/a.png")

    def test_pinned_https_keeps_hostname_for_sni_and_certificate_validation(self) -> None:
        target = _PinnedHttpTarget(host="public.example", port=443, ip="93.184.216.34")
        connection = _PinnedHTTPSConnection(target, "public.example", 443, timeout=1)
        raw_socket = Mock()
        tls_socket = Mock()
        context = Mock()
        context.wrap_socket.return_value = tls_socket
        connection._context = context
        with patch("drop_ingest.socket.create_connection", return_value=raw_socket) as connect:
            connection.connect()
        connect.assert_called_once_with(("93.184.216.34", 443), 1, None)
        context.wrap_socket.assert_called_once_with(raw_socket, server_hostname="public.example")


if __name__ == "__main__":
    unittest.main()
