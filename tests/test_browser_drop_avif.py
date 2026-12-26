"""Browser-drop AVIF conversion and HTML rejection."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from drop_ingest import describe_payload, prepare_image_bytes, sniff_image_kind
from memory_service import AttachmentValidationError

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"


class BrowserDropAvifTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.avif = (FIXTURES / "sample.avif").read_bytes()
        cls.png = (FIXTURES / "sample.png").read_bytes()

    def test_fixture_is_avif(self) -> None:
        self.assertEqual(sniff_image_kind(self.avif), "avif")
        self.assertIn("avif", describe_payload(self.avif))

    def test_avif_named_drop_png_converts_to_png(self) -> None:
        # Reproduces desktop error: browser supplies drop.png + AVIF bytes.
        name, data = prepare_image_bytes("drop.png", self.avif)
        self.assertTrue(name.endswith(".png"), name)
        self.assertEqual(sniff_image_kind(data), "png")
        self.assertTrue(data.startswith(b"\x89PNG"))

    def test_html_payload_rejected_with_diagnosis(self) -> None:
        html = b"<!DOCTYPE html><html><body>not an image</body></html>"
        with self.assertRaisesRegex(AttachmentValidationError, "HTML"):
            prepare_image_bytes("drop.png", html)

    def test_native_png_unchanged(self) -> None:
        name, data = prepare_image_bytes("photo.PNG", self.png)
        self.assertEqual(data, self.png)
        self.assertTrue(name.endswith(".png"))

    def test_remote_avif_download_path(self) -> None:
        from drop_ingest import load_drop_image

        class _Resp:
            status = 200
            headers = {"Content-Type": "image/avif"}

            def geturl(self) -> str:
                return "https://cdn.example/img/drop.png"

            def read(self, _size: int = -1) -> bytes:
                if getattr(self, "_done", False):
                    return b""
                self._done = True
                return self.avif  # type: ignore[attr-defined]

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        resp = _Resp()
        resp.avif = self.avif  # type: ignore[attr-defined]
        with patch("drop_ingest.urlopen", return_value=resp), patch(
            "drop_ingest._assert_safe_http_url", return_value=None
        ):
            name, data = load_drop_image("https://cdn.example/img/drop.png")
        self.assertTrue(name.endswith(".png"))
        self.assertEqual(sniff_image_kind(data), "png")


class FrontendBrowserDropContractTests(unittest.TestCase):
    def test_frontend_reports_diagnostics_and_blob_handling(self) -> None:
        chat = (ROOT / "assets" / "js" / "chat.js").read_text(encoding="utf-8")
        bridge = (ROOT / "gui.py").read_text(encoding="utf-8")
        self.assertIn("reportDropDiagnostics", chat)
        self.assertIn("collectDropDiagnostics", chat)
        self.assertIn("resolveBlobOrDataUrls", chat)
        self.assertIn("def reportDropDiagnostics", bridge)
        self.assertIn("prepare_image_bytes", bridge)


if __name__ == "__main__":
    unittest.main()
