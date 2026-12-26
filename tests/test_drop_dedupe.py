"""Regression: one webpage drop must yield one primary image attachment."""

from __future__ import annotations

import hashlib
import unittest
from pathlib import Path
from unittest.mock import patch

from drop_ingest import dedupe_image_payloads, load_drop_image, normalize_drop_urls
from html_image_extract import collapse_webpage_drop_urls, extract_primary_image_url

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = (ROOT / "tests" / "fixtures" / "article_drop.html").read_bytes()
PAGE = "https://news.example/das-kann-die-neue-generation-der-bilder-kis-110091126.html"
HERO = "https://cdn.example/media/hero-main.jpg"


def _jpeg(marker: bytes = b"hero") -> bytes:
    return b"\xff\xd8\xff\xe0" + (b"\x00" * 16) + marker


class WebpageDropDedupeTests(unittest.TestCase):
    def test_collapse_og_and_page_to_single_image_url(self) -> None:
        collapsed = collapse_webpage_drop_urls(
            [
                PAGE,
                HERO,
                "https://cdn.example/media/inline.jpg",
            ]
        )
        self.assertEqual(collapsed, [HERO])

    def test_normalize_uri_list_and_html_same_image(self) -> None:
        urls = normalize_drop_urls([PAGE, HERO, HERO, PAGE])
        self.assertEqual(urls, [HERO])

    def test_page_only_keeps_single_page_for_recovery(self) -> None:
        self.assertEqual(normalize_drop_urls([PAGE]), [PAGE])

    def test_multi_image_drop_without_page_keeps_all(self) -> None:
        urls = normalize_drop_urls(
            [
                "https://cdn.example/a.png",
                "https://cdn.example/b.png",
            ]
        )
        self.assertEqual(
            urls,
            [
                "https://cdn.example/a.png",
                "https://cdn.example/b.png",
            ],
        )

    def test_dedupe_identical_bytes_different_names(self) -> None:
        blob = _jpeg(b"same")
        unique = dedupe_image_payloads(
            [
                ("hero-a.jpg", blob),
                ("hero-b.jpg", blob),
                ("hero-a.jpg", blob),
            ]
        )
        self.assertEqual(len(unique), 1)
        self.assertEqual(unique[0][0], "hero-a.jpg")
        self.assertEqual(unique[0][2], hashlib.sha256(blob).hexdigest())

    def test_different_images_same_filename_kept(self) -> None:
        a = _jpeg(b"aaa")
        b = _jpeg(b"bbb")
        unique = dedupe_image_payloads(
            [
                ("photo.jpg", a),
                ("photo.jpg", b),
            ]
        )
        self.assertEqual(len(unique), 2)
        self.assertNotEqual(unique[0][2], unique[1][2])

    def test_og_and_img_same_target_extracts_one_primary(self) -> None:
        html = b"""
        <html><head>
          <meta property="og:image" content="https://cdn.example/media/hero-main.jpg"/>
          <meta name="twitter:image" content="https://cdn.example/media/hero-main.jpg"/>
        </head><body>
          <img src="https://cdn.example/media/hero-main.jpg" width="1200" height="800"/>
        </body></html>
        """
        self.assertEqual(extract_primary_image_url(html, PAGE), HERO)

    def test_simultaneous_identical_downloads_dedupe(self) -> None:
        jpeg = _jpeg(b"twin")

        class _ImgResp:
            status = 200
            headers = {"Content-Type": "image/jpeg"}

            def __init__(self, final: str) -> None:
                self._final = final
                self._done = False

            def geturl(self) -> str:
                return self._final

            def read(self, _size: int = -1) -> bytes:
                if self._done:
                    return b""
                self._done = True
                return jpeg

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        class _HtmlResp:
            status = 200
            headers = {"Content-Type": "text/html; charset=utf-8"}

            def geturl(self) -> str:
                return PAGE

            def read(self, _size: int = -1) -> bytes:
                if getattr(self, "_done", False):
                    return b""
                self._done = True
                return FIXTURE

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        # Simulate the pre-fix dual path: fetch image URL then page URL.
        responses = iter(
            [
                _ImgResp(HERO),
                _HtmlResp(),
                _ImgResp(HERO),
            ]
        )

        def fake_urlopen(_req, timeout=0):  # noqa: ANN001
            return next(responses)

        with patch("drop_ingest.urlopen", side_effect=fake_urlopen), patch(
            "drop_ingest._assert_safe_http_url", return_value=None
        ):
            # Without collapse, both URLs would be fetched; normalize collapses first.
            urls = normalize_drop_urls([HERO, PAGE])
            self.assertEqual(urls, [HERO])
            pairs = [load_drop_image(url) for url in urls]
            # Force the duplicate payload that an un-collapsed batch would produce.
            pairs.append(pairs[0])
            unique = dedupe_image_payloads(pairs)
        self.assertEqual(len(unique), 1)
        self.assertEqual(unique[0][1], jpeg)

    def test_repeated_article_drop_is_quiet_duplicate_at_hash_layer(self) -> None:
        blob = _jpeg(b"again")
        first = dedupe_image_payloads([("hero.jpg", blob)])
        second = dedupe_image_payloads([("hero.jpg", blob), ("hero.jpg", blob)])
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertEqual(first[0][2], second[0][2])

    def test_frontend_uses_single_webpage_extraction_path(self) -> None:
        chat = (ROOT / "assets" / "js" / "chat.js").read_text(encoding="utf-8")
        self.assertIn("Webpage drop: one extraction path only", chat)
        self.assertIn("requestDropImages", chat)
        self.assertIn("drop_id", chat)
        self.assertIn("pendingAttachmentFingerprints.add(fingerprint)", chat)

    def test_gui_accepts_drop_id_payload_and_dedupes(self) -> None:
        bridge = (ROOT / "gui.py").read_text(encoding="utf-8")
        self.assertIn("dedupe_image_payloads", bridge)
        self.assertIn('raw.get("drop_id")', bridge)
        self.assertIn('raw.get("urls")', bridge)


if __name__ == "__main__":
    unittest.main()
