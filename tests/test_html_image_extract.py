"""Primary-image extraction from browser HTML page drops."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from drop_ingest import load_drop_image, normalize_drop_urls, sniff_image_kind
from html_image_extract import (
    extract_primary_image_url,
    looks_like_direct_image_url,
    looks_like_webpage_url,
    prioritize_drop_urls,
)
from memory_service import AttachmentValidationError

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = (ROOT / "tests" / "fixtures" / "article_drop.html").read_bytes()


class HtmlImageExtractTests(unittest.TestCase):
    def test_prefers_og_image_over_logos_and_pixels(self) -> None:
        url = extract_primary_image_url(
            FIXTURE,
            "https://news.example/das-kann-die-neue-generation-der-bilder-kis-110091126.html",
        )
        self.assertEqual(url, "https://cdn.example/media/hero-main.jpg")

    def test_rejects_ambiguous_multi_image_without_meta(self) -> None:
        html = b"""
        <html><body>
          <img src="https://cdn.example/a.jpg" width="800" height="600" class="photo" />
          <img src="https://cdn.example/b.jpg" width="820" height="610" class="photo" />
        </body></html>
        """
        with self.assertRaisesRegex(AttachmentValidationError, "Mehrere mögliche Bilder"):
            extract_primary_image_url(html, "https://news.example/story.html")

    def test_no_suitable_image(self) -> None:
        html = b"<html><body><img src='/favicon.ico' class='logo'/></body></html>"
        with self.assertRaisesRegex(AttachmentValidationError, "kein geeignetes Artikelbild"):
            extract_primary_image_url(html, "https://news.example/x.html")

    def test_prioritize_image_urls_before_html_pages(self) -> None:
        page = "https://news.example/das-kann-die-neue-generation-der-bilder-kis-110091126.html"
        ordered = prioritize_drop_urls(
            [
                page,
                "https://cdn.example/photo.webp",
                "https://cdn.example/other/path",
            ]
        )
        self.assertEqual(ordered[0], "https://cdn.example/photo.webp")
        self.assertGreater(ordered.index(page), 0)
        self.assertTrue(looks_like_webpage_url(page))
        self.assertTrue(looks_like_direct_image_url(ordered[0]))

    def test_normalize_drop_urls_ranks_images_first(self) -> None:
        urls = normalize_drop_urls(
            [
                "https://news.example/article.html",
                "https://cdn.example/a.png",
            ]
        )
        # Webpage + image in one drop collapses to the single image (no dual fetch).
        self.assertEqual(urls, ["https://cdn.example/a.png"])

    def test_html_page_download_recovers_primary_image(self) -> None:
        html = FIXTURE
        jpeg = b"\xff\xd8\xff\xe0" + (b"\x00" * 20)

        class _HtmlResp:
            status = 200
            headers = {"Content-Type": "text/html; charset=utf-8"}

            def geturl(self) -> str:
                return "https://news.example/das-kann-die-neue-generation-der-bilder-kis-110091126.html"

            def read(self, _size: int = -1) -> bytes:
                if getattr(self, "_done", False):
                    return b""
                self._done = True
                return html

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        class _ImgResp:
            status = 200
            headers = {"Content-Type": "image/jpeg"}

            def geturl(self) -> str:
                return "https://cdn.example/media/hero-main.jpg"

            def read(self, _size: int = -1) -> bytes:
                if getattr(self, "_done", False):
                    return b""
                self._done = True
                return jpeg

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        responses = iter([_HtmlResp(), _ImgResp()])

        def fake_urlopen(_req, timeout=0):  # noqa: ANN001
            return next(responses)

        with patch("drop_ingest.urlopen", side_effect=fake_urlopen), patch(
            "drop_ingest._assert_safe_http_url", return_value=None
        ):
            name, data = load_drop_image(
                "https://news.example/das-kann-die-neue-generation-der-bilder-kis-110091126.html"
            )
        self.assertTrue(name.endswith(".jpg"), name)
        self.assertEqual(sniff_image_kind(data), "jpeg")

    def test_private_image_candidate_is_blocked(self) -> None:
        html = b"""
        <html><head><meta property="og:image" content="http://127.0.0.1/secret.png"/></head>
        <body></body></html>
        """
        url = extract_primary_image_url(html, "https://evil.example/page.html")
        self.assertEqual(url, "http://127.0.0.1/secret.png")
        with self.assertRaisesRegex(AttachmentValidationError, "Lokale HTTP|privates Netz|nicht erlaubt"):
            load_drop_image(url)

    def test_frontend_prefers_html_img_candidates(self) -> None:
        chat = (ROOT / "assets" / "js" / "chat.js").read_text(encoding="utf-8")
        self.assertIn("looksLikeWebpageUrl", chat)
        self.assertIn("metaImages", chat)
        self.assertIn("htmlImages", chat)
        self.assertIn("og:image", chat)


if __name__ == "__main__":
    unittest.main()
