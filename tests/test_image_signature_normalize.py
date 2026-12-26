"""Magic-byte filename normalization and drop duplicate identity."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from drop_ingest import load_drop_image
from memory_service import (
    AttachmentValidationError,
    normalize_image_filename,
    validate_image_attachment,
)


def png(marker: bytes = b"") -> bytes:
    return b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (b"\x00" * 13) + marker


def jpeg(marker: bytes = b"") -> bytes:
    return b"\xff\xd8\xff\xe0" + (b"\x00" * 20) + marker


def webp(marker: bytes = b"") -> bytes:
    return b"RIFF\x10\x00\x00\x00WEBPVP8 " + (b"\x00" * 12) + marker


class SignatureNormalizeTests(unittest.TestCase):
    def test_misnamed_supported_images_are_normalized(self) -> None:
        cases = [
            ("shot.png", jpeg(b"1"), ".jpg", "image/jpeg"),
            ("shot.jpg", png(b"2"), ".png", "image/png"),
            ("shot.jpg", webp(b"3"), ".webp", "image/webp"),
            ("ok.png", png(b"4"), ".png", "image/png"),
            ("ok.JPG", jpeg(b"5"), ".jpg", "image/jpeg"),
            ("Photo(603).JPG.webp", webp(b"6"), ".webp", "image/webp"),
            ("drop.png", jpeg(b"7"), ".jpg", "image/jpeg"),
        ]
        for name, data, suffix, mime in cases:
            display, detected, got_suffix = validate_image_attachment(name, data)
            self.assertEqual(detected, mime, name)
            self.assertEqual(got_suffix, suffix, name)
            self.assertTrue(display.endswith(suffix), display)

    def test_invalid_and_unsupported_rejected(self) -> None:
        with self.assertRaises(AttachmentValidationError):
            validate_image_attachment("x.png", b"not-an-image")
        with self.assertRaises(AttachmentValidationError):
            validate_image_attachment("x.gif", b"GIF89a" + b"\x00" * 20)

    def test_compound_extension_stem(self) -> None:
        name, suffix = normalize_image_filename("Photo(603).JPG.webp", "image/webp")
        self.assertEqual(name, "Photo(603).webp")
        self.assertEqual(suffix, ".webp")

    def test_browser_url_drop_with_misleading_filename(self) -> None:
        payload = jpeg(b"browser")

        class _Resp:
            status = 200
            headers: dict[str, str] = {}

            def geturl(self) -> str:
                return "https://cdn.example/assets/drop.png"

            def read(self, _size: int = -1) -> bytes:
                if getattr(self, "_done", False):
                    return b""
                self._done = True
                return payload

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        with patch("drop_ingest.urlopen", return_value=_Resp()), patch(
            "drop_ingest._assert_safe_http_url", return_value=None
        ):
            name, data = load_drop_image("https://cdn.example/assets/drop.png")
        self.assertEqual(data, payload)
        self.assertTrue(name.endswith(".jpg"), name)

    def test_dolphin_local_file_compound_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "Photo(603).JPG.webp"
            path.write_bytes(webp(b"d"))
            with patch("drop_ingest._path_is_allowed", return_value=True):
                name, data = load_drop_image(path.as_uri())
            self.assertEqual(name, "Photo(603).webp")
            self.assertTrue(data.startswith(b"RIFF"))

    def test_same_bytes_same_hash_different_names_distinct_files_differ(self) -> None:
        a = png(b"same")
        b = png(b"same")
        c = png(b"other")
        self.assertEqual(hashlib.sha256(a).hexdigest(), hashlib.sha256(b).hexdigest())
        self.assertNotEqual(hashlib.sha256(a).hexdigest(), hashlib.sha256(c).hexdigest())
        # Different filenames, same bytes → same content identity after normalize.
        name_a, _, _ = validate_image_attachment("one.png", a)
        name_b, _, _ = validate_image_attachment("two.jpg", b)  # misnamed png
        self.assertTrue(name_a.endswith(".png"))
        self.assertTrue(name_b.endswith(".png"))


class FrontendDropContractTests(unittest.TestCase):
    def test_drop_handler_stops_propagation_and_hashes_content(self) -> None:
        root = Path(__file__).resolve().parents[1]
        chat = (root / "assets" / "js" / "chat.js").read_text(encoding="utf-8")
        self.assertIn("event.stopPropagation()", chat)
        self.assertIn("sha256HexFromDataUrl", chat)
        self.assertIn("sha256:", chat)
        self.assertIn("remoteUrls", chat)
        self.assertIn("quietDuplicate", chat)
        # Only one drop listener root — nested highlight targets must not all bind drop.
        self.assertIn('dropRoot.addEventListener("drop", handleComposerDrop)', chat)
        self.assertNotIn("dropTargets.forEach", chat)


if __name__ == "__main__":
    unittest.main()
