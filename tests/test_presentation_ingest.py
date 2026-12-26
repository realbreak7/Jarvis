"""Presentation MIME classification and payload builders (no Qt required)."""

from __future__ import annotations

import base64
import tempfile
import unittest
import zipfile
from pathlib import Path

from presentation_ingest import (
    build_file_presentation,
    build_url_presentation,
    libreoffice_bin,
)


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "presentation"


def _png_bytes() -> bytes:
    # 1x1 PNG
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )


def _minimal_docx(path: Path) -> None:
    """Write a tiny valid-enough DOCX (OOXML zip) for conversion/fallback tests."""
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""
    document = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body><w:p><w:r><w:t>Jarvis presentation fixture</w:t></w:r></w:p></w:body>
</w:document>"""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", rels)
        archive.writestr("word/document.xml", document)


def _minimal_xlsx(path: Path) -> None:
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
</Types>"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>"""
    workbook = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets>
</workbook>"""
    wb_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
</Relationships>"""
    sheet = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>42</t></is></c></row></sheetData>
</worksheet>"""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", rels)
        archive.writestr("xl/workbook.xml", workbook)
        archive.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        archive.writestr("xl/worksheets/sheet1.xml", sheet)


def _minimal_pptx(path: Path) -> None:
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slides/slide1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>
</Types>"""
    rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>"""
    presentation = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
 xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst>
</p:presentation>"""
    pres_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide1.xml"/>
</Relationships>"""
    slide = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
 xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
  <p:cSld><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr/>
  </p:spTree></p:cSld>
</p:sld>"""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", rels)
        archive.writestr("ppt/presentation.xml", presentation)
        archive.writestr("ppt/_rels/presentation.xml.rels", pres_rels)
        archive.writestr("ppt/slides/slide1.xml", slide)


class PresentationIngestTests(unittest.TestCase):
    def setUp(self) -> None:
        FIXTURES.mkdir(parents=True, exist_ok=True)
        self.cache = Path(tempfile.mkdtemp(prefix="jarvis-present-test-"))

    def test_image_png(self) -> None:
        path = FIXTURES / "sample.png"
        path.write_bytes(_png_bytes())
        payload = build_file_presentation(path, cache_dir=self.cache)
        self.assertEqual(payload["type"], "image")
        self.assertTrue(str(payload["src"]).startswith("data:image/"))

    def test_pdf(self) -> None:
        path = FIXTURES / "sample.pdf"
        # Minimal PDF
        path.write_bytes(
            b"%PDF-1.1\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF\n"
        )
        payload = build_file_presentation(path, cache_dir=self.cache)
        self.assertEqual(payload["type"], "pdf")
        self.assertIn("application/pdf", payload["src"])

    def test_markdown_and_text(self) -> None:
        md = FIXTURES / "sample.md"
        md.write_text("# Hello\n\nJarvis presentation.\n", encoding="utf-8")
        txt = FIXTURES / "sample.txt"
        txt.write_text("plain text fixture\n", encoding="utf-8")
        self.assertEqual(build_file_presentation(md, cache_dir=self.cache)["type"], "markdown")
        self.assertEqual(build_file_presentation(txt, cache_dir=self.cache)["type"], "text")

    def test_video_and_audio_extensions(self) -> None:
        video = FIXTURES / "sample.mp4"
        audio = FIXTURES / "sample.mp3"
        video.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        audio.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x00")
        self.assertEqual(build_file_presentation(video, cache_dir=self.cache)["type"], "video")
        self.assertEqual(build_file_presentation(audio, cache_dir=self.cache)["type"], "audio")

    def test_office_docx_xlsx_pptx(self) -> None:
        docx = FIXTURES / "sample.docx"
        xlsx = FIXTURES / "sample.xlsx"
        pptx = FIXTURES / "sample.pptx"
        _minimal_docx(docx)
        _minimal_xlsx(xlsx)
        _minimal_pptx(pptx)
        for path in (docx, xlsx, pptx):
            payload = build_file_presentation(path, cache_dir=self.cache)
            if libreoffice_bin():
                self.assertEqual(
                    payload["type"],
                    "pdf",
                    msg=f"{path.suffix}: expected PDF conversion when LibreOffice is present",
                )
                self.assertIn("converted_from", payload)
            else:
                self.assertEqual(payload["type"], "unsupported")
                self.assertTrue(payload.get("openable"))
                self.assertIn("LibreOffice", payload.get("reason", ""))

    def test_website_url(self) -> None:
        # Offline-safe: skip DNS; SSRF resolve is covered in test_url_safety / open_url.
        payload = build_url_presentation("https://example.com/path", title="Example", resolve_dns=False)
        self.assertEqual(payload["type"], "webpage")
        self.assertEqual(payload["url"], "https://example.com/path")
        bad = build_url_presentation("file:///etc/passwd", resolve_dns=False)
        self.assertEqual(bad["type"], "unsupported")
        lan = build_url_presentation("http://127.0.0.1/", resolve_dns=False)
        self.assertEqual(lan["type"], "unsupported")

    def test_unknown_binary_is_unsupported(self) -> None:
        path = FIXTURES / "sample.bin"
        path.write_bytes(b"\x00\x01\x02\x03JARVIS")
        payload = build_file_presentation(path, cache_dir=self.cache)
        self.assertEqual(payload["type"], "unsupported")
        self.assertTrue(payload.get("openable"))


if __name__ == "__main__":
    unittest.main()
