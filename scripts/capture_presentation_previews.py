#!/usr/bin/env python3
"""Build presentation preview pages and capture screenshots (Firefox/Chromium).

Does not claim Qt WebEngine success — that requires a user-session Jarvis launch.
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/tmp/jarvis-presentation")
ASSETS = ROOT / "assets"

import sys

sys.path.insert(0, str(ROOT))
from presentation_ingest import build_file_presentation, build_url_presentation, libreoffice_bin  # noqa: E402


def _png() -> bytes:
    # Valid 1×1 PNG (also used by unit tests).
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )


def _pdf() -> bytes:
    return b"""%PDF-1.4
1 0 obj<< /Type /Catalog /Pages 2 0 R >>endobj
2 0 obj<< /Type /Pages /Kids [3 0 R] /Count 1 >>endobj
3 0 obj<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R /Resources<< /Font<< /F1 5 0 R >> >> >>endobj
4 0 obj<< /Length 55 >>stream
BT /F1 18 Tf 40 120 Td (Jarvis PDF fixture) Tj ET
endstream
endobj
5 0 obj<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>endobj
xref
0 6
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000266 00000 n 
0000000373 00000 n 
trailer<< /Size 6 /Root 1 0 R >>
startxref
444
%%EOF
"""


def _docx(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "[Content_Types].xml",
            """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>""",
        )
        archive.writestr(
            "_rels/.rels",
            """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>""",
        )
        archive.writestr(
            "word/document.xml",
            """<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:body><w:p><w:r><w:t>Jarvis DOCX fixture</w:t></w:r></w:p></w:body>
</w:document>""",
        )


def build_page(payload: dict, name: str, *, force_sidebar: bool = False) -> Path:
    css = (ASSETS / "app.css").read_text(encoding="utf-8")
    js = (ASSETS / "js" / "presentation.js").read_text(encoding="utf-8")
    layout = "docked" if payload else "centered"
    presentation = "open" if payload else "closed"
    sidebar_style = ' style="transform: translateX(0)"' if force_sidebar else ""
    force_css = "#sideMenu{transform:translateX(0)!important}" if force_sidebar else ""
    body = f"""<!doctype html>
<html lang="de"><head><meta charset="utf-8">
<title>{name}</title>
<style>{css}
html,body{{width:1280px;height:800px;overflow:hidden}}
{force_css}
</style></head>
<body data-view="core" data-state="idle" data-boot="0">
<div id="menuZone"></div>
<aside id="sideMenu" aria-label="Navigation"{sidebar_style}>
<nav class="menu-nav">
<button type="button" class="nav-item is-active"><span class="nav-icon"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="7"/></svg></span><span class="nav-label">Core</span></button>
<button type="button" class="nav-item"><span class="nav-icon"></span><span class="nav-label">Chat</span></button>
<button type="button" class="nav-item"><span class="nav-icon"></span><span class="nav-label">Gedächtnis</span></button>
</nav>
</aside>
<main id="coreView" class="view active" data-layout="{layout}" data-presentation="{presentation}">
<button id="coreControl" type="button">
<div id="coreStage">
<div id="coreCanvas"></div>
<div class="core-identity">
<div class="core-wordmark" style="opacity:1">JARVIS</div>
<div class="core-status">Bereit</div>
</div>
</div>
</button>
<aside id="presentationPanel" aria-hidden="{str(not bool(payload)).lower()}">
<header class="presentation-header"><span id="presentationLabel">Präsentation</span>
<button id="presentationClose" type="button">×</button></header>
<section id="presentationContent"></section>
</aside>
</main>
<script>
window.bridge={{setPresentationOpen(){{}},openLocalPath(){{}},openExternalUrl(){{}}}};
function byId(id){{return document.getElementById(id)}}
let presentationOpen=true;
function view(){{}}
function openPresentationSurface(){{presentationOpen=true;byId("coreView").dataset.presentation="open";byId("coreView").dataset.layout="docked"}}
function closePresentation(){{presentationOpen=false}}
function markdown(raw){{return String(raw||"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/\\n/g,"<br>")}}
{js}
const PAYLOAD = {json.dumps(payload, ensure_ascii=False)};
if (PAYLOAD && PAYLOAD.type) renderPresentation(PAYLOAD);
</script>
</body></html>"""
    path = OUT / f"{name}.html"
    path.write_text(body, encoding="utf-8")
    return path


def screenshot(html: Path, png: Path) -> bool:
    firefox = shutil.which("firefox") or shutil.which("firefox-bin")
    chromium = shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("chromium-browser")
    url = html.as_uri()
    if firefox:
        profile = Path(tempfile.mkdtemp(prefix="jarvis-ff-"))
        cmd = [
            firefox,
            "-headless",
            "-profile",
            str(profile),
            "-screenshot",
            str(png),
            url,
        ]
        try:
            completed = subprocess.run(cmd, capture_output=True, text=True, timeout=45, check=False)
            if png.is_file() and png.stat().st_size > 1000:
                return True
            print(f"[firefox] fail {html.name}: {completed.stderr[-400:]}", flush=True)
        except Exception as error:
            print(f"[firefox] error: {error}", flush=True)
    if chromium:
        cmd = [
            chromium,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--screenshot={png}",
            "--window-size=1280,800",
            url,
        ]
        try:
            completed = subprocess.run(cmd, capture_output=True, text=True, timeout=45, check=False)
            if png.is_file() and png.stat().st_size > 1000:
                return True
            print(f"[chromium] fail {html.name}: {completed.stderr[-400:]}", flush=True)
        except Exception as error:
            print(f"[chromium] error: {error}", flush=True)
    return False


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fixtures = OUT / "fixtures"
    fixtures.mkdir(exist_ok=True)
    cache = OUT / "cache"
    cache.mkdir(exist_ok=True)

    png_path = fixtures / "sample.png"
    # Prefer a larger visible PNG when zlib packing is available (same helper as ad-hoc probe).
    try:
        import struct
        import zlib

        def _chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        w, h = 360, 220
        row = b"\x00" + bytes([12, 80, 96]) * w
        ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
        png_path.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(row * h, 9))
            + _chunk(b"IEND", b"")
        )
    except Exception:
        png_path.write_bytes(_png())
    pdf_path = fixtures / "sample.pdf"
    pdf_path.write_bytes(_pdf())
    md_path = fixtures / "sample.md"
    md_path.write_text("# Jarvis\n\nMarkdown presentation fixture.\n", encoding="utf-8")
    txt_path = fixtures / "sample.txt"
    txt_path.write_text("Plain text presentation fixture.\n", encoding="utf-8")
    mp3_path = fixtures / "sample.mp3"
    mp3_path.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x00")
    mp4_path = fixtures / "sample.mp4"
    mp4_path.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
    docx_path = fixtures / "sample.docx"
    _docx(docx_path)

    cases = {
        "core-wordmark": None,  # special: fullscreen core + sidebar
        "image": build_file_presentation(png_path, cache_dir=cache),
        "pdf": build_file_presentation(pdf_path, cache_dir=cache),
        "markdown": build_file_presentation(md_path, cache_dir=cache),
        "text": build_file_presentation(txt_path, cache_dir=cache),
        "audio": build_file_presentation(mp3_path, cache_dir=cache),
        "video": build_file_presentation(mp4_path, cache_dir=cache),
        "docx": build_file_presentation(docx_path, cache_dir=cache),
        "website": build_url_presentation("https://example.com/", title="example.com"),
        "search": {
            "type": "search_results",
            "query": "Jarvis presentation",
            "results": [
                {
                    "title": "Example Domain",
                    "href": "https://example.com/",
                    "body": "Example search hit body.",
                    "domain": "example.com",
                }
            ],
        },
    }

    report = {
        "libreoffice": libreoffice_bin() or None,
        "shots": {},
        "payload_types": {},
    }

    # Core + sidebar shot (no presentation payload)
    core_html = build_page(
        {
            "type": "article",
            "title": "Core",
            "text": " ",
        },
        "tmp-core",
        force_sidebar=True,
    )
    # Rebuild a centered core page without presentation for wordmark/sidebar shots.
    css = (ASSETS / "app.css").read_text(encoding="utf-8")
    core_page = OUT / "core-sidebar.html"
    core_page.write_text(
        f"""<!doctype html><html><head><meta charset="utf-8"><style>{css}
html,body{{width:1280px;height:800px;overflow:hidden}}
#sideMenu{{transform:translateX(0)!important}}</style></head>
<body data-view="core" data-state="idle" data-boot="0">
<div id="menuZone"></div>
<aside id="sideMenu"><nav class="menu-nav">
<button class="nav-item is-active" type="button"><span class="nav-icon"></span><span class="nav-label">Core</span></button>
<button class="nav-item" type="button"><span class="nav-icon"></span><span class="nav-label">Chat</span></button>
<button class="nav-item" type="button"><span class="nav-icon"></span><span class="nav-label">Gedächtnis</span></button>
</nav></aside>
<main id="coreView" class="view active" data-layout="centered" data-presentation="closed">
<button id="coreControl" type="button"><div id="coreStage">
<div class="core-identity"><div class="core-wordmark" style="opacity:1">JARVIS</div>
<div class="core-status">Bereit</div></div>
</div></button>
</main></body></html>""",
        encoding="utf-8",
    )
    shot = OUT / "core-sidebar.png"
    report["shots"]["core-sidebar"] = screenshot(core_page, shot)

    for name, payload in cases.items():
        if name == "core-wordmark":
            continue
        html = build_page(payload, name)
        report["payload_types"][name] = payload.get("type")
        shot = OUT / f"{name}.png"
        report["shots"][name] = screenshot(html, shot)
        print(f"{name}: type={payload.get('type')} shot={report['shots'][name]}", flush=True)

    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
