"""Extract a primary article image URL from HTML drop/download payloads."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

from memory_service import AttachmentValidationError

_IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".avif", ".gif", ".bmp", ".heic", ".heif")
_REJECT_SUBSTR = (
    "favicon",
    "logo",
    "avatar",
    "sprite",
    "placeholder",
    "tracking",
    "pixel",
    "1x1",
    "spacer",
    "/ads/",
    "/icons/",
    "doubleclick",
    "googlesyndication",
    "facebook.com/tr",
    "analytics",
    "badge",
    "icon-",
    "-icon",
    "apple-touch-icon",
)


class _ImageCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.og_images: list[str] = []
        self.twitter_images: list[str] = []
        self.link_images: list[str] = []
        self.img_candidates: list[tuple[str, int]] = []  # url, score_bonus

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        mapping = {key.lower(): (value or "") for key, value in attrs}
        if tag.lower() == "meta":
            prop = (mapping.get("property") or mapping.get("name") or "").lower()
            content = mapping.get("content", "").strip()
            if not content:
                return
            if prop in {"og:image", "og:image:url", "og:image:secure_url"}:
                self.og_images.append(content)
            elif prop in {"twitter:image", "twitter:image:src"}:
                self.twitter_images.append(content)
            return
        if tag.lower() == "link":
            rel = mapping.get("rel", "").lower()
            href = mapping.get("href", "").strip()
            if href and ("image_src" in rel or rel == "preload" and "image" in mapping.get("as", "").lower()):
                self.link_images.append(href)
            return
        if tag.lower() != "img":
            return
        sources: list[str] = []
        for key in ("src", "data-src", "data-lazy-src", "data-original", "data-url"):
            if mapping.get(key):
                sources.append(mapping[key].strip())
        for key in ("srcset", "data-srcset"):
            raw = mapping.get(key, "").strip()
            if not raw:
                continue
            # Prefer the last (usually largest) candidate in srcset.
            parts = [part.strip().split()[0] for part in raw.split(",") if part.strip()]
            if parts:
                sources.append(parts[-1])
        bonus = 0
        for dim_key in ("width", "height", "data-width", "data-height"):
            try:
                bonus += min(int(re.sub(r"[^\d]", "", mapping.get(dim_key, "")) or "0"), 4000)
            except ValueError:
                pass
        cls = f"{mapping.get('class', '')} {mapping.get('id', '')}".lower()
        if any(token in cls for token in ("hero", "article", "lead", "stage", "teaser", "main")):
            bonus += 500
        if any(token in cls for token in ("thumb", "icon", "logo", "avatar", "badge")):
            bonus -= 800
        for src in sources:
            if src:
                self.img_candidates.append((src, bonus))


def looks_like_direct_image_url(url: str) -> bool:
    """True when the URL path/query strongly suggests a binary image resource."""
    parsed = urlparse(url.strip())
    path = unquote_path(parsed.path).lower()
    if any(path.endswith(ext) for ext in _IMAGE_EXT):
        return True
    # Common CDN patterns without file extensions.
    hay = f"{path}?{parsed.query}".lower()
    if any(token in hay for token in ("/image/", "/images/", "/img/", "format=jpg", "format=png", "format=webp", "fm=jpg", "fm=png", "fm=webp", "fm=avif")):
        return True
    return False


def looks_like_webpage_url(url: str) -> bool:
    parsed = urlparse(url.strip())
    path = unquote_path(parsed.path).lower()
    if any(path.endswith(ext) for ext in (".html", ".htm", ".php", ".asp", ".aspx")):
        return True
    if looks_like_direct_image_url(url):
        return False
    # Path without extension often an article permalink.
    name = path.rsplit("/", 1)[-1]
    return bool(name) and "." not in name


def unquote_path(path: str) -> str:
    from urllib.parse import unquote

    return unquote(path or "")


def is_rejected_image_url(url: str) -> bool:
    lowered = url.lower()
    if any(token in lowered for token in _REJECT_SUBSTR):
        return True
    if re.search(r"[?&](w|width|h|height)=(1|2|4|8|16)\b", lowered):
        return True
    return False


def extract_primary_image_url(html: bytes | str, base_url: str) -> str:
    """Return one high-confidence article image URL or raise AttachmentValidationError."""
    if isinstance(html, bytes):
        text = html.decode("utf-8", "replace")
    else:
        text = html
    base = (base_url or "").strip()
    collector = _ImageCollector()
    try:
        collector.feed(text)
        collector.close()
    except Exception as error:
        raise AttachmentValidationError(f"HTML des Drops konnte nicht gelesen werden: {error}") from error

    ranked: list[tuple[int, str, str]] = []  # score, absolute_url, source

    def add(raw: str, score: int, source: str) -> None:
        absolute = urljoin(base, raw.strip())
        if not absolute.lower().startswith(("http://", "https://")):
            return
        if is_rejected_image_url(absolute):
            return
        # data: URLs are not fetched by the secure HTTP pipeline.
        if absolute.lower().startswith("data:"):
            return
        ranked.append((score, absolute, source))

    for url in collector.og_images:
        add(url, 1000, "og:image")
    for url in collector.twitter_images:
        add(url, 900, "twitter:image")
    for url in collector.link_images:
        add(url, 850, "link[rel=image_src]")
    for url, bonus in collector.img_candidates:
        score = 400 + bonus
        if looks_like_direct_image_url(urljoin(base, url)):
            score += 80
        add(url, score, "img")

    if not ranked:
        raise AttachmentValidationError(
            "Die Drop-Seite enthält kein geeignetes Artikelbild (og:image / img)."
        )

    ranked.sort(key=lambda item: item[0], reverse=True)
    best_score, best_url, best_source = ranked[0]
    # Clear winner: og/twitter/link meta, or a single dominant img.
    meta_hits = [item for item in ranked if item[2].startswith(("og:", "twitter:", "link["))]
    if meta_hits:
        # Prefer first meta image; ignore competing imgs.
        _score, url, source = meta_hits[0]
        print(f"[jarvis-drop] html_primary source={source} url={url}", flush=True)
        return url

    # No meta tag — require a clear margin over the runner-up.
    contenders = [item for item in ranked if item[0] >= best_score - 50]
    unique_urls = list(dict.fromkeys(item[1] for item in contenders))
    if len(unique_urls) > 1:
        preview = ", ".join(unique_urls[:3])
        raise AttachmentValidationError(
            "Mehrere mögliche Bilder in der Drop-Seite — bitte das Bild selbst ziehen. "
            f"Kandidaten: {preview}"
        )
    print(f"[jarvis-drop] html_primary source={best_source} score={best_score} url={best_url}", flush=True)
    return best_url


def prioritize_drop_urls(urls: list[str]) -> list[str]:
    """Order http(s) candidates: direct images first, webpages last."""
    images: list[str] = []
    other: list[str] = []
    pages: list[str] = []
    seen: set[str] = set()
    for url in urls:
        text = (url or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        if not text.lower().startswith(("http://", "https://")):
            other.append(text)
            continue
        if looks_like_direct_image_url(text):
            images.append(text)
        elif looks_like_webpage_url(text):
            pages.append(text)
        else:
            other.append(text)
    return images + other + pages


def collapse_webpage_drop_urls(urls: list[str]) -> list[str]:
    """One article/webpage drop must yield one fetch candidate.

    Browsers often supply both the page URL (uri-list) and image URLs parsed from
    the drag HTML (og:image / img). Fetching both recovers the same primary image
    twice. When any webpage URL is present, keep a single best image URL if one
    exists, otherwise a single page URL for backend HTML recovery. Multi-image
    drops without a webpage URL are left intact.
    """
    ordered = prioritize_drop_urls(urls)
    images = [url for url in ordered if looks_like_direct_image_url(url)]
    pages = [url for url in ordered if looks_like_webpage_url(url)]
    other = [
        url
        for url in ordered
        if url not in images and url not in pages
    ]
    if not pages:
        return (images + other)[:8]
    if images:
        return (images[:1] + other)[:8]
    return (pages[:1] + other)[:8]
