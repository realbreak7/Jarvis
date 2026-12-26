/* Universal presentation surface: MIME/type dispatch into the 35/65 panel. */

const PRESENTATION_LABELS = {
  search_results: "Recherche",
  image: "Bild",
  pdf: "PDF",
  video: "Video",
  audio: "Audio",
  markdown: "Markdown",
  text: "Text",
  html: "HTML",
  webpage: "Webseite",
  unsupported: "Datei",
  article: "Artikel",
  visualization: "Visualisierung",
};

let presentationZoom = 1;

function _presentationEscape(text) {
  return String(text || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function _setPresentationLabel(payload) {
  const label = byId("presentationLabel");
  if (!label) return;
  const converted = payload.converted_from ? ` (aus .${payload.converted_from})` : "";
  const base = PRESENTATION_LABELS[payload.type] || "Präsentation";
  label.textContent = (payload.title || base) + converted;
}

function _presentationToolbar(actions) {
  const bar = document.createElement("div");
  bar.className = "presentation-toolbar";
  actions.forEach((action) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = action.label;
    button.title = action.title || action.label;
    button.addEventListener("click", action.onClick);
    bar.append(button);
  });
  return bar;
}

function _renderSearchResults(payload, content) {
  const intro = document.createElement("p");
  intro.className = "presentation-intro";
  intro.textContent = payload.query || "Quellen";
  content.append(intro);
  (payload.results || []).forEach((result) => {
    if (!result || !result.href || !result.title) return;
    let href;
    try {
      const url = new URL(result.href);
      if (url.protocol !== "http:" && url.protocol !== "https:") return;
      href = url.href;
    } catch {
      return;
    }
    const link = document.createElement("button");
    link.type = "button";
    link.className = "presentation-result";
    const title = document.createElement("h2");
    title.textContent = result.title;
    const body = document.createElement("p");
    body.textContent = result.body || "";
    const domain = document.createElement("span");
    domain.className = "presentation-domain";
    domain.textContent = result.domain || href;
    link.append(title, body, domain);
    link.addEventListener("click", () => {
      // Revalidate through the Bridge. Search hits are untrusted and may target loopback.
      bridge?.presentUrl?.(href);
    });
    content.append(link);
  });
}

function _renderImage(payload, content) {
  presentationZoom = 1;
  const frame = document.createElement("div");
  frame.className = "presentation-media-frame";
  const img = document.createElement("img");
  img.className = "presentation-image";
  img.alt = payload.title || payload.filename || "Bild";
  img.src = payload.src;
  img.draggable = false;
  img.addEventListener("error", () => {
    frame.replaceChildren();
    const err = document.createElement("p");
    err.className = "presentation-fallback";
    err.textContent = "Bild konnte nicht geladen werden.";
    frame.append(err);
  });
  const applyZoom = () => {
    img.style.transform = `scale(${presentationZoom})`;
  };
  frame.append(img);
  content.append(
    _presentationToolbar([
      {
        label: "−",
        title: "Verkleinern",
        onClick: () => {
          presentationZoom = Math.max(0.25, Math.round((presentationZoom - 0.25) * 100) / 100);
          applyZoom();
        },
      },
      {
        label: "100%",
        title: "Zurücksetzen",
        onClick: () => {
          presentationZoom = 1;
          applyZoom();
        },
      },
      {
        label: "+",
        title: "Vergrößern",
        onClick: () => {
          presentationZoom = Math.min(4, Math.round((presentationZoom + 0.25) * 100) / 100);
          applyZoom();
        },
      },
    ]),
    frame
  );
}

function _renderPdf(payload, content) {
  const frame = document.createElement("div");
  frame.className = "presentation-doc-frame";
  const embed = document.createElement("iframe");
  embed.className = "presentation-pdf";
  embed.title = payload.title || "PDF";
  embed.src = payload.src;
  embed.addEventListener("error", () => {
    frame.replaceChildren();
    _appendFallback(frame, payload, "PDF-Anzeige fehlgeschlagen.");
  });
  frame.append(embed);
  content.append(frame);
}

function _renderVideo(payload, content) {
  const media = document.createElement("video");
  media.className = "presentation-video";
  media.controls = true;
  media.playsInline = true;
  media.preload = "metadata";
  if (payload.mime) {
    const source = document.createElement("source");
    source.src = payload.src;
    source.type = payload.mime;
    media.append(source);
  } else {
    media.src = payload.src;
  }
  media.append(document.createTextNode("Video-Wiedergabe wird von dieser Engine nicht unterstützt."));
  content.append(media);
}

function _renderAudio(payload, content) {
  const wrap = document.createElement("div");
  wrap.className = "presentation-audio-wrap";
  const title = document.createElement("p");
  title.className = "presentation-intro";
  title.textContent = payload.title || payload.filename || "Audio";
  const media = document.createElement("audio");
  media.className = "presentation-audio";
  media.controls = true;
  media.preload = "metadata";
  if (payload.mime) {
    const source = document.createElement("source");
    source.src = payload.src;
    source.type = payload.mime;
    media.append(source);
  } else {
    media.src = payload.src;
  }
  wrap.append(title, media);
  content.append(wrap);
}

function _renderText(payload, content) {
  const pre = document.createElement("pre");
  pre.className = "presentation-text";
  pre.textContent = payload.text || "";
  content.append(pre);
}

function _renderMarkdown(payload, content) {
  const article = document.createElement("article");
  article.className = "presentation-markdown";
  if (typeof markdown === "function") {
    article.innerHTML = markdown(payload.text || "");
  } else {
    article.textContent = payload.text || "";
  }
  content.append(article);
}

function _renderHtml(payload, content) {
  const frame = document.createElement("iframe");
  frame.className = "presentation-frame";
  frame.title = payload.title || "HTML";
  frame.sandbox = "allow-same-origin";
  frame.srcdoc = payload.html || "";
  content.append(frame);
}

function _renderWebpage(payload, content) {
  const url = String(payload.url || "").trim();
  const toolbar = _presentationToolbar([
    {
      label: "Extern",
      title: "Im Systembrowser öffnen",
      onClick: () => bridge?.openExternalUrl?.(url),
    },
  ]);
  const note = document.createElement("p");
  note.className = "presentation-intro";
  note.textContent = url;
  if (!url) {
    content.append(toolbar, note);
    _appendFallback(content, payload, "Keine URL für die Einbettung vorhanden.");
    return;
  }
  const frame = document.createElement("iframe");
  frame.className = "presentation-frame";
  frame.title = payload.title || url;
  // Scripts stay inside the frame. Top navigation stays blocked.
  frame.sandbox = "allow-scripts allow-forms allow-popups";
  // Qt WebEngine / X-Frame-Options often blank the iframe — fallback after error or timeout.
  frame.referrerPolicy = "no-referrer";
  let settled = false;
  const showEmbedFallback = () => {
    if (settled) return;
    settled = true;
    window.clearTimeout(showEmbedFallback._timer);
    frame.remove();
    _appendFallback(
      content,
      { ...payload, title: payload.title || url },
      "Seite lässt sich nicht einbetten. Über „Extern“ im Systembrowser öffnen."
    );
  };
  frame.addEventListener("error", showEmbedFallback);
  // Many blocked frames never fire error; treat a blank load after timeout as failure.
  showEmbedFallback._timer = window.setTimeout(() => {
    try {
      const doc = frame.contentDocument;
      if (!doc || doc.location?.href === "about:blank") {
        showEmbedFallback();
      }
    } catch {
      // Cross-origin access denied usually means the frame loaded something — keep it.
      settled = true;
    }
  }, 3500);
  frame.addEventListener("load", () => {
    try {
      const doc = frame.contentDocument;
      if (doc && doc.location?.href === "about:blank") {
        showEmbedFallback();
        return;
      }
      settled = true;
      window.clearTimeout(showEmbedFallback._timer);
    } catch {
      // Cross-origin: treat as successfully embedded third-party page.
      settled = true;
      window.clearTimeout(showEmbedFallback._timer);
    }
  });
  frame.src = url;
  content.append(toolbar, note, frame);
}

function _appendFallback(parent, payload, message) {
  const box = document.createElement("div");
  box.className = "presentation-fallback";
  const title = document.createElement("p");
  title.className = "presentation-fallback-title";
  title.textContent = payload.title || payload.filename || "Nicht anzeigbar";
  const reason = document.createElement("p");
  reason.textContent = message || payload.reason || "Kein Inline-Viewer für diesen Typ.";
  box.append(title, reason);
  if (payload.mime) {
    const mime = document.createElement("p");
    mime.className = "presentation-domain";
    mime.textContent = payload.mime;
    box.append(mime);
  }
  if (payload.openable && payload.path) {
    const open = document.createElement("button");
    open.type = "button";
    open.className = "presentation-open-btn";
    open.textContent = "Original öffnen";
    open.addEventListener("click", () => bridge?.openLocalPath?.(payload.path));
    box.append(open);
  }
  parent.append(box);
}

function _renderUnsupported(payload, content) {
  _appendFallback(content, payload, payload.reason);
}

function _renderArticle(payload, content) {
  const article = document.createElement("article");
  article.className = "presentation-markdown";
  if (payload.html && typeof payload.html === "string") {
    article.innerHTML = payload.html;
  } else if (payload.text && typeof markdown === "function") {
    article.innerHTML = markdown(payload.text);
  } else {
    article.textContent = payload.text || "";
  }
  content.append(article);
}

function _renderVisualization(payload, content) {
  if (payload.src) {
    _renderImage(payload, content);
    return;
  }
  if (payload.svg) {
    const wrap = document.createElement("div");
    wrap.className = "presentation-svg";
    wrap.innerHTML = payload.svg;
    content.append(wrap);
    return;
  }
  _appendFallback(content, payload, "Keine Visualisierungsdaten vorhanden.");
}

function renderPresentation(payload) {
  if (!payload || typeof payload !== "object" || !payload.type) return;
  if (payload.type === "search_results" && (!Array.isArray(payload.results) || !payload.results.length)) {
    return;
  }
  if (document.body.dataset.view !== "core") view("core");
  const content = byId("presentationContent");
  if (!content) return;
  content.replaceChildren();
  content.dataset.presentationType = payload.type;
  _setPresentationLabel(payload);

  const handlers = {
    search_results: _renderSearchResults,
    image: _renderImage,
    pdf: _renderPdf,
    video: _renderVideo,
    audio: _renderAudio,
    text: _renderText,
    markdown: _renderMarkdown,
    html: _renderHtml,
    webpage: _renderWebpage,
    unsupported: _renderUnsupported,
    article: _renderArticle,
    visualization: _renderVisualization,
  };
  const handler = handlers[payload.type];
  if (!handler) {
    _appendFallback(content, payload, `Unbekannter Präsentationstyp „${_presentationEscape(payload.type)}“.`);
  } else {
    handler(payload, content);
  }
  // Replace current item only — never stack panels/tabs.
  openPresentationSurface();
}
