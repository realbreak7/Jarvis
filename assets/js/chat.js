/* Chat composer, streaming messages, attachments, reasoning, search toggle. */

function appendMessage(kind, text = "", images = [], attachmentNotice = "") {
  const article = document.createElement("article");
  article.className = `message ${kind}`;
  if (kind === "assistant" && !text) article.classList.add("is-streaming");
  const meta = document.createElement("div");
  meta.className = "message-meta";
  meta.textContent = kind === "user" ? "Du" : "Jarvis";
  const body = document.createElement("div");
  body.className = "message-body";
  article.append(meta, body);
  if (images.length) {
    const previews = document.createElement("div");
    previews.className = "message-images";
    images.forEach((image) => {
      if (!image.data) return;
      const preview = document.createElement("img");
      preview.src = image.data;
      preview.alt = image.name || "Bildanhang";
      previews.append(preview);
    });
    article.append(previews);
  }
  if (attachmentNotice) {
    const notice = document.createElement("p");
    notice.className = "attachment-note";
    notice.textContent = attachmentNotice;
    article.append(notice);
  }
  byId("conversation").append(article);
  const entry = { article, body, raw: text };
  renderMessage(entry);
  scrollConversation();
  return entry;
}

function renderMessage(entry) {
  entry.body.innerHTML = markdown(entry.raw);
}

function scrollConversation() {
  const conversation = byId("conversation");
  conversation.scrollTop = conversation.scrollHeight;
}

function resizeInput() {
  const input = byId("chatInput");
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 190)}px`;
}

function setChatBusy(busy) {
  const button = byId("chatSend");
  button.classList.toggle("cancel", busy);
  button.title = busy ? "Antwort abbrechen" : "Senden";
  button.setAttribute("aria-label", button.title);
  setChatStatus(busy ? "Denkt nach…" : "");
  if (typeof syncStopButtons === "function") syncStopButtons();
}

function setChatStatus(text) {
  const bar = byId("chatStatusBar");
  const label = byId("chatStatusText");
  if (!bar || !label) return;
  const value = String(text || "").trim();
  label.textContent = value;
  bar.hidden = !value;
}

function closeReasoningMenu() {
  byId("reasoningMenu").hidden = true;
  byId("reasoningToggle").setAttribute("aria-expanded", "false");
}

function syncSearchUi(enabled) {
  searchEnabled = Boolean(enabled);
  const chip = byId("searchToggle");
  if (chip) {
    chip.setAttribute("aria-pressed", String(searchEnabled));
    chip.classList.toggle("is-on", searchEnabled);
  }
}

function setSearchEnabled(enabled) {
  if (!bridge) return;
  bridge.setSearchEnabled(Boolean(enabled));
}

function sendChat() {
  const input = byId("chatInput");
  const text = input.value.trim();
  if (!bridge) return;
  if (activeStream?.input_mode === "chat") {
    bridge.cancelStream();
    return;
  }
  if (!text && !attachments.length) return;
  if (attachmentReads) {
    toast("Bilder werden noch vorbereitet.");
    return;
  }
  if (attachments.length) {
    attachmentSubmissionPending = true;
    bridge.submitChatWithImages(text, reasoningLevel, JSON.stringify(attachments));
    input.value = "";
    resizeInput();
    return;
  }
  input.value = "";
  resizeInput();
  bridge.submitChat(text, reasoningLevel);
}

function attachmentRoom() {
  return Math.max(0, 8 - attachments.length - attachmentReads);
}

function totalAttachmentBytes() {
  return attachments.reduce((sum, item) => sum + (item.size || 0), 0);
}

function hasFingerprint(fingerprint) {
  return (
    attachments.some((entry) => entry.fingerprint === fingerprint) ||
    pendingAttachmentFingerprints.has(fingerprint)
  );
}

function isLikelyImageFile(file) {
  if (!file) return false;
  // Include AVIF/HEIC — Bridge converts them to PNG on submit/ingest.
  if (/image\/(png|jpeg|webp|avif|heic|heif|gif|bmp)/i.test(file.type || "")) return true;
  // Dolphin/browser may omit type or use compound names like Photo.JPG.webp.
  return /\.(png|jpe?g|webp|avif|heic|heif|gif|bmp)(?:\.(png|jpe?g|webp))?$/i.test(file.name || "");
}

async function sha256HexFromDataUrl(dataUrl) {
  const base64 = String(dataUrl || "").split(",", 2)[1] || "";
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  if (window.crypto?.subtle) {
    const digest = await window.crypto.subtle.digest("SHA-256", bytes);
    return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
  }
  // Fallback fingerprint when SubtleCrypto is unavailable (should be rare in Qt WebEngine).
  let mix = bytes.length;
  for (let i = 0; i < bytes.length; i += 17) mix = (mix * 33 + bytes[i]) >>> 0;
  return `fallback:${mix}:${bytes.length}`;
}

function pushAttachment(item, { quietDuplicate = true } = {}) {
  if (!item || !item.data) return false;
  if (attachments.length + attachmentReads >= 8) {
    toast("Maximal acht Bilder pro Nachricht.");
    return false;
  }
  const size = item.size || 0;
  if (size > 12 * 1024 * 1024) {
    toast(`${item.name || "Bild"}: maximal 12 MB.`);
    return false;
  }
  if (totalAttachmentBytes() + size > 36 * 1024 * 1024) {
    toast("Bilder zusammen maximal 36 MB.");
    return false;
  }
  const fingerprint = item.fingerprint;
  if (!fingerprint) return false;
  // Atomic reservation: claim the hash before mutating so concurrent ingest paths
  // (Bridge batch + FileReader) cannot both append the same bytes.
  if (hasFingerprint(fingerprint)) {
    if (!quietDuplicate) toast(`${item.name || "Bild"}: bereits angehängt.`);
    return false;
  }
  pendingAttachmentFingerprints.add(fingerprint);
  attachments.push({
    name: item.name || "bild.png",
    data: item.data,
    fingerprint,
    size,
  });
  pendingAttachmentFingerprints.delete(fingerprint);
  renderAttachments();
  return true;
}

function addFiles(files) {
  [...files].forEach((file) => {
    if (!file) return;
    if (!isLikelyImageFile(file)) {
      toast(`${file.name || "Datei"}: nur PNG, JPG oder WEBP.`);
      return;
    }
    if (file.size > 12 * 1024 * 1024) {
      toast(`${file.name}: maximal 12 MB.`);
      return;
    }
    if (attachments.length + attachmentReads >= 8) {
      toast("Maximal acht Bilder pro Nachricht.");
      return;
    }
    if (totalAttachmentBytes() + file.size > 36 * 1024 * 1024) {
      toast("Bilder zusammen maximal 36 MB.");
      return;
    }
    // Temporary pending key (not content hash yet). Content hash is applied after read.
    const pendingKey = `pending:${file.name}:${file.size}:${file.lastModified}:${file.type || ""}`;
    if (pendingAttachmentFingerprints.has(pendingKey)) return;
    pendingAttachmentFingerprints.add(pendingKey);
    attachmentReads += 1;
    renderAttachments();
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const dataUrl = reader.result;
        const digest = await sha256HexFromDataUrl(dataUrl);
        const fingerprint = `sha256:${digest}`;
        pendingAttachmentFingerprints.delete(pendingKey);
        attachmentReads -= 1;
        if (hasFingerprint(fingerprint)) {
          renderAttachments();
          return; // same bytes already attached — quiet
        }
        pendingAttachmentFingerprints.add(fingerprint);
        attachments.push({
          name: file.name,
          data: dataUrl,
          fingerprint,
          size: file.size,
        });
        pendingAttachmentFingerprints.delete(fingerprint);
        renderAttachments();
      } catch (error) {
        pendingAttachmentFingerprints.delete(pendingKey);
        attachmentReads -= 1;
        renderAttachments();
        toast(`${file.name}: konnte nicht gelesen werden.`);
      }
    };
    reader.onerror = () => {
      pendingAttachmentFingerprints.delete(pendingKey);
      attachmentReads -= 1;
      renderAttachments();
      toast(`${file.name}: konnte nicht gelesen werden.`);
    };
    reader.readAsDataURL(file);
  });
}

function looksLikeImageUrl(url) {
  const value = String(url || "").trim();
  if (!value) return false;
  if (/^(blob:|data:image\/)/i.test(value)) return true;
  if (/\.(png|jpe?g|webp|avif|gif|bmp|heic|heif)(\?|#|$)/i.test(value)) return true;
  return /([?&](format|fm)=(jpe?g|png|webp|avif)|\/(?:image|images|img)\/)/i.test(value);
}

/** Local non-image types that Bridge presentLocalPath can classify (matches presentation_ingest). */
const PRESENTATION_DROP_RE =
  /\.(pdf|docx?|xlsx?|pptx?|od[tsp]|md|markdown|txt|log|csv|json|xml|html?|mp4|webm|mov|mp3|wav|flac|ogg)(\?|#|$)/i;

function isPresentationDropRef(nameOrUrl) {
  return PRESENTATION_DROP_RE.test(String(nameOrUrl || ""));
}

function fileUrlToLocalPath(url) {
  const raw = String(url || "").trim();
  if (!raw) return "";
  // Already a filesystem path (Qt file.path / Dolphin sometimes).
  if (!/^file:/i.test(raw) && raw.startsWith("/")) return raw;
  try {
    const parsed = new URL(raw);
    if (parsed.protocol !== "file:") return "";
    let path = decodeURIComponent(parsed.pathname || "");
    // Chromium on Windows uses /C:/...; Linux paths stay /home/...
    if (/^\/[A-Za-z]:\//.test(path)) path = path.slice(1);
    return path;
  } catch {
    // Percent-encoded path without a parseable URL — last-resort decode.
    try {
      if (raw.toLowerCase().startsWith("file:")) {
        const stripped = raw.replace(/^file:\/\//i, "").replace(/^file:/i, "");
        return decodeURIComponent(stripped.startsWith("/") ? stripped : `/${stripped}`);
      }
    } catch {
      /* ignore */
    }
    return "";
  }
}

function presentDroppedLocalPath(path) {
  const target = String(path || "").trim();
  if (!target || typeof bridge?.presentLocalPath !== "function") return false;
  bridge.presentLocalPath(target);
  return true;
}

function looksLikeWebpageUrl(url) {
  const value = String(url || "").trim();
  if (!/^https?:/i.test(value) || looksLikeImageUrl(value)) return false;
  try {
    const path = new URL(value).pathname.toLowerCase();
    if (/\.(html?|php|asp|aspx)(\?|#|$)/i.test(path)) return true;
    const leaf = path.split("/").filter(Boolean).pop() || "";
    return leaf.length > 0 && !leaf.includes(".");
  } catch (error) {
    return false;
  }
}

function extractDropUrls(dataTransfer) {
  const metaImages = [];
  const htmlImages = [];
  const fromDownload = [];
  const fromUri = [];
  const fromPlain = [];
  const pushInto = (bucket, value) => {
    const text = String(value || "").trim();
    if (!text) return;
    text.split(/\r?\n/).forEach((line) => {
      const cleaned = line.trim();
      if (!cleaned || cleaned.startsWith("#")) return;
      // Accept plain URLs or Chrome DownloadURL ("mime:filename:https://...").
      const match = cleaned.match(/(https?:\/\/\S+|file:\/\/\S+|blob:\S+|data:image\/[^\s"']+)/i);
      if (match) bucket.push(match[1].replace(/[>\]]+$/, ""));
    });
  };
  const types = dataTransfer?.types ? [...dataTransfer.types] : [];
  if (types.includes("text/html")) {
    const html = dataTransfer.getData("text/html") || "";
    for (const match of html.matchAll(
      /<meta[^>]+(?:property|name)=["'](?:og:image|og:image:url|twitter:image)["'][^>]+content=["']([^"']+)["']/gi
    )) {
      pushInto(metaImages, match[1]);
    }
    for (const match of html.matchAll(
      /<meta[^>]+content=["']([^"']+)["'][^>]+(?:property|name)=["'](?:og:image|og:image:url|twitter:image)["']/gi
    )) {
      pushInto(metaImages, match[1]);
    }
    for (const match of html.matchAll(/<img[^>]+(?:src|data-src|data-lazy-src)=["']([^"']+)["']/gi)) {
      pushInto(htmlImages, match[1]);
    }
    for (const match of html.matchAll(/(?:srcset|data-srcset)=["']([^"']+)["']/gi)) {
      const candidates = match[1].split(",").map((part) => part.trim().split(/\s+/)[0]).filter(Boolean);
      if (candidates.length) pushInto(htmlImages, candidates[candidates.length - 1]);
    }
  }
  if (types.includes("DownloadURL")) pushInto(fromDownload, dataTransfer.getData("DownloadURL"));
  if (types.includes("text/uri-list")) pushInto(fromUri, dataTransfer.getData("text/uri-list"));
  if (types.includes("text/plain")) pushInto(fromPlain, dataTransfer.getData("text/plain"));

  const unique = (list) => [...new Set(list.filter(Boolean))];
  const pages = unique([...fromUri, ...fromPlain, ...fromDownload]).filter((url) => looksLikeWebpageUrl(url));
  const meta = unique(metaImages).filter((url) => looksLikeImageUrl(url) || /^https?:\/\//i.test(url));
  const images = unique(htmlImages).filter((url) => looksLikeImageUrl(url));
  const otherRemote = unique([...fromDownload, ...fromUri, ...fromPlain]).filter(
    (url) => /^https?:\/\//i.test(url) && !pages.includes(url) && !images.includes(url) && !meta.includes(url)
  );

  // Webpage drop: one extraction path only — never send og/img AND the page URL together
  // (backend HTML recovery would attach the same primary image twice).
  if (pages.length) {
    if (meta.length) return meta.slice(0, 1);
    return pages.slice(0, 1);
  }
  // Explicit image / multi-image drop (no article page URL).
  return [...meta, ...images, ...otherRemote].slice(0, Math.max(attachmentRoom(), 8));
}

function newDropId() {
  return `drop-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

function requestDropImages(urls, dropId) {
  const id = dropId || newDropId();
  console.info(`[jarvis-drop] request drop_id=${id} urls=${JSON.stringify(urls)}`);
  bridge.fetchDropImages(JSON.stringify({ drop_id: id, urls }));
  return id;
}

function collectDropDiagnostics(dataTransfer, files, urls) {
  const types = dataTransfer?.types ? [...dataTransfer.types] : [];
  const items = [];
  if (dataTransfer?.items) {
    for (let i = 0; i < dataTransfer.items.length; i += 1) {
      const item = dataTransfer.items[i];
      items.push({ kind: item.kind, type: item.type });
    }
  }
  return {
    types,
    items,
    fileCount: files.length,
    files: files.map((file) => ({
      name: file.name,
      type: file.type,
      size: file.size,
      lastModified: file.lastModified,
    })),
    urls: urls.map((url) => (url.startsWith("data:") ? `${url.slice(0, 48)}…` : url.slice(0, 300))),
    uriList: types.includes("text/uri-list") ? String(dataTransfer.getData("text/uri-list") || "").slice(0, 500) : "",
    htmlSnippet: types.includes("text/html") ? String(dataTransfer.getData("text/html") || "").slice(0, 400) : "",
    downloadURL: types.includes("DownloadURL") ? String(dataTransfer.getData("DownloadURL") || "").slice(0, 300) : "",
  };
}

function setDropActive(active) {
  const box = byId("promptBox");
  const view = byId("chatView");
  if (box) box.classList.toggle("is-drop-target", Boolean(active));
  if (view) view.classList.toggle("is-drop-target", Boolean(active));
}

async function ingestBrowserDataUrl(dataUrl, nameHint) {
  if (!dataUrl || !dataUrl.startsWith("data:")) return false;
  const digest = await sha256HexFromDataUrl(dataUrl);
  const fingerprint = `sha256:${digest}`;
  if (hasFingerprint(fingerprint)) return false;
  // Rough size from base64 payload.
  const base64 = dataUrl.split(",", 2)[1] || "";
  const size = Math.floor((base64.length * 3) / 4);
  return pushAttachment({
    name: nameHint || "browser.png",
    data: dataUrl,
    fingerprint,
    size,
  });
}

async function resolveBlobOrDataUrls(urls) {
  let handled = 0;
  for (const url of urls) {
    if (url.startsWith("data:")) {
      if (await ingestBrowserDataUrl(url, "browser-data.png")) handled += 1;
      continue;
    }
    if (!url.startsWith("blob:")) continue;
    try {
      const response = await fetch(url);
      const blob = await response.blob();
      const dataUrl = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(reader.error || new Error("blob read failed"));
        reader.readAsDataURL(blob);
      });
      const name = (blob.type || "").includes("jpeg")
        ? "browser.jpg"
        : (blob.type || "").includes("webp")
          ? "browser.webp"
          : (blob.type || "").includes("avif")
            ? "browser.avif"
            : "browser.png";
      if (await ingestBrowserDataUrl(dataUrl, name)) handled += 1;
    } catch (error) {
      toast("Browser-Blob konnte nicht gelesen werden.");
    }
  }
  return handled;
}

function handleComposerDrop(event) {
  event.preventDefault();
  event.stopPropagation();
  setDropActive(false);
  if (!bridge) return;
  const dropId = newDropId();
  const files = [...(event.dataTransfer?.files || [])].filter(Boolean);
  const urls = extractDropUrls(event.dataTransfer);
  const diagnostics = collectDropDiagnostics(event.dataTransfer, files, urls);
  diagnostics.drop_id = dropId;
  if (typeof bridge.reportDropDiagnostics === "function") {
    bridge.reportDropDiagnostics(JSON.stringify(diagnostics));
  }
  console.info(`[jarvis-drop] handle drop_id=${dropId} urls=${JSON.stringify(urls)} files=${files.length}`);
  const remoteUrls = urls.filter((url) => /^https?:\/\//i.test(url));
  const localUrls = urls.filter((url) => /^file:\/\//i.test(url));
  const browserLocalUrls = urls.filter((url) => /^(blob:|data:)/i.test(url));

  // Prefer original http(s) image URL over a browser File with a wrong name/MIME.
  if (remoteUrls.length) {
    attachmentReads += 1;
    renderAttachments();
    requestDropImages(remoteUrls, dropId);
    return;
  }
  if (browserLocalUrls.length) {
    attachmentReads += 1;
    renderAttachments();
    resolveBlobOrDataUrls(browserLocalUrls).then((count) => {
      attachmentReads = Math.max(0, attachmentReads - 1);
      renderAttachments();
      if (!count && files.length) addFiles(files);
      else if (!count) toast("Kein unterstütztes Bild im Browser-Drop.");
    });
    return;
  }
  if (files.length) {
    const imageFiles = [];
    let presented = false;
    files.forEach((file) => {
      // Qt WebEngine may expose a real path; Chromium blob-only drops cannot present.
      const localPath = String(file.path || "").trim();
      if (localPath && isPresentationDropRef(localPath) && !isLikelyImageFile(file)) {
        if (presentDroppedLocalPath(localPath)) presented = true;
        return;
      }
      if (isLikelyImageFile(file)) {
        imageFiles.push(file);
        return;
      }
      if (isPresentationDropRef(file.name)) {
        toast(`${file.name}: für Präsentation als Datei aus dem Dateimanager droppen (file://).`);
        return;
      }
      toast(`${file.name || "Datei"}: nur PNG, JPG oder WEBP — oder PDF/Office für die Präsentation.`);
    });
    if (imageFiles.length) addFiles(imageFiles);
    if (presented || imageFiles.length) return;
    return;
  }
  if (localUrls.length) {
    const presentUrls = localUrls.filter((url) => isPresentationDropRef(url) && !looksLikeImageUrl(url));
    const imageUrls = localUrls.filter((url) => !presentUrls.includes(url));
    if (presentUrls.length) {
      const path = fileUrlToLocalPath(presentUrls[0]);
      if (path && presentDroppedLocalPath(path) && !imageUrls.length) return;
      if (!path) {
        toast("Lokaler Dateipfad konnte nicht gelesen werden (Leerzeichen/Kodierung).");
        if (!imageUrls.length) return;
      }
    }
    if (imageUrls.length) {
      attachmentReads += 1;
      renderAttachments();
      requestDropImages(imageUrls, dropId);
      return;
    }
    if (presentUrls.length) return;
  }
  toast("Kein unterstütztes Bild im Drop.");
}

function ingestDroppedAttachments(images, dropId) {
  if (attachmentReads > 0) attachmentReads = Math.max(0, attachmentReads - 1);
  const before = attachments.length;
  (images || []).forEach((image) => {
    const ok = pushAttachment(image, { quietDuplicate: true });
    console.info(
      `[jarvis-drop] ingest drop_id=${dropId || image?.drop_id || "?"} ` +
        `name=${image?.name || "?"} fp=${String(image?.fingerprint || "").slice(0, 24)} ok=${ok}`
    );
  });
  console.info(`[jarvis-drop] ingest done drop_id=${dropId || "?"} added=${attachments.length - before} total=${attachments.length}`);
  renderAttachments();
}

function renderAttachments() {
  const parent = byId("attachmentPreview");
  parent.replaceChildren();
  parent.hidden = !attachments.length && !attachmentReads;
  attachments.forEach((file, index) => {
    const item = document.createElement("div");
    item.className = "attachment-item";
    const image = document.createElement("img");
    image.src = file.data;
    image.alt = file.name;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "×";
    remove.title = `${file.name} entfernen`;
    remove.onclick = () => {
      attachments.splice(index, 1);
      renderAttachments();
    };
    item.append(image, remove);
    parent.append(item);
  });
  if (attachmentReads) {
    const pending = document.createElement("span");
    pending.className = "attachment-loading";
    pending.textContent = `Bild${attachmentReads > 1 ? "er" : ""} wird vorbereitet …`;
    parent.append(pending);
  }
}

function resetChatUi() {
  byId("conversation").replaceChildren();
  activeStream = null;
  activeMessage = null;
  activeArchiveId = null;
  setChatBusy(false);
  attachments = [];
  attachmentSubmissionPending = false;
  renderAttachments();
  byId("chatInput").value = "";
  resizeInput();
  setChatStatus("");
}

function startNewChat() {
  if (!bridge) return;
  if (activeStream?.input_mode === "chat") bridge.cancelStream();
  bridge.startNewChat();
}

function loadChat(chat) {
  byId("conversation").replaceChildren();
  (chat.messages || []).forEach((message) =>
    appendMessage(
      message.role === "user" ? "user" : "assistant",
      message.content,
      message.images || []
    )
  );
  activeStream = null;
  activeMessage = null;
  activeArchiveId = chat.id || null;
  setChatBusy(false);
  setChatStatus("");
  view("chat");
}

function bindChatControls() {
  byId("newChat").addEventListener("click", startNewChat);
  byId("chatSend").addEventListener("click", sendChat);
  byId("attachmentButton").addEventListener("click", () => byId("imagePicker").click());
  byId("imagePicker").addEventListener("change", (event) => {
    addFiles(event.target.files);
    event.target.value = "";
  });
  // Highlight can listen on nested nodes, but drop must fire once (bubbling previously
  // called addFiles 2–3× and surfaced false "bereits angehängt" toasts from Dolphin).
  const highlightTargets = [byId("chatView"), byId("promptBox"), byId("chatInput")].filter(Boolean);
  highlightTargets.forEach((node) => {
    node.addEventListener("dragenter", (event) => {
      event.preventDefault();
      setDropActive(true);
    });
    node.addEventListener("dragover", (event) => {
      event.preventDefault();
      if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
      setDropActive(true);
    });
    node.addEventListener("dragleave", (event) => {
      if (event.currentTarget.contains(event.relatedTarget)) return;
      setDropActive(false);
    });
  });
  const dropRoot = byId("chatView");
  if (dropRoot) dropRoot.addEventListener("drop", handleComposerDrop);
  document.addEventListener("dragend", () => setDropActive(false));
  byId("chatInput").addEventListener("paste", (event) => {
    const files = [...event.clipboardData.items]
      .filter((item) => item.kind === "file")
      .map((item) => item.getAsFile())
      .filter(Boolean);
    if (files.length) {
      event.preventDefault();
      addFiles(files);
      return;
    }
    const text = event.clipboardData.getData("text/plain") || "";
    if (/^https?:\/\/\S+\.(?:png|jpe?g|webp)(\?\S*)?$/i.test(text.trim()) && bridge) {
      event.preventDefault();
      attachmentReads += 1;
      renderAttachments();
      requestDropImages([text.trim()]);
    }
  });
  byId("chatMicrophone").addEventListener("click", () => bridge?.toggleVoiceOnce());
  byId("chatInput").addEventListener("input", resizeInput);
  byId("chatInput").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      sendChat();
    }
    if (event.key === "Escape" && activeStream?.input_mode === "chat") {
      event.preventDefault();
      bridge?.cancelStream();
    }
  });
  byId("reasoningToggle").addEventListener("click", (event) => {
    event.stopPropagation();
    const menu = byId("reasoningMenu");
    const open = menu.hidden;
    menu.hidden = !open;
    byId("reasoningToggle").setAttribute("aria-expanded", String(open));
  });
  document.querySelectorAll("#reasoningMenu button").forEach((button) =>
    button.addEventListener("click", () => {
      reasoningLevel = button.dataset.level;
      byId("reasoningLabel").textContent = button.dataset.short || button.textContent.trim().charAt(0);
      byId("reasoningToggle").title = `Reasoning: ${button.textContent.trim()}`;
      document
        .querySelectorAll("#reasoningMenu button")
        .forEach((item) => item.classList.toggle("active", item === button));
      closeReasoningMenu();
    })
  );
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".reasoning-menu-wrap")) closeReasoningMenu();
  });
  byId("searchToggle").addEventListener("click", () => setSearchEnabled(!searchEnabled));
}
