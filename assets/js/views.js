/* Navigation, unified Gedächtnis, presentation, activity, toasts. */

function toast(message) {
  const element = byId("errorToast");
  element.textContent = message;
  element.classList.add("visible");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => element.classList.remove("visible"), 6500);
}

function renderActivity(payload) {
  const id = Number(payload?.id) || 0;
  if (id && id < activityId) return;
  if (id) activityId = id;
  const indicator = byId("activityIndicator");
  const text = String(payload?.text || "").trim();
  indicator.textContent = text;
  indicator.hidden = !text;
  if (document.body.dataset.view === "chat") {
    const busy = Boolean(activeStream && activeStream.input_mode === "chat");
    if (busy) setChatStatus(text || "Denkt nach…");
    else if (!text) setChatStatus("");
  }
}

function view(name) {
  document.body.dataset.view = name;
  document.querySelectorAll(".view").forEach((item) => {
    if (item.id === "coreView") return;
    item.classList.remove("active");
  });
  byId("coreView").classList.toggle("active", name === "core");
  if (name !== "core") {
    const target = byId(`${name}View`);
    if (target) target.classList.add("active");
  } else {
    byId("coreView").classList.add("active");
  }
  document.querySelectorAll("[data-view-target]").forEach((button) => {
    button.classList.toggle("is-active", button.dataset.viewTarget === name);
  });
  if (name === "chat") {
    bridge?.prepareChat();
    byId("chatInput")?.focus();
  }
  if (name === "memory") {
    refreshMemorySection();
    setMemoryTab(document.body.dataset.memoryTab || "chats");
  }
  updateCoreLayout();
}

function updateCoreLayout() {
  const core = byId("coreView");
  if (!core) return;
  // Voice-first: stay fullscreen unless a presentation surface is open.
  const docked = presentationOpen;
  core.dataset.layout = docked ? "docked" : "centered";
  if (!presentationOpen && core.dataset.presentation !== "opening") {
    core.dataset.presentation = "closed";
  } else if (presentationOpen && core.dataset.presentation !== "opening") {
    core.dataset.presentation = "open";
  }
  byId("presentationPanel").setAttribute("aria-hidden", String(!presentationOpen));
  bridge?.setPresentationOpen?.(presentationOpen);
}

function closePresentation() {
  if (!presentationOpen) return;
  presentationOpen = false;
  const content = byId("presentationContent");
  if (content) {
    content.querySelectorAll("video, audio").forEach((media) => {
      try {
        media.pause();
        media.removeAttribute("src");
        media.load();
      } catch {
        /* ignore */
      }
    });
    content.replaceChildren();
    delete content.dataset.presentationType;
  }
  const label = byId("presentationLabel");
  if (label) label.textContent = "Präsentation";
  const core = byId("coreView");
  if (core) core.dataset.presentation = "closed";
  updateCoreLayout();
}

function openPresentationSurface() {
  const core = byId("coreView");
  if (!core) return;
  presentationOpen = true;
  core.dataset.presentation = "opening";
  core.dataset.layout = "docked";
  byId("presentationPanel").setAttribute("aria-hidden", "false");
  bridge?.setPresentationOpen?.(true);
  window.clearTimeout(openPresentationSurface._timer);
  openPresentationSurface._timer = window.setTimeout(() => {
    if (!presentationOpen) return;
    core.dataset.presentation = "open";
  }, 720);
}

function refreshMemorySection() {
  const query = byId("memoryQuery")?.value || "";
  bridge?.requestMemory(query);
  bridge?.requestArchive();
}

function setMemoryTab(tab) {
  const allowed = { chats: true, notes: true, facts: true };
  const next = allowed[tab] ? tab : "chats";
  memoryTab = next;
  document.body.dataset.memoryTab = next;
  document.querySelectorAll(".memory-tab").forEach((button) => {
    const active = button.dataset.memoryTab === next;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".memory-panel").forEach((panel) => {
    const active = panel.dataset.memoryPanel === next;
    panel.classList.toggle("is-active", active);
    panel.hidden = !active;
  });
  const rename = byId("renameChats");
  if (rename) rename.hidden = next !== "chats";
  const query = byId("memoryQuery");
  if (query) {
    query.placeholder =
      next === "chats" ? "Gespräche filtern…" : next === "notes" ? "Notizen durchsuchen…" : "Fakten durchsuchen…";
  }
  if (next === "chats") renderArchive(lastArchivePayload);
  else {
    bridge?.requestMemory(byId("memoryQuery")?.value || "");
    renderMemory(lastMemoryPayload);
  }
}

/* renderPresentation lives in presentation.js (universal MIME viewers). */

function renderVaultArea(parent, files, emptyLabel, selectedPath, options = {}) {
  parent.replaceChildren();
  if (!files.length) {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = emptyLabel;
    parent.append(empty);
    return;
  }
  const isFacts = Boolean(options.facts);
  files.forEach((file) => {
    const details = document.createElement("details");
    details.className = "memory-file";
    details.dataset.path = file.path;
    const status = file.status || file.meta?.status || "";
    if (status) details.dataset.status = status;
    if (selectedPath && file.path === selectedPath) {
      details.open = true;
      details.classList.add("is-selected");
    }
    const summary = document.createElement("summary");
    const title = document.createElement("span");
    title.className = "memory-file-title";
    title.textContent = file.path;
    summary.append(title);
    if (isFacts && status) {
      const badge = document.createElement("span");
      badge.className = `memory-status is-${status}`;
      badge.textContent = status;
      summary.append(badge);
    }
    details.append(summary);
    if (isFacts && file.meta) {
      const meta = document.createElement("p");
      meta.className = "memory-provenance";
      const parts = [
        file.meta.source ? `Quelle: ${file.meta.source}` : "",
        file.meta.confidence ? `Konfidenz: ${file.meta.confidence}` : "",
        file.meta.updated ? `Aktualisiert: ${String(file.meta.updated).slice(0, 10)}` : "",
        file.meta.supersedes ? `Ersetzt: ${file.meta.supersedes}` : "",
      ].filter(Boolean);
      meta.textContent = parts.join(" · ");
      details.append(meta);
    }
    const content = document.createElement("pre");
    content.textContent = isFacts && file.body != null ? file.body : file.content;
    details.append(content);
    if (isFacts) {
      const actions = document.createElement("div");
      actions.className = "memory-fact-actions";
      if (status === "proposed") {
        const approve = document.createElement("button");
        approve.type = "button";
        approve.textContent = "Bestätigen";
        approve.addEventListener("click", (event) => {
          event.preventDefault();
          bridge?.resolveMemoryProposal(file.path, "approve");
        });
        const reject = document.createElement("button");
        reject.type = "button";
        reject.textContent = "Ablehnen";
        reject.addEventListener("click", (event) => {
          event.preventDefault();
          bridge?.resolveMemoryProposal(file.path, "reject");
        });
        actions.append(approve, reject);
      }
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "is-danger";
      remove.textContent = "Löschen";
      remove.addEventListener("click", (event) => {
        event.preventDefault();
        if (window.confirm(`Fakt löschen?\n${file.path}`)) {
          bridge?.deleteVaultFact(file.path);
        }
      });
      actions.append(remove);
      details.append(actions);
    }
    parent.append(details);
  });
}

function showMemoryProposal(payload) {
  const host = byId("memoryProposalBanner");
  if (!host) return;
  const ref = payload.ref || "";
  const body = payload.body || "";
  host.hidden = false;
  host.replaceChildren();
  const title = document.createElement("strong");
  title.textContent = "Fakt-Vorschlag";
  const path = document.createElement("span");
  path.className = "memory-proposal-path";
  path.textContent = ref;
  const editor = document.createElement("textarea");
  editor.className = "memory-proposal-edit";
  editor.rows = 6;
  editor.value = body;
  editor.setAttribute("aria-label", "Fakt bearbeiten vor dem Speichern");
  const actions = document.createElement("div");
  actions.className = "memory-proposal-actions";
  const approve = document.createElement("button");
  approve.type = "button";
  approve.textContent = "Speichern";
  approve.addEventListener("click", () => {
    const edited = editor.value;
    if (typeof bridge?.resolveMemoryProposalEdit === "function") {
      bridge.resolveMemoryProposalEdit(ref, "approve", edited);
    } else {
      bridge?.resolveMemoryProposal(ref, "approve");
    }
  });
  const reject = document.createElement("button");
  reject.type = "button";
  reject.textContent = "Verwerfen";
  reject.addEventListener("click", () => bridge?.resolveMemoryProposal(ref, "reject"));
  const open = document.createElement("button");
  open.type = "button";
  open.textContent = "Im Gedächtnis";
  open.addEventListener("click", () => {
    if (typeof view === "function") view("memory");
    if (typeof setMemoryTab === "function") setMemoryTab("facts");
  });
  actions.append(approve, reject, open);
  host.append(title, path, editor, actions);
}

function hideMemoryProposal() {
  const host = byId("memoryProposalBanner");
  if (!host) return;
  host.hidden = true;
  host.replaceChildren();
}

function _wikiTargets(content) {
  const out = [];
  const re = /\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]/g;
  let match;
  while ((match = re.exec(content || ""))) {
    const name = match[1].trim();
    if (name) out.push(name.toLowerCase());
  }
  return out;
}

function buildMemoryGraph(files, areaName) {
  // Real structure only: area hub + folder parents + Obsidian [[wiki]] links.
  // No invented similarity edges.
  const nodes = [];
  const edges = [];
  const byIdMap = new Map();
  const hubId = `hub:${areaName}`;
  nodes.push({ id: hubId, label: areaName, kind: "hub", path: "" });
  byIdMap.set(hubId, nodes[0]);

  const folderIds = new Map();
  files.forEach((file) => {
    const path = file.path || "";
    const parts = path.split("/");
    const fileId = `file:${path}`;
    nodes.push({ id: fileId, label: parts[parts.length - 1] || path, kind: "file", path, content: file.content || "" });
    byIdMap.set(fileId, nodes[nodes.length - 1]);
    let parent = hubId;
    if (parts.length > 2) {
      // Notes/Foo/bar.md → folder Notes/Foo
      const folderPath = parts.slice(0, -1).join("/");
      if (!folderIds.has(folderPath)) {
        const fid = `folder:${folderPath}`;
        folderIds.set(folderPath, fid);
        nodes.push({ id: fid, label: parts[parts.length - 2], kind: "folder", path: folderPath });
        edges.push({ from: hubId, to: fid, kind: "folder" });
      }
      parent = folderIds.get(folderPath);
    }
    edges.push({ from: parent, to: fileId, kind: "contains" });
  });

  const stemIndex = new Map();
  files.forEach((file) => {
    const base = (file.path.split("/").pop() || "").replace(/\.md$/i, "");
    stemIndex.set(base.toLowerCase(), `file:${file.path}`);
    stemIndex.set(file.path.toLowerCase(), `file:${file.path}`);
    stemIndex.set(file.path.replace(/\.md$/i, "").toLowerCase(), `file:${file.path}`);
  });

  files.forEach((file) => {
    const from = `file:${file.path}`;
    _wikiTargets(file.content).forEach((target) => {
      const to = stemIndex.get(target);
      if (to && to !== from) edges.push({ from, to, kind: "wiki" });
    });
  });

  return { nodes, edges };
}

function layoutMemoryGraph(graph, width, height) {
  const cx = width / 2;
  const cy = height / 2;
  const hubs = graph.nodes.filter((n) => n.kind === "hub");
  const folders = graph.nodes.filter((n) => n.kind === "folder");
  const files = graph.nodes.filter((n) => n.kind === "file");
  const pos = new Map();
  hubs.forEach((n) => pos.set(n.id, { x: cx, y: cy }));
  folders.forEach((n, i) => {
    const a = (i / Math.max(folders.length, 1)) * Math.PI * 2 - Math.PI / 2;
    pos.set(n.id, { x: cx + Math.cos(a) * Math.min(width, height) * 0.22, y: cy + Math.sin(a) * Math.min(width, height) * 0.22 });
  });
  files.forEach((n, i) => {
    const a = (i / Math.max(files.length, 1)) * Math.PI * 2 - Math.PI / 2;
    const ring = Math.min(width, height) * (0.34 + (i % 3) * 0.04);
    pos.set(n.id, { x: cx + Math.cos(a) * ring, y: cy + Math.sin(a) * ring });
  });
  return pos;
}

function renderMemoryGraph(host, files, areaName, onSelect) {
  if (!host) return;
  host.replaceChildren();
  if (!files.length) {
    const empty = document.createElement("div");
    empty.className = "memory-graph-empty";
    empty.textContent = "Keine Knoten. Beziehungen entstehen aus Ordnern und [[Wiki-Links]] — nicht erfunden.";
    host.append(empty);
    return;
  }
  const graph = buildMemoryGraph(files, areaName);
  const width = Math.max(320, host.clientWidth || 480);
  const height = Math.max(280, host.clientHeight || 420);
  const pos = layoutMemoryGraph(graph, width, height);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "img");

  graph.edges.forEach((edge) => {
    const a = pos.get(edge.from);
    const b = pos.get(edge.to);
    if (!a || !b) return;
    const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
    line.setAttribute("x1", String(a.x));
    line.setAttribute("y1", String(a.y));
    line.setAttribute("x2", String(b.x));
    line.setAttribute("y2", String(b.y));
    line.setAttribute("class", `memory-graph-edge${edge.kind === "wiki" ? " is-wiki" : ""}`);
    svg.append(line);
  });

  graph.nodes.forEach((node) => {
    const p = pos.get(node.id);
    if (!p) return;
    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    g.setAttribute("class", `memory-graph-node${node.kind === "hub" || node.kind === "folder" ? " is-hub" : ""}`);
    g.dataset.path = node.path || "";
    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circle.setAttribute("cx", String(p.x));
    circle.setAttribute("cy", String(p.y));
    circle.setAttribute("r", node.kind === "hub" ? "10" : node.kind === "folder" ? "7" : "5");
    const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
    label.setAttribute("x", String(p.x + 12));
    label.setAttribute("y", String(p.y + 4));
    label.textContent = node.label.length > 28 ? `${node.label.slice(0, 26)}…` : node.label;
    g.append(circle, label);
    if (node.kind === "file" && node.path) {
      g.addEventListener("click", () => {
        host.querySelectorAll(".memory-graph-node").forEach((el) => el.classList.remove("is-active"));
        g.classList.add("is-active");
        onSelect?.(node.path);
      });
    }
    svg.append(g);
  });
  host.append(svg);
}

function renderMemory(payload) {
  lastMemoryPayload = payload || { root: "", areas: {} };
  const vaultMeta = byId("vaultPath");
  if (vaultMeta) {
    const root = lastMemoryPayload.root || "";
    if (lastMemoryPayload.vault_available === false) {
      const err = (lastMemoryPayload.vault_error || "").trim();
      vaultMeta.textContent = err
        ? `Vault nicht verfügbar: ${root} (${err})`
        : `Vault nicht verfügbar: ${root}`;
    } else {
      vaultMeta.textContent = root;
    }
  }
  const areas = lastMemoryPayload.areas || {};
  if (memoryTab === "notes") {
    const files = areas.Notes || [];
    renderVaultArea(byId("memoryNotes"), files, "Keine passenden Notizen.");
    renderMemoryGraph(byId("memoryGraphNotes"), files, "Notes", (path) => {
      renderVaultArea(byId("memoryNotes"), files, "Keine passenden Notizen.", path);
    });
  }
  if (memoryTab === "facts") {
    const files = areas.Facts || [];
    renderVaultArea(byId("memoryFacts"), files, "Keine passenden Fakten.", null, { facts: true });
    renderMemoryGraph(byId("memoryGraphFacts"), files, "Facts", (path) => {
      renderVaultArea(byId("memoryFacts"), files, "Keine passenden Fakten.", path, { facts: true });
    });
  }
}

function renderArchive(payload) {
  const chats = payload.chats || [];
  const documents = payload.documents || [];
  archiveChats = chats;
  lastArchivePayload = { chats, documents };
  const parent = byId("archiveContent");
  if (!parent) return;
  parent.replaceChildren();
  if (memoryTab !== "chats") return;

  const filter = (byId("memoryQuery")?.value || "").trim().toLowerCase();
  const visible = filter
    ? chats.filter((chat) => {
        const hay = `${chat.title || ""} ${chat.preview || ""} ${chat.updated || ""}`.toLowerCase();
        return hay.includes(filter);
      })
    : chats;

  const list = document.createElement("div");
  list.className = "archive-list";
  if (!visible.length) {
    list.textContent = chats.length ? "Keine Treffer für den Filter." : "Noch keine gespeicherten Gespräche.";
    list.className = "archive-list empty";
  }
  visible.forEach((chat) => {
    const item = document.createElement("article");
    item.className = "archive-item";
    if (chat.id && chat.id === activeArchiveId) item.classList.add("is-active");
    const open = document.createElement("button");
    open.type = "button";
    open.className = "archive-open";
    open.innerHTML = `<strong>${escapeHTML(chat.title)}</strong><span>${escapeHTML(chat.updated)} · ${escapeHTML(chat.preview || "Leer")}</span>`;
    open.onclick = () => bridge?.openArchiveChat(chat.id);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "archive-delete";
    remove.textContent = "×";
    remove.title = "Chat löschen";
    remove.onclick = () => {
      if (confirm(`Chat „${chat.title}“ endgültig löschen?`)) bridge?.deleteArchiveChat(chat.id);
    };
    item.append(open, remove);
    list.append(item);
  });
  parent.append(list);

  if (documents.length) {
    const heading = document.createElement("h2");
    heading.className = "archive-documents-heading";
    heading.textContent = "Archivdokumente";
    parent.append(heading);
    const docs = document.createElement("div");
    docs.className = "archive-list";
    documents.forEach((documentItem) => {
      const item = document.createElement("article");
      item.className = "archive-item";
      const name = document.createElement("span");
      name.className = "archive-document";
      name.textContent = documentItem.name;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "archive-delete";
      remove.textContent = "×";
      remove.title = "Dokument löschen";
      remove.onclick = () => {
        if (confirm(`Dokument „${documentItem.name}“ endgültig löschen?`)) {
          bridge?.deleteArchiveDocument(documentItem.ref);
        }
      };
      item.append(name, remove);
      docs.append(item);
    });
    parent.append(docs);
  }
}

function bindViewControls() {
  document
    .querySelectorAll("[data-view-target]")
    .forEach((button) => button.addEventListener("click", () => view(button.dataset.viewTarget)));
  byId("coreControl").addEventListener("click", () => bridge?.toggleVoice());
  byId("presentationClose").addEventListener("click", () => closePresentation());
  byId("renameChats").addEventListener("click", () => {
    if (
      confirm(
        `Automatische Namen nur für unbenannte Chats setzen? Manuelle Titel bleiben erhalten.`
      )
    ) {
      bridge?.autoNameChats();
    }
  });
  document.querySelectorAll("[data-memory-tab]").forEach((button) => {
    button.addEventListener("click", () => setMemoryTab(button.dataset.memoryTab));
  });
  let memoryTimer = null;
  byId("memoryQuery").addEventListener("input", () => {
    clearTimeout(memoryTimer);
    memoryTimer = setTimeout(() => {
      if (memoryTab === "chats") renderArchive(lastArchivePayload);
      else bridge?.requestMemory(byId("memoryQuery").value);
    }, 160);
  });
}
