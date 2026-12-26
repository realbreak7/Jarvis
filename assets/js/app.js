/* Application bootstrap, shared state, Bridge event router. */

let bridge = null;
let activeStream = null;
let activeMessage = null;
let reasoningLevel = "medium";
let toastTimer = null;
let microphoneLevel = 0;
let playbackLevel = 0;
let attachments = [];
let attachmentReads = 0;
let attachmentSubmissionPending = false;
const pendingAttachmentFingerprints = new Set();
let archiveChats = [];
let lastArchivePayload = { chats: [], documents: [] };
let lastMemoryPayload = { root: "", areas: {} };
let memoryTab = "chats";
let voiceInteraction = false;
let presentationOpen = false;
let activityId = 0;
let searchEnabled = false;
let activeArchiveId = null;

const byId = (id) => document.getElementById(id);

function finishBootUi(message) {
  document.body.dataset.boot = "0";
  const overlay = byId("bootOverlay");
  if (message) {
    const label = byId("bootMessage");
    if (label) label.textContent = message;
  }
  if (overlay) {
    overlay.classList.add("is-done");
    overlay.classList.remove("is-error");
    setTimeout(() => {
      overlay.hidden = true;
      overlay.setAttribute("aria-hidden", "true");
    }, 700);
  }
}

function handleJarvisEvent(event, payload) {
  if (event === "boot") {
    const overlay = byId("bootOverlay");
    const message = byId("bootMessage");
    if (payload?.phase) document.body.dataset.bootPhase = String(payload.phase);
    if (overlay && document.body.dataset.boot !== "0") {
      overlay.hidden = false;
      overlay.setAttribute("aria-hidden", "false");
    }
    if (message && payload?.message) message.textContent = String(payload.message);
    const retry = byId("bootRetry");
    if (payload?.ready) {
      if (retry) retry.hidden = true;
      // Drive Core cinematic ready pulse from genuine backend READY only.
      document.body.dataset.bootPulse = "1";
      finishBootUi(payload.message);
    } else if (payload?.phase === "error") {
      document.body.dataset.boot = "error";
      document.body.dataset.bootPulse = "0";
      document.body.dataset.bootFail = "1";
      if (overlay) {
        overlay.hidden = false;
        overlay.classList.add("is-error");
        overlay.classList.remove("is-done");
      }
      if (retry) retry.hidden = false;
    } else if (retry && payload?.phase !== "error") {
      retry.hidden = true;
    }
  }
  if (event === "modelLoad") {
    const overlay = byId("bootOverlay");
    const message = byId("bootMessage");
    const label = payload?.message || (payload?.slot === "big" ? "Lade Big…" : "Lade Fast…");
    if (message) message.textContent = String(label);
    if (payload?.phase === "loading") {
      document.body.dataset.state = "boot";
      if (overlay && document.body.dataset.boot === "0") {
        overlay.hidden = false;
        overlay.classList.remove("is-done", "is-error");
        overlay.setAttribute("aria-hidden", "false");
      }
    } else if (payload?.phase === "done") {
      if (overlay && document.body.dataset.boot === "0") {
        overlay.hidden = true;
        overlay.setAttribute("aria-hidden", "true");
      }
      toast(String(label));
    } else if (payload?.phase === "error") {
      toast(String(label));
    }
  }
  if (event === "modelPreset") {
    document.body.dataset.modelSlot = payload?.slot || (payload?.preset === "reasoning" ? "big" : "fast");
  }
  if (event === "state") {
    document.body.dataset.state = payload.state;
    syncStopButtons();
    if (payload.state !== "speaking") playbackLevel = 0;
    if (payload.state !== "listening") microphoneLevel = 0;
    if (payload.state === "idle" && document.body.dataset.boot === "1") {
      // Do not claim ready on idle alone during active boot; only unlock if Bridge said ready.
    }
    if (payload.state === "idle") updateCoreLayout();
  }
  if (event === "audio") {
    const level = Math.max(0, Math.min(1, Number(payload.level) || 0));
    if (payload.source === "stt") microphoneLevel = level;
    if (payload.source === "tts") playbackLevel = level;
  }
  if (event === "memory") renderMemory(payload);
  if (event === "memoryProposal") showMemoryProposal(payload);
  if (event === "memoryProposalResolved") {
    hideMemoryProposal();
    if (payload.action === "error") toast(payload.message || "Speicher-Freigabe fehlgeschlagen");
    else if (payload.action === "approved") toast("Fakt bestätigt");
    else if (payload.action === "rejected") toast("Fakt-Vorschlag verworfen");
    if (typeof refreshMemorySection === "function") refreshMemorySection();
  }
  if (event === "archive") {
    lastArchivePayload = {
      chats: payload.chats || [],
      documents: payload.documents || [],
    };
    renderArchive(lastArchivePayload);
  }
  if (event === "archiveError") toast(payload);
  if (event === "presentation") renderPresentation(payload);
  if (event === "presentationClose") closePresentation();
  if (event === "voice") {
    voiceInteraction = Boolean(payload.active);
    updateCoreLayout();
  }
  if (event === "activity") renderActivity(payload);
  if (event === "search") syncSearchUi(payload?.enabled);
  if (event === "chatLoaded") loadChat(payload);
  if (event === "chatStarted") {
    resetChatUi();
    view("chat");
  }
  if (event === "archiveNaming") {
    const parent = byId("archiveContent");
    let progress = parent.querySelector(".archive-progress");
    if (!progress) {
      progress = document.createElement("p");
      progress.className = "archive-progress";
      parent.prepend(progress);
    }
    progress.textContent = `${payload.current} von ${payload.total} Chats benannt`;
  }
  if (event === "attachmentInfo") toast(payload.message);
  if (event === "dropAttachments") {
    if (typeof ingestDroppedAttachments === "function") {
      ingestDroppedAttachments(payload.images || [], payload.drop_id);
    } else toast("Drop empfangen, Composer noch nicht bereit.");
  }
  if (event === "user" && payload.input_mode === "chat") {
    appendMessage("user", payload.text, payload.images || [], payload.attachment_notice || "");
    if (attachmentSubmissionPending) {
      byId("chatInput").value = "";
      resizeInput();
      attachments = [];
      attachmentSubmissionPending = false;
      renderAttachments();
    }
  }
  if (event === "assistantStart") {
    activeStream = payload;
    activeMessage = payload.input_mode === "chat" ? appendMessage("assistant") : null;
    if (payload.input_mode === "chat") setChatBusy(true);
    syncStopButtons();
  }
  if (event === "assistantChunk" && activeStream && payload.id === activeStream.id && activeMessage) {
    activeMessage.raw += payload.text;
    activeMessage.article.classList.add("is-streaming");
    // Throttle markdown DOM work to one paint per frame while streaming.
    // Full re-parse on every SSE delta was O(n) per token as the answer grew.
    if (!activeMessage._renderQueued) {
      activeMessage._renderQueued = true;
      requestAnimationFrame(() => {
        activeMessage._renderQueued = false;
        if (!activeMessage) return;
        renderMessage(activeMessage);
        scrollConversation();
      });
    }
  }
  if (event === "assistantDone" && activeStream && payload.id === activeStream.id) {
    if (activeMessage) {
      activeMessage._renderQueued = false;
      renderMessage(activeMessage);
      activeMessage.article.classList.remove("is-streaming");
      scrollConversation();
    }
    activeStream = null;
    activeMessage = null;
    setChatBusy(false);
    syncStopButtons();
  }
  if (event === "assistantError") {
    const message = String(payload?.message || "Unbekannter Fehler");
    toast(message);
    const current = activeStream && payload.id === activeStream.id;
    if (current && activeMessage) {
      activeMessage.article.classList.add("error");
      activeMessage.article.classList.remove("is-streaming");
      // A cancelled turn must not keep a partial visual claim as if it succeeded.
      activeMessage.raw = message === "Antwort abgebrochen."
        ? message
        : (activeMessage.raw ? `${activeMessage.raw}\n\n${message}` : message);
      renderMessage(activeMessage);
    } else {
      // Prepare/boot failures (id -1) and races must still leave a visible chat error.
      const entry = appendMessage("assistant", message);
      entry.article.classList.add("error");
      entry.article.classList.remove("is-streaming");
    }
    // Always unlock the composer after a failed/cancelled stream so the UI stays usable.
    activeStream = null;
    activeMessage = null;
    setChatBusy(false);
    syncStopButtons();
    attachmentSubmissionPending = false;
  }
  if (event === "status" && /ERROR|OFFLINE|nicht erreichbar|OOM|VRAM/i.test(payload)) toast(payload);
}

window.jarvisEvent = (event, payload) => {
  handleJarvisEvent(event, payload);
};

function drainJarvisQueue() {
  const queued = Array.isArray(window.__jarvisQueue) ? window.__jarvisQueue.splice(0) : [];
  for (const entry of queued) {
    if (!Array.isArray(entry) || entry.length < 1) continue;
    handleJarvisEvent(entry[0], entry[1]);
  }
}

function syncStopButtons() {
  const state = document.body.dataset.state;
  const busy = Boolean(activeStream) || ["listening", "thinking", "speaking", "transcribing"].includes(state);
  const chatStop = byId("chatStop");
  const coreStop = byId("coreStop");
  if (chatStop) chatStop.hidden = !busy;
  if (coreStop) coreStop.hidden = !busy;
}

function requestStop() {
  bridge?.cancelStream();
}

bindViewControls();
bindChatControls();
byId("chatStop")?.addEventListener("click", requestStop);
byId("coreStop")?.addEventListener("click", requestStop);
syncStopButtons();

byId("bootRetry")?.addEventListener("click", () => {
  const retry = byId("bootRetry");
  if (retry) retry.hidden = true;
  document.body.dataset.boot = "1";
  document.body.dataset.bootFail = "0";
  document.body.dataset.bootPulse = "0";
  document.body.dataset.bootPhase = "retry";
  const overlay = byId("bootOverlay");
  if (overlay) {
    overlay.hidden = false;
    overlay.classList.remove("is-error", "is-done");
  }
  bridge?.retryBoot();
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && presentationOpen) closePresentation();
});

if (typeof qt !== "undefined" && qt.webChannelTransport) {
  new QWebChannel(qt.webChannelTransport, (channel) => {
    bridge = channel.objects.jarvis;
    initCore();
    syncSearchUi(false);
    drainJarvisQueue();
    if (document.body.dataset.boot === "0") finishBootUi();
  });
} else {
  // Headless / contract environments without Qt still initialize the Core.
  initCore();
  drainJarvisQueue();
}
