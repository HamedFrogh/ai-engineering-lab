import { escapeHtml, render } from "./markdown.js";

const $ = (id) => document.getElementById(id);
const csrf = document.querySelector('meta[name="csrf-token"]').content;
const state = {
  conversations: [],
  current: null, // conversation id
  messages: [],
  models: [],
  pending: [], // uploaded files waiting to be sent: {id, name, kind, url?}
  controller: null, // AbortController of the answer that is streaming
  editing: false,
};

// ------------------------------------------------------------------ small helpers
async function api(path, options = {}) {
  const opts = { credentials: "same-origin", ...options, headers: { ...(options.headers || {}) } };
  if (opts.method && opts.method !== "GET") opts.headers["X-CSRF-Token"] = csrf;
  if (opts.json !== undefined) {
    opts.body = JSON.stringify(opts.json);
    opts.headers["Content-Type"] = "application/json";
    delete opts.json;
  }
  const res = await fetch(path, opts);
  if (res.status === 401) {
    location.href = "/login";
    throw new Error("signed out");
  }
  return res;
}

async function json(path, options) {
  const res = await api(path, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `Something went wrong (${res.status}).`);
  return data;
}

let toastTimer;
function toast(text) {
  const t = $("toast");
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), 5000);
}

function isMobile() {
  return window.matchMedia("(max-width: 800px)").matches;
}

function setSidebar(open) {
  document.body.classList.toggle("sidebar-open", open);
  $("scrim").hidden = !open;
}

// ------------------------------------------------------------------ sidebar
function renderConversations() {
  const nav = $("conversations");
  nav.innerHTML = "";
  if (!state.conversations.length) {
    nav.innerHTML = `<p class="muted small pad">${$("search").value ? "No chats match." : "Your chats will show here."}</p>`;
    return;
  }
  for (const c of state.conversations) {
    const row = document.createElement("div");
    row.className = "conv" + (c.id === state.current ? " active" : "");
    row.innerHTML =
      `<button type="button" class="conv-title" title="${escapeHtml(c.title)}">${escapeHtml(c.title)}</button>` +
      `<button type="button" class="ghost icon conv-rename" aria-label="Rename">✎</button>` +
      `<button type="button" class="ghost icon conv-delete" aria-label="Delete">🗑</button>`;
    row.querySelector(".conv-title").onclick = () => openConversation(c.id);
    row.querySelector(".conv-rename").onclick = () => renameConversation(c);
    row.querySelector(".conv-delete").onclick = () => deleteConversation(c);
    nav.appendChild(row);
  }
}

async function loadConversations() {
  const q = $("search").value.trim();
  const data = await json(`/api/conversations?q=${encodeURIComponent(q)}`);
  state.conversations = data.conversations;
  renderConversations();
}

async function renameConversation(c) {
  const title = prompt("Rename chat", c.title);
  if (!title || !title.trim()) return;
  try {
    await json(`/api/conversations/${c.id}`, { method: "PATCH", json: { title } });
    await loadConversations();
  } catch (e) {
    toast(e.message);
  }
}

async function deleteConversation(c) {
  if (!confirm(`Delete "${c.title}"? This can't be undone.`)) return;
  try {
    await json(`/api/conversations/${c.id}`, { method: "DELETE" });
    if (state.current === c.id) newChat();
    await loadConversations();
  } catch (e) {
    toast(e.message);
  }
}

// ------------------------------------------------------------------ messages
function fileChips(files) {
  if (!files || !files.length) return "";
  return (
    '<div class="files">' +
    files
      .map((f) =>
        f.kind === "image"
          ? `<img class="thumb" alt="${escapeHtml(f.name)}" src="/api/uploads/${encodeURIComponent(f.id)}">`
          : `<span class="chip">📄 ${escapeHtml(f.name)}</span>`,
      )
      .join("") +
    "</div>"
  );
}

function modelLabel(id) {
  const m = state.models.find((x) => x.id === id);
  return m ? m.label : id || "";
}

function messageEl(m, isLast) {
  const el = document.createElement("article");
  el.className = `msg ${m.role}`;
  if (m.role === "user") {
    el.innerHTML = `${fileChips(m.files)}<div class="bubble">${escapeHtml(m.content).replace(/\n/g, "<br>")}</div>`;
    if (isLast.user && !state.controller) {
      const tools = document.createElement("div");
      tools.className = "tools";
      tools.innerHTML = '<button type="button" class="link edit">Edit</button>';
      tools.querySelector(".edit").onclick = () => startEdit(m.content);
      el.appendChild(tools);
    }
  } else {
    const notes = (m.notes || []).map((n) => `<p class="note">${escapeHtml(n)}</p>`).join("");
    const status =
      m.status === "stopped" ? '<span class="tag">stopped</span>' : m.status === "error" ? '<span class="tag bad">not finished</span>' : "";
    el.innerHTML =
      `${notes}<div class="answer">${render(m.content) || (m.streaming ? '<span class="dots"><i></i><i></i><i></i></span>' : "")}</div>` +
      `<div class="tools"><span class="muted small">${escapeHtml(modelLabel(m.model))}</span>${status}` +
      (m.streaming ? "" : '<button type="button" class="link copy">Copy</button>') +
      (!m.streaming && isLast.assistant ? '<button type="button" class="link retry">Try again</button>' : "") +
      "</div>";
    const copy = el.querySelector(".copy");
    if (copy) copy.onclick = () => copyText(m.content, copy);
    const retry = el.querySelector(".retry");
    if (retry) retry.onclick = () => send({ action: "regenerate" });
  }
  return el;
}

function renderMessages() {
  const box = $("messages");
  const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 120;
  box.innerHTML = "";
  if (!state.messages.length) {
    box.appendChild(emptyEl);
    $("export").hidden = true;
    return;
  }
  $("export").hidden = !state.current;
  const lastUser = state.messages.map((m) => m.role).lastIndexOf("user");
  const lastAssistant = state.messages.length - 1;
  state.messages.forEach((m, i) => {
    box.appendChild(messageEl(m, { user: i === lastUser, assistant: i === lastAssistant && m.role === "assistant" }));
  });
  if (nearBottom || state.controller) box.scrollTop = box.scrollHeight;
}

let frame = 0;
function renderSoon() {
  if (frame) return;
  frame = requestAnimationFrame(() => {
    frame = 0;
    renderMessages();
  });
}

async function copyText(text, button) {
  try {
    await navigator.clipboard.writeText(text);
    if (button) {
      const old = button.textContent;
      button.textContent = "Copied";
      setTimeout(() => (button.textContent = old), 1200);
    }
  } catch {
    toast("Couldn't copy. Select the text and copy it instead.");
  }
}

// copy buttons inside code blocks
document.addEventListener("click", (e) => {
  const b = e.target.closest(".copy-code");
  if (b) copyText(b.closest(".code").querySelector("code").textContent, b);
});

async function openConversation(id) {
  if (state.controller) return toast("Wait for the answer to finish, or press Stop.");
  try {
    const conv = await json(`/api/conversations/${id}`);
    state.current = id;
    state.messages = conv.messages;
    cancelEdit();
    renderMessages();
    renderConversations();
    $("messages").scrollTop = $("messages").scrollHeight;
    if (isMobile()) setSidebar(false);
  } catch (e) {
    toast(e.message);
  }
}

function newChat() {
  if (state.controller) return;
  state.current = null;
  state.messages = [];
  cancelEdit();
  renderMessages();
  renderConversations();
  $("input").focus();
  if (isMobile()) setSidebar(false);
}

// ------------------------------------------------------------------ attachments
function renderChips() {
  $("chips").innerHTML = state.pending
    .map(
      (f, i) =>
        `<span class="chip">${f.kind === "image" ? "🖼" : "📄"} ${escapeHtml(f.name)}` +
        `<button type="button" class="link" data-remove="${i}" aria-label="Remove">✕</button></span>`,
    )
    .join("");
  for (const b of $("chips").querySelectorAll("[data-remove]")) {
    b.onclick = () => {
      state.pending.splice(Number(b.dataset.remove), 1);
      renderChips();
    };
  }
}

async function uploadFiles(fileList) {
  for (const file of fileList) {
    if (state.pending.length >= 10) return toast("Up to 10 files per message.");
    const body = new FormData();
    body.append("file", file, file.name || "pasted-image.png");
    try {
      const res = await api("/api/uploads", { method: "POST", body });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Upload failed.");
      state.pending.push(data);
      if (data.truncated) toast(`${data.name} is long, so only its first part is used.`);
      renderChips();
    } catch (e) {
      toast(`${file.name}: ${e.message}`);
    }
  }
}

// ------------------------------------------------------------------ editing the last question
function startEdit(text) {
  state.editing = true;
  $("input").value = text;
  $("editing").hidden = false;
  autosize();
  $("input").focus();
}

function cancelEdit() {
  if (!state.editing) return;
  state.editing = false;
  $("editing").hidden = true;
  $("input").value = "";
  autosize();
}

// ------------------------------------------------------------------ sending and streaming
function setBusy(busy) {
  const btn = $("send");
  btn.textContent = busy ? "■" : "↑";
  btn.setAttribute("aria-label", busy ? "Stop" : "Send");
  btn.classList.toggle("stop", busy);
}

async function send({ action = "send" } = {}) {
  if (state.controller) {
    state.controller.abort();
    return;
  }
  const text = $("input").value.trim();
  if (state.editing) action = "edit";
  if (action === "send" && !text && !state.pending.length) return;
  const body = {
    conversation_id: state.current,
    text: action === "regenerate" ? "" : text,
    attachments: action === "send" ? state.pending.map((f) => f.id) : [],
    model: $("model").value,
    action,
  };

  const before = state.messages.slice();
  if (action === "send") {
    state.messages.push({ role: "user", content: text, files: state.pending.slice() });
  } else if (action === "regenerate") {
    if (state.messages.length && state.messages.at(-1).role === "assistant") state.messages.pop();
  } else if (action === "edit") {
    while (state.messages.length && state.messages.at(-1).role !== "user") state.messages.pop();
    if (state.messages.length) state.messages.at(-1).content = text;
  }
  const answer = { role: "assistant", content: "", model: null, streaming: true, notes: [] };
  state.messages.push(answer);
  const sentFiles = state.pending;
  state.pending = [];
  renderChips();
  $("input").value = "";
  autosize();
  const wasEditing = state.editing;
  state.editing = false;
  $("editing").hidden = true;

  state.controller = new AbortController();
  setBusy(true);
  renderMessages();
  let res;
  try {
    res = await api("/api/chat", { method: "POST", json: body, signal: state.controller.signal });
  } catch (e) {
    state.controller = null;
    setBusy(false);
    state.messages = before;
    renderMessages();
    if (e.name !== "AbortError") toast("Couldn't reach the server. Check your connection.");
    return;
  }
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    state.controller = null;
    setBusy(false);
    state.messages = before; // nothing was saved, so put the message back to edit
    if (action === "send") {
      $("input").value = text;
      state.pending = sentFiles;
      renderChips();
    } else if (wasEditing) startEdit(text);
    autosize();
    renderMessages();
    toast(data.error + (data.retry_after ? ` (about ${Math.ceil(data.retry_after / 60)} min)` : ""));
    return;
  }

  try {
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let cut;
      while ((cut = buffer.indexOf("\n\n")) >= 0) {
        const raw = buffer.slice(0, cut);
        buffer = buffer.slice(cut + 2);
        const line = raw.split("\n").find((l) => l.startsWith("data: "));
        if (line) handleEvent(JSON.parse(line.slice(6)), answer);
      }
    }
  } catch (e) {
    if (e.name === "AbortError") answer.status = "stopped";
    else {
      answer.status = "error";
      answer.notes.push("The connection dropped while the answer was coming in.");
    }
  }
  answer.streaming = false;
  state.controller = null;
  setBusy(false);
  renderMessages();
  loadConversations();
  loadUsage();
}

function handleEvent(ev, answer) {
  if (ev.type === "meta") {
    if (ev.new) {
      state.current = ev.conversation_id;
      state.conversations.unshift({ id: ev.conversation_id, title: ev.title });
      renderConversations();
    }
  } else if (ev.type === "retry") {
    answer.notes.push(`${ev.model} couldn't answer (${ev.reason}), so another model is trying.`);
    renderSoon();
  } else if (ev.type === "model") {
    answer.model = ev.model;
    if (!state.models.find((m) => m.id === ev.model)) state.models.push({ id: ev.model, label: ev.label });
    renderSoon();
  } else if (ev.type === "delta") {
    answer.content += ev.text;
    renderSoon();
  } else if (ev.type === "error") {
    answer.status = "error";
    answer.notes.push(ev.message);
    renderSoon();
  } else if (ev.type === "done") {
    answer.status = ev.status;
    answer.id = ev.message_id;
  }
}

// ------------------------------------------------------------------ models, usage, settings
async function loadModels() {
  const data = await json("/api/models");
  state.models = data.models;
  const select = $("model");
  select.innerHTML = "";
  if (!data.models.length) {
    select.innerHTML = "<option value=''>No models set up</option>";
    toast("No AI models are set up on this site yet. The site's owner needs to add a free API key.");
    return;
  }
  for (const m of data.models) {
    const o = document.createElement("option");
    o.value = m.id;
    o.textContent = m.label + (m.vision && m.provider !== "auto" ? "  · sees images" : "");
    select.appendChild(o);
  }
  const saved = localStorage.getItem("agora-model");
  select.value = data.models.some((m) => m.id === saved) ? saved : data.default;
}

async function loadUsage() {
  try {
    const me = await json("/api/me");
    const u = me.usage;
    const pct = Math.min(100, Math.round((100 * u.tokens_today) / u.tokens_limit));
    $("usage").textContent = `Today: ${u.messages_today} of ${u.messages_limit} messages · ${pct}% of your free share`;
    $("account").textContent = `Signed in as ${me.email}`;
    $("usage-detail").innerHTML =
      `<p class="small">Last 24 hours: ${u.messages_today} of ${u.messages_limit} messages, ` +
      `${u.tokens_today.toLocaleString()} of ${u.tokens_limit.toLocaleString()} tokens.</p>` +
      `<div class="meter"><span></span></div>`;
    $("usage-detail").querySelector(".meter span").style.width = `${pct}%`; // CSP blocks inline style attributes
    $("admin-link").hidden = !me.is_admin;
  } catch {
    /* shown again next time */
  }
}

function autosize() {
  const t = $("input");
  t.style.height = "auto";
  t.style.height = Math.min(t.scrollHeight, 220) + "px";
}

// ------------------------------------------------------------------ wiring
const emptyEl = $("empty");
$("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  send();
});
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && !isMobile()) {
    e.preventDefault();
    send();
  } else if (e.key === "Escape") cancelEdit();
});
$("input").addEventListener("input", autosize);
$("input").addEventListener("paste", (e) => {
  const files = [...(e.clipboardData?.files || [])];
  if (files.length) {
    e.preventDefault();
    uploadFiles(files);
  }
});
$("file").addEventListener("change", (e) => {
  uploadFiles([...e.target.files]);
  e.target.value = "";
});
$("main").addEventListener("dragover", (e) => e.preventDefault());
$("main").addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer?.files?.length) uploadFiles([...e.dataTransfer.files]);
});
$("cancel-edit").onclick = cancelEdit;
$("new-chat").onclick = newChat;
$("toggle-sidebar").onclick = () => setSidebar(!document.body.classList.contains("sidebar-open"));
$("scrim").onclick = () => setSidebar(false);
$("model").addEventListener("change", (e) => localStorage.setItem("agora-model", e.target.value));
let searchTimer;
$("search").addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(loadConversations, 250);
});
$("export").onclick = () => {
  if (state.current) location.href = `/api/conversations/${state.current}/export`;
};
$("open-settings").onclick = () => {
  loadUsage();
  $("settings").showModal();
};
$("password-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  try {
    await json("/api/password", { method: "POST", json: { old: f.get("old"), new: f.get("new") } });
    $("password-msg").textContent = "Password changed.";
    e.target.reset();
  } catch (err) {
    $("password-msg").textContent = err.message;
  }
});
$("delete-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!confirm("Delete your account and all your chats now?")) return;
  try {
    await json("/api/delete-account", { method: "POST", json: { confirm: new FormData(e.target).get("confirm") } });
    location.href = "/login";
  } catch (err) {
    $("delete-msg").textContent = err.message;
  }
});

(async () => {
  try {
    await Promise.all([loadModels(), loadConversations(), loadUsage()]);
  } catch (e) {
    toast(e.message);
  }
  $("input").focus();
})();
