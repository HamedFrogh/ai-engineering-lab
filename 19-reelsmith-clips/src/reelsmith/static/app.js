"use strict";
// The app page (upload + list of videos) and the project page (clip editor). No framework, no build step.

const csrf = document.querySelector('meta[name="csrf-token"]').content;

async function api(method, url, body) {
  const opts = { method, headers: { "x-csrf-token": csrf } };
  if (body instanceof FormData) opts.body = body;
  else if (body !== undefined) {
    opts.headers["content-type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const r = await fetch(url, opts);
  let data = {};
  try { data = await r.json(); } catch (_) { /* empty */ }
  if (r.status === 401) { location.href = "/login"; throw new Error("Sign in again."); }
  if (!r.ok) throw Object.assign(new Error(data.error || "Something went wrong. Try again."), { data, status: r.status });
  return data;
}

function el(tag, attrs = {}, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (k === "text") n.textContent = v;
    else if (k === "style") n.style.cssText = v; // CSSOM, allowed by the CSP (inline style attributes are not)
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) n.append(kid);
  return n;
}

function clock(t) {
  t = Math.max(0, t || 0);
  const m = Math.floor(t / 60), s = t - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
}

function minutes(t) {
  const m = Math.round(t / 60);
  return m < 1 ? `${Math.round(t)} s` : `${m} min`;
}

const STATUS = { queued: "Waiting", working: "Working", ready: "Ready", error: "Failed" };

// ------------------------------------------------------------------ app page
function appPage(root) {
  const list = document.getElementById("projects");
  const form = document.getElementById("upload");
  const fileInput = document.getElementById("file");
  const dropText = document.getElementById("drop-text");
  const drop = document.getElementById("drop");
  const err = document.getElementById("upload-error");
  const bar = document.getElementById("upload-bar");
  const btn = document.getElementById("upload-btn");
  const maxMb = Number(root.dataset.maxMb);
  let timer = null;

  function showFile() {
    const f = fileInput.files[0];
    if (!f) return;
    dropText.textContent = `${f.name} · ${(f.size / 1048576).toFixed(1)} MB`;
    const title = document.getElementById("title");
    if (!title.value) title.placeholder = f.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ");
    err.textContent = f.size > maxMb * 1048576 ? `This file is bigger than ${maxMb} MB. Use a shorter or smaller video.` : "";
  }
  fileInput.addEventListener("change", showFile);
  ["dragenter", "dragover"].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(e => drop.addEventListener(e, () => drop.classList.remove("over")));
  drop.addEventListener("drop", ev => {
    ev.preventDefault();
    if (ev.dataTransfer.files.length) { fileInput.files = ev.dataTransfer.files; showFile(); }
  });

  form.addEventListener("submit", ev => {
    ev.preventDefault();
    err.textContent = "";
    const f = fileInput.files[0];
    if (!f) { err.textContent = "Choose a video first."; return; }
    if (f.size > maxMb * 1048576) { err.textContent = `This file is bigger than ${maxMb} MB.`; return; }
    const data = new FormData(form);
    btn.disabled = true;
    bar.classList.remove("hidden");
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/projects");
    xhr.setRequestHeader("x-csrf-token", csrf);
    xhr.upload.onprogress = e => {
      if (e.lengthComputable) bar.firstElementChild.style.width = `${(100 * e.loaded / e.total).toFixed(1)}%`;
      if (e.loaded === e.total) btn.textContent = "Checking the video…";
    };
    xhr.onload = () => {
      let body = {};
      try { body = JSON.parse(xhr.responseText); } catch (_) { /* empty */ }
      if (xhr.status === 200 && body.id) { location.href = `/v/${body.id}`; return; }
      btn.disabled = false;
      btn.textContent = "Find my clips";
      bar.classList.add("hidden");
      err.textContent = body.error || "The upload failed. Check your connection and try again.";
      if (xhr.status === 402) err.append(" ", el("a", { href: "/pricing", text: "Buy minutes" }));
    };
    xhr.onerror = () => {
      btn.disabled = false;
      btn.textContent = "Find my clips";
      err.textContent = "The upload was interrupted. Check your connection and try again.";
    };
    xhr.send(data);
  });

  const sample = document.getElementById("sample");
  if (sample) sample.addEventListener("click", async () => {
    sample.disabled = true;
    try { const r = await api("POST", "/api/projects/sample"); location.href = `/v/${r.id}`; }
    catch (e) { err.textContent = e.message; sample.disabled = false; }
  });

  async function refresh() {
    let data;
    try { data = await api("GET", "/api/projects"); } catch (e) { return; }
    document.getElementById("minutes").textContent = data.minutes;
    list.replaceChildren();
    if (!data.projects.length) {
      list.append(el("p", { class: "muted", text: "No videos yet. Upload one, or try the sample, and your clips will appear here." }));
    }
    for (const p of data.projects) {
      const status = p.status === "ready" ? `${p.clip_count} clips` : (p.status === "working" ? (p.stage || "Working") : STATUS[p.status]);
      list.append(el("a", { class: `project-row ${p.status}`, href: `/v/${p.id}` },
        el("div", {},
          el("b", { text: p.title }),
          el("div", { class: "small muted", text: `${minutes(p.duration)} · ${new Date(p.created_at + "Z").toLocaleDateString()}${p.free ? " · free sample" : ""}` })),
        el("span", { class: `badge ${p.status}`, text: status })));
    }
    clearTimeout(timer);
    if (data.projects.some(p => p.status === "queued" || p.status === "working")) timer = setTimeout(refresh, 3000);
  }
  refresh();
}

// ------------------------------------------------------------------ project page
function projectPage(root) {
  const id = root.dataset.id;
  const statusBox = document.getElementById("status");
  const editor = document.getElementById("editor");
  const listBox = document.getElementById("clip-list");
  const detail = document.getElementById("clip-detail");
  const titleEl = document.getElementById("project-title");
  let project = null;
  let words = [];
  let current = null; // the selected clip
  let pollTimer = null;
  let renderPoll = null;

  titleEl.addEventListener("click", async () => {
    const t = prompt("Rename this video", titleEl.textContent);
    if (!t || !t.trim()) return;
    try { await api("PATCH", `/api/projects/${id}`, { title: t.trim() }); titleEl.textContent = t.trim(); } catch (e) { alert(e.message); }
  });

  function showStatus(p) {
    statusBox.replaceChildren();
    if (p.status === "queued" || p.status === "working") {
      const pct = Math.round(100 * (p.progress || 0));
      statusBox.append(el("div", { class: "card working" },
        el("p", {}, el("b", { text: p.stage || "Waiting for a free worker" }), " ", el("span", { class: "muted", text: `${pct}%` })),
        el("div", { class: "bar" }, el("div", { style: `width:${Math.max(3, pct)}%` })),
        el("p", { class: "small muted", text: "This takes about a third of the video's length on this server. You can leave this page; your clips will be here." })));
    } else if (p.status === "error") {
      statusBox.append(el("div", { class: "card error-card" },
        el("p", {}, el("b", { text: "This video couldn't be processed. " }), p.error || ""),
        p.charged_minutes ? el("p", { class: "small", text: `Its ${p.charged_minutes} minutes were given back to you.` }) : null,
        el("p", {},
          el("button", { onclick: retry, text: "Try again" }), " ",
          el("button", { class: "ghost", onclick: remove, text: "Delete it" }))));
    }
    const meta = [minutes(p.duration)];
    if (p.language) meta.push(p.language.toUpperCase());
    if (p.transcriber) meta.push(`words from ${p.transcriber}`);
    if (p.ranker && p.ranker !== "local") meta.push(`ranked with ${p.ranker}`);
    const metaBox = document.getElementById("project-meta");
    metaBox.replaceChildren(meta.join(" · "), " · ", el("button", { class: "link small", onclick: remove, text: "Delete video" }));
  }

  async function retry() {
    try { await api("POST", `/api/projects/${id}/retry`); load(); } catch (e) { alert(e.message); }
  }

  async function remove() {
    if (!confirm("Delete this video and all its clips?")) return;
    try { await api("DELETE", `/api/projects/${id}`); location.href = "/app"; } catch (e) { alert(e.message); }
  }

  async function load() {
    clearTimeout(pollTimer);
    try { project = await api("GET", `/api/projects/${id}?words=1`); } catch (e) { statusBox.textContent = e.message; return; }
    words = project.words || [];
    showStatus(project);
    if (project.status === "ready") {
      editor.classList.remove("hidden");
      drawList();
      const keep = current && project.clips.find(c => c.id === current.id);
      select(keep || project.clips[0]);
    } else {
      editor.classList.add("hidden");
      if (project.status !== "error") pollTimer = setTimeout(load, 2500);
    }
  }

  function badge(c) {
    if (c.status === "done") return el("span", { class: "badge ready", text: "Made" });
    if (c.status === "queued" || c.status === "working") return el("span", { class: "badge working", text: "Making…" });
    if (c.status === "error") return el("span", { class: "badge error", text: "Failed" });
    return null;
  }

  function drawList() {
    listBox.replaceChildren(el("p", { class: "small muted", text: `${project.clips.length} clips, best first` }));
    project.clips.forEach((c, i) => {
      listBox.append(el("button", {
        class: `clip-item${current && current.id === c.id ? " active" : ""}`,
        onclick: () => select(c),
      },
      c.has_thumb ? el("img", { src: `/media/c/${c.id}/thumb`, alt: "", loading: "lazy" }) : el("div", { class: "thumb-empty" }),
      el("div", {},
        el("div", { class: "small muted", text: `#${i + 1} · ${Math.round(c.end - c.start)} s · score ${Math.round(c.score * 100)}` }),
        el("div", { class: "clip-hook", text: c.hook || c.text.slice(0, 80) }),
        badge(c))));
    });
  }

  // snap times to word edges so a clip never starts or ends mid-word
  function snapStart(t) {
    let best = t, gap = Infinity;
    for (const w of words) { const d = Math.abs(w[0] - t); if (d < gap) { gap = d; best = w[0]; } }
    return gap < 3 ? Math.max(0, best - 0.05) : t;
  }
  function snapEnd(t) {
    let best = t, gap = Infinity;
    for (const w of words) { const d = Math.abs(w[1] - t); if (d < gap) { gap = d; best = w[1]; } }
    return gap < 3 ? Math.min(project.duration, best + 0.25) : t;
  }

  function select(c) {
    if (!c) return;
    current = c;
    clearTimeout(renderPoll);
    drawList();
    const tpl = document.getElementById("clip-detail-tpl").content.cloneNode(true);
    detail.replaceChildren(tpl);
    const $ = s => detail.querySelector(s);
    const player = $("#player");
    player.src = `/media/v/${id}#t=${c.start}`;
    let stopAt = null;
    player.addEventListener("timeupdate", () => { if (stopAt !== null && player.currentTime >= stopAt) { player.pause(); stopAt = null; } });
    $("#play-clip").addEventListener("click", () => { player.currentTime = current.start; stopAt = current.end; player.play(); });

    const why = $("#why");
    why.append(el("b", { text: `Why this clip` }), el("ul", {}, (c.reasons || []).map(r => el("li", { text: r }))));

    const start = $("#start"), end = $("#end");
    const fillTimes = () => {
      start.value = current.start.toFixed(1);
      end.value = current.end.toFixed(1);
      $("#clip-times").textContent = `${clock(current.start)} – ${clock(current.end)} · ${(current.end - current.start).toFixed(1)} s`;
    };
    fillTimes();
    const setTimes = async (s, e) => {
      s = snapStart(s); e = snapEnd(e);
      if (e - s < 3) { $("#clip-error").textContent = "A clip has to be at least 3 seconds long."; fillTimes(); return; }
      await save({ start: s, end: e });
      fillTimes();
    };
    start.addEventListener("change", () => setTimes(Number(start.value), current.end));
    end.addEventListener("change", () => setTimes(current.start, Number(end.value)));
    detail.querySelectorAll("[data-nudge]").forEach(b => b.addEventListener("click", () => {
      const [which, d] = b.dataset.nudge.split(":");
      if (which === "start") setTimes(current.start + Number(d), current.end);
      else setTimes(current.start, current.end + Number(d));
    }));
    $("#reset-times").addEventListener("click", () => save({ start: current.suggested_start, end: current.suggested_end }).then(fillTimes));

    const hook = $("#hook"), showHook = $("#show-hook"), style = $("#style"), layout = $("#layout");
    hook.value = c.hook; showHook.checked = c.show_hook; style.value = c.style; layout.value = c.layout;
    hook.addEventListener("change", () => save({ hook: hook.value }));
    showHook.addEventListener("change", () => save({ show_hook: showHook.checked }));
    style.addEventListener("change", () => save({ style: style.value }));
    layout.addEventListener("change", () => save({ layout: layout.value }));

    const postTitle = $("#post-title"), tags = $("#hashtags");
    postTitle.value = c.title; tags.value = c.hashtags;
    postTitle.addEventListener("change", () => save({ title: postTitle.value }));
    tags.addEventListener("change", () => save({ hashtags: tags.value }));
    $("#copy-post").addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(`${postTitle.value}\n\n${tags.value}`); $("#copy-post").textContent = "Copied"; }
      catch (_) { $("#copy-post").textContent = "Select and copy it by hand"; }
    });

    drawCaptions();
    drawOutput();
    $("#render").addEventListener("click", render);
  }

  function drawCaptions() {
    const box = detail.querySelector("#captions");
    box.replaceChildren();
    for (const ch of current.chunks || []) {
      const shown = ch.edited !== null && ch.edited !== undefined ? ch.edited : ch.text;
      const input = el("input", { value: shown, maxlength: 120, "aria-label": `Caption at ${clock(ch.start)}` });
      if (ch.edited !== null && ch.edited !== undefined) input.classList.add("edited");
      input.addEventListener("change", () => {
        const edits = Object.assign({}, current.edits);
        if (input.value.trim() === ch.text) delete edits[String(ch.i)];
        else edits[String(ch.i)] = input.value.trim();
        save({ edits });
      });
      box.append(el("div", { class: "cap-line" }, el("span", { class: "small muted", text: clock(ch.start) }), input));
    }
    if (!(current.chunks || []).length) box.append(el("p", { class: "muted small", text: "No words in this part of the video." }));
  }

  function drawOutput() {
    const out = detail.querySelector("#output");
    const btn = detail.querySelector("#render");
    const state = detail.querySelector("#save-state");
    const busy = current.status === "queued" || current.status === "working";
    btn.disabled = busy;
    btn.textContent = busy ? "Making the clip…" : (current.has_output ? (current.status === "draft" ? "Make it again with changes" : "Make it again") : "Make this clip");
    state.textContent = current.status === "error" ? "" : (current.watermark ? "Free minutes: the clip will carry a small mark." : "");
    detail.querySelector("#clip-error").textContent = current.status === "error" ? (current.error || "The clip couldn't be made.") : "";
    if (current.has_output) {
      out.classList.remove("hidden");
      const v = detail.querySelector("#result");
      const src = `/media/c/${current.id}/video?r=${current.renders}`;
      if (v.getAttribute("src") !== src) v.src = src;
      detail.querySelector("#dl-video").href = `/media/c/${current.id}/video?download=1&r=${current.renders}`;
      detail.querySelector("#dl-srt").href = `/media/c/${current.id}/srt?download=1&r=${current.renders}`;
    } else out.classList.add("hidden");
    if (busy) renderPoll = setTimeout(pollClip, 2000);
  }

  async function pollClip() {
    const id0 = current.id;
    try {
      const p = await api("GET", `/api/projects/${id}?words=1`);
      project = p; words = p.words || words;
      const c = p.clips.find(x => x.id === id0);
      if (c && current.id === id0) { current = c; drawList(); drawOutput(); }
    } catch (_) { renderPoll = setTimeout(pollClip, 4000); }
  }

  async function save(changes) {
    const state = detail.querySelector("#save-state");
    const errBox = detail.querySelector("#clip-error");
    errBox.textContent = "";
    state.textContent = "Saving…";
    try {
      const c = await api("PATCH", `/api/clips/${current.id}`, changes);
      const i = project.clips.findIndex(x => x.id === c.id);
      project.clips[i] = c;
      const timesChanged = c.start !== current.start || c.end !== current.end;
      current = c;
      state.textContent = "Saved";
      if (timesChanged) drawCaptions();
      drawList();
      drawOutput();
    } catch (e) { errBox.textContent = e.message; state.textContent = ""; }
  }

  async function render() {
    const btn = detail.querySelector("#render");
    btn.disabled = true;
    try {
      await api("POST", `/api/clips/${current.id}/render`);
      current.status = "queued";
      drawList();
      drawOutput();
    } catch (e) { detail.querySelector("#clip-error").textContent = e.message; btn.disabled = false; }
  }

  load();
}

const appRoot = document.getElementById("app-page");
if (appRoot) appPage(appRoot);
const projectRoot = document.getElementById("project-page");
if (projectRoot) projectPage(projectRoot);
