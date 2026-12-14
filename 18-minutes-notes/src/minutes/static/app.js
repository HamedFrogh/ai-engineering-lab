// Minutes: the recorder, the uploader, the notes list and the note page.
// Everything the server sends is put on the page with textContent, never as HTML.
"use strict";

const CSRF = document.querySelector('meta[name="csrf-token"]').content;
const $ = (sel, root = document) => root.querySelector(sel);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
}

function clock(seconds) {
  const s = Math.max(0, Math.floor(seconds || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = String(s % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

async function api(method, url, body) {
  const opts = { method, headers: { "x-csrf-token": CSRF } };
  if (body !== undefined) {
    opts.headers["content-type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const r = await fetch(url, opts);
  let data = {};
  try {
    data = await r.json();
  } catch (_) {
    /* not JSON */
  }
  if (r.status === 401) location.href = "/login";
  if (!r.ok) throw new Error(data.error || `Something went wrong (${r.status}).`);
  return data;
}

// ---------------------------------------------------------------- recording
// The browser records in 5-second pieces and sends each one as soon as it's ready, numbered, so nothing is lost if
// the connection drops: unsent pieces stay in memory and are retried, and the server ignores a piece it already has.

const MIME_TYPES = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];

class Uploader {
  constructor(noteId, onStatus) {
    this.id = noteId;
    this.seq = 0;
    this.queue = [];
    this.sending = false;
    this.failures = 0;
    this.fatal = null;
    this.onStatus = onStatus;
  }

  push(blob) {
    if (!blob || !blob.size) return;
    this.queue.push({ seq: this.seq++, blob });
    this.pump();
  }

  async pump() {
    if (this.sending || this.fatal) return;
    this.sending = true;
    while (this.queue.length && !this.fatal) {
      const item = this.queue[0];
      try {
        const r = await fetch(`/api/notes/${this.id}/chunks/${item.seq}`, {
          method: "PUT",
          headers: { "x-csrf-token": CSRF, "content-type": "application/octet-stream" },
          body: item.blob,
        });
        const data = await r.json().catch(() => ({}));
        if (r.ok || (r.status === 409 && data.next_seq !== undefined)) {
          this.queue = this.queue.filter((q) => q.seq >= data.next_seq);
          if (this.queue.length && this.queue[0].seq !== data.next_seq) {
            this.fatal = "A piece of the recording went missing. Stop and start a new one.";
          }
          if (this.failures) this.onStatus("Connected again. Everyone here knows they're being recorded.");
          this.failures = 0;
          continue;
        }
        if ([401, 403, 404, 409, 413].includes(r.status)) {
          this.fatal = data.error || "The recording can't continue.";
          break;
        }
        throw new Error(`HTTP ${r.status}`);
      } catch (_) {
        this.failures += 1;
        this.onStatus(`Connection lost. The audio is kept on this device and sent when you're back online (${this.queue.length} pieces waiting).`);
        await sleep(Math.min(30000, 1000 * 2 ** Math.min(this.failures, 5)));
      }
    }
    this.sending = false;
    if (this.fatal) this.onStatus(this.fatal, true);
  }

  async flush(timeoutMs = 120000) {
    const end = Date.now() + timeoutMs;
    while ((this.queue.length || this.sending) && !this.fatal && Date.now() < end) {
      if (!this.sending) this.pump();
      await sleep(200);
    }
    if (this.fatal) throw new Error(this.fatal);
    if (this.queue.length) throw new Error("Some audio is still waiting to be sent. Check your connection and press Stop again.");
  }
}

class Recorder {
  constructor(ui) {
    this.ui = ui;
    this.state = "idle";
  }

  async start(options) {
    if (!navigator.mediaDevices || !window.MediaRecorder) {
      throw new Error("This browser can't record audio. Try Chrome, Firefox or Safari, or upload a file instead.");
    }
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const note = await api("POST", "/api/notes", { consent: true, ...options });
    this.uploader = new Uploader(note.id, (msg, bad) => this.ui.status(msg, bad));
    const mimeType = MIME_TYPES.find((t) => MediaRecorder.isTypeSupported(t));
    this.media = new MediaRecorder(this.stream, mimeType ? { mimeType, audioBitsPerSecond: 32000 } : {});
    this.media.addEventListener("dataavailable", (e) => this.uploader.push(e.data));
    this.stopped = new Promise((r) => this.media.addEventListener("stop", r, { once: true }));
    this.media.start(5000);
    this.state = "recording";
    this.elapsed = 0;
    this.since = performance.now();
    this.meter();
    try {
      this.wake = await navigator.wakeLock?.request("screen");
    } catch (_) {
      /* not allowed: fine */
    }
    return note.id;
  }

  seconds() {
    return this.elapsed + (this.state === "recording" ? (performance.now() - this.since) / 1000 : 0);
  }

  pause() {
    if (this.state === "recording") {
      this.media.pause();
      this.elapsed = this.seconds();
      this.state = "paused";
    } else if (this.state === "paused") {
      this.media.resume();
      this.since = performance.now();
      this.state = "recording";
    }
    return this.state;
  }

  meter() {
    try {
      this.ctx = new AudioContext();
      const analyser = this.ctx.createAnalyser();
      analyser.fftSize = 512;
      this.ctx.createMediaStreamSource(this.stream).connect(analyser);
      const buf = new Uint8Array(analyser.fftSize);
      const draw = () => {
        if (this.state === "idle") return;
        analyser.getByteTimeDomainData(buf);
        let sum = 0;
        for (const v of buf) sum += ((v - 128) / 128) ** 2;
        const level = this.state === "paused" ? 0 : Math.min(1, Math.sqrt(sum / buf.length) * 4);
        this.ui.level(level, this.seconds());
        requestAnimationFrame(draw);
      };
      draw();
    } catch (_) {
      /* the meter is only a nicety */
    }
  }

  release() {
    this.state = "idle";
    this.stream?.getTracks().forEach((t) => t.stop());
    this.ctx?.close().catch(() => {});
    this.wake?.release().catch(() => {});
  }

  async stop() {
    if (this.media.state !== "inactive") this.media.stop();
    await this.stopped;
    this.release();
    await this.uploader.flush();
    await api("POST", `/api/notes/${this.uploader.id}/finish`);
    return this.uploader.id;
  }

  async discard() {
    this.uploader.fatal = "discarded";
    if (this.media.state !== "inactive") this.media.stop();
    this.release();
    await api("DELETE", `/api/notes/${this.uploader.id}`).catch(() => {});
  }
}

// ---------------------------------------------------------------- the notes page

const STATUS_TEXT = {
  recording: "Recording",
  uploading: "Uploading",
  queued: "Waiting",
  working: "Working",
  done: "",
  error: "Failed",
};

function initHome() {
  const recorderBox = $("#recorder");
  const consent = $("#consent");
  let mode = "record";
  let recorder = null;

  const ui = {
    status(msg, bad) {
      $("#rec-status").textContent = msg;
      $("#rec-status").className = bad ? "error" : "muted";
    },
    level(level, seconds) {
      $("#rec-level").style.width = `${Math.round(level * 100)}%`;
      $("#rec-time").textContent = clock(seconds);
    },
  };

  function openConsent(which) {
    mode = which;
    $("#consent-title").textContent = which === "record" ? "Before you record" : "Upload a recording";
    $("#consent-go").textContent = which === "record" ? "Start recording" : "Upload";
    $("#upload-fields").hidden = which !== "upload";
    $("#upload-file").required = which === "upload";
    $("#consent-error").hidden = true;
    $("#upload-progress").hidden = true;
    $("#consent-check").checked = false;
    consent.showModal();
  }

  function showError(msg) {
    $("#consent-error").textContent = msg;
    $("#consent-error").hidden = false;
  }

  $("#record-start").addEventListener("click", () => openConsent("record"));
  $("#upload-start").addEventListener("click", () => openConsent("upload"));
  $("#consent-cancel").addEventListener("click", () => consent.close());

  $("#consent-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!$("#consent-check").checked) return showError("Tick the box to confirm everyone knows and agrees.");
    const options = {
      title: $("#consent-title-input").value,
      language: $("#consent-lang").value,
      keep_audio: $("#consent-keep").checked,
    };
    $("#consent-go").disabled = true;
    try {
      if (mode === "record") {
        recorder = new Recorder(ui);
        await recorder.start(options);
        consent.close();
        recorderBox.hidden = false;
        $("#record-start").disabled = true;
        ui.status("Everyone here knows they're being recorded.");
      } else {
        const file = $("#upload-file").files[0];
        if (!file) throw new Error("Choose a file.");
        const id = await uploadFile(file, options);
        location.href = `/notes/${id}`;
      }
    } catch (err) {
      recorder?.release();
      recorder = null;
      showError(err.name === "NotAllowedError" ? "The browser wasn't allowed to use the microphone." : err.message);
    } finally {
      $("#consent-go").disabled = false;
    }
  });

  function uploadFile(file, options) {
    return new Promise((resolve, reject) => {
      const form = new FormData();
      form.append("file", file);
      form.append("consent", "1");
      form.append("title", options.title);
      form.append("language", options.language);
      form.append("keep_audio", options.keep_audio ? "1" : "");
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/notes/upload");
      xhr.setRequestHeader("x-csrf-token", CSRF);
      const bar = $("#upload-progress");
      bar.hidden = false;
      xhr.upload.addEventListener("progress", (e) => {
        if (e.lengthComputable) bar.value = (100 * e.loaded) / e.total;
      });
      xhr.addEventListener("load", () => {
        let data = {};
        try {
          data = JSON.parse(xhr.responseText);
        } catch (_) {
          /* not JSON */
        }
        if (xhr.status === 200) resolve(data.id);
        else reject(new Error(data.error || `Upload failed (${xhr.status}).`));
      });
      xhr.addEventListener("error", () => reject(new Error("The upload failed. Check your connection and try again.")));
      xhr.send(form);
    });
  }

  $("#rec-pause").addEventListener("click", () => {
    const state = recorder.pause();
    $("#rec-pause").textContent = state === "paused" ? "Resume" : "Pause";
    recorderBox.classList.toggle("paused", state === "paused");
    ui.status(state === "paused" ? "Paused." : "Everyone here knows they're being recorded.");
  });

  $("#rec-stop").addEventListener("click", async () => {
    $("#rec-stop").disabled = true;
    ui.status("Sending the last of the audio…");
    try {
      const id = await recorder.stop();
      recorder = null;
      location.href = `/notes/${id}`;
    } catch (err) {
      ui.status(err.message, true);
      $("#rec-stop").disabled = false;
    }
  });

  $("#rec-cancel").addEventListener("click", async () => {
    if (!confirm("Discard this recording? It can't be brought back.")) return;
    await recorder.discard();
    recorder = null;
    recorderBox.hidden = true;
    $("#record-start").disabled = false;
    loadNotes();
  });

  window.addEventListener("beforeunload", (e) => {
    if (recorder && recorder.state !== "idle") {
      e.preventDefault();
      e.returnValue = "";
    }
  });

  // the list
  let query = "";
  let timer = null;
  async function loadNotes() {
    clearTimeout(timer);
    let data;
    try {
      data = await api("GET", `/api/notes?q=${encodeURIComponent(query)}`);
    } catch (_) {
      timer = setTimeout(loadNotes, 10000);
      return;
    }
    const list = $("#notes");
    list.replaceChildren(
      ...data.notes.map((n) => {
        const when = new Date(n.created_at + "Z").toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
        const meta = [when, n.duration ? clock(n.duration) : null].filter(Boolean).join(" · ");
        const badge = STATUS_TEXT[n.status] ? el("span", { class: `badge ${n.status}`, text: n.status === "working" && n.stage ? n.stage : STATUS_TEXT[n.status] }) : null;
        const match = n.match ? el("p", { class: "match", text: `${clock(n.match.at)} … ${n.match.text}` }) : null;
        return el("li", {}, el("a", { href: `/notes/${n.id}` }, el("strong", { text: n.title }), " ", badge, el("p", { class: "muted", text: meta }), match));
      }),
    );
    $("#empty").hidden = data.notes.length > 0 || query !== "";
    const u = data.usage;
    $("#usage").textContent = `Today: ${u.minutes_today} of ${u.minutes_per_day} audio minutes used · up to ${u.max_minutes_per_note} minutes a note.`;
    if (data.notes.some((n) => ["queued", "working", "uploading"].includes(n.status))) timer = setTimeout(loadNotes, 4000);
  }
  let debounce;
  $("#search").addEventListener("input", (e) => {
    clearTimeout(debounce);
    debounce = setTimeout(() => {
      query = e.target.value.trim();
      loadNotes();
    }, 250);
  });
  loadNotes();
  initSettings();
}

function initSettings() {
  const dialog = $("#settings");
  const msg = $("#settings-msg");
  $("#settings-open").addEventListener("click", () => dialog.showModal());
  $("#pw-save").addEventListener("click", async () => {
    try {
      await api("POST", "/api/password", { old: $("#pw-old").value, new: $("#pw-new").value });
      msg.textContent = "Password changed.";
    } catch (e) {
      msg.textContent = e.message;
    }
  });
  $("#del-go").addEventListener("click", async () => {
    if (!confirm("Delete your account and every note? This can't be undone.")) return;
    try {
      await api("POST", "/api/delete-account", { confirm: $("#del-confirm").value });
      location.href = "/signup";
    } catch (e) {
      msg.textContent = e.message;
    }
  });
}

// ---------------------------------------------------------------- one note

function initNote() {
  const root = $("#note");
  const id = root.dataset.id;
  const player = $("#player");
  let note = null;
  let shown = null;

  function seek(at) {
    const row = [...document.querySelectorAll("#transcript li")].reverse().find((li) => Number(li.dataset.start) <= at + 0.01);
    if (row) {
      row.scrollIntoView({ behavior: "smooth", block: "center" });
      row.classList.add("flash");
      setTimeout(() => row.classList.remove("flash"), 1500);
    }
    if (note?.has_audio) {
      player.currentTime = at;
      player.play().catch(() => {});
    }
  }

  const stamp = (at) => el("button", { type: "button", class: "stamp", text: clock(at), onclick: () => seek(at) });

  function fill(sectionId, items, render) {
    const box = $(sectionId);
    box.hidden = !items || !items.length;
    $("ul", box).replaceChildren(...(items || []).map((it) => el("li", {}, ...render(it))));
  }

  function render() {
    const s = note.summary;
    $("#title").textContent = note.title;
    document.title = `${note.title} · ${document.title.split(" · ").pop()}`;
    const when = new Date(note.created_at + "Z").toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
    const bits = [when, note.duration ? clock(note.duration) : null, note.source === "record" ? "recorded here" : "uploaded"];
    if (note.status === "done") bits.push(`transcribed by ${note.transcriber}`, `summary by ${note.summarizer}`);
    $("#meta").textContent = bits.filter(Boolean).join(" · ");

    const busy = ["recording", "uploading", "queued", "working"].includes(note.status);
    $("#progress").hidden = !busy;
    $("#stage").textContent = note.status === "recording" ? "The recording hasn't been finished yet." : note.stage || "Waiting to start…";
    $("#bar").value = note.progress || 0;
    $("#failed").hidden = note.status !== "error";
    $("#error").textContent = note.error || "";
    $("#done").hidden = note.status !== "done";
    if (note.status !== "done" || shown === "done") return;
    shown = "done";

    if (note.has_audio) {
      player.src = `/api/notes/${id}/audio`;
      player.hidden = false;
    }
    $("#overview").textContent = s.overview || "";
    $("#truncated").hidden = !s.truncated_at_minutes;
    $("#truncated").textContent = s.truncated_at_minutes ? `Only the first ${s.truncated_at_minutes} minutes were transcribed.` : "";
    $("#fallback").hidden = !s.fallback_reason;
    $("#fallback").textContent = s.fallback_reason ? `The AI summary wasn't available (${s.fallback_reason}), so this summary was made on the server without AI.` : "";
    fill("#s-actions", s.action_items, (a) => [
      stamp(a.at),
      " ",
      a.owner ? el("strong", { text: `${a.owner}: ` }) : null,
      a.task,
      a.due ? el("span", { class: "due", text: ` (due ${a.due})` }) : null,
    ]);
    fill("#s-decisions", s.decisions, (d) => [stamp(d.at), " ", d.text]);
    fill("#s-points", s.key_points, (p) => [stamp(p.at), " ", p.text]);
    fill("#s-questions", s.questions, (q) => [stamp(q.at), " ", q.text]);

    const list = $("#transcript");
    list.replaceChildren(
      ...note.segments.map((g) => el("li", { "data-start": g.start, "data-end": g.end }, stamp(g.start), el("span", { class: "text", text: g.text }))),
    );
    if (!note.segments.length) list.replaceChildren(el("li", { class: "muted", text: "No speech was found in this recording." }));
  }

  async function poll() {
    try {
      note = await api("GET", `/api/notes/${id}`);
      render();
    } catch (_) {
      /* try again below */
    }
    if (!note || !["done", "error"].includes(note.status)) setTimeout(poll, 2000);
  }

  // find in transcript, with the matches marked
  $("#find").addEventListener("input", (e) => {
    const q = e.target.value.trim().toLowerCase();
    let hits = 0;
    let first = null;
    for (const li of document.querySelectorAll("#transcript li[data-start]")) {
      const span = $(".text", li);
      const text = span.textContent;
      if (!q) {
        span.replaceChildren(text);
        li.hidden = false;
        continue;
      }
      const parts = [];
      let from = 0;
      let at = text.toLowerCase().indexOf(q);
      if (at === -1) {
        span.replaceChildren(text);
        li.hidden = true;
        continue;
      }
      while (at !== -1) {
        parts.push(text.slice(from, at), el("mark", { text: text.slice(at, at + q.length) }));
        hits += 1;
        from = at + q.length;
        at = text.toLowerCase().indexOf(q, from);
      }
      parts.push(text.slice(from));
      span.replaceChildren(...parts);
      li.hidden = false;
      first = first || li;
    }
    $("#find-count").textContent = q ? `${hits} match${hits === 1 ? "" : "es"}` : "";
  });

  player.addEventListener("timeupdate", () => {
    const t = player.currentTime;
    for (const li of document.querySelectorAll("#transcript li[data-start]")) {
      li.classList.toggle("now", Number(li.dataset.start) <= t && t < Number(li.dataset.end));
    }
  });

  $("#rename").addEventListener("click", async () => {
    const title = prompt("New title", note?.title || "");
    if (!title) return;
    try {
      await api("PATCH", `/api/notes/${id}`, { title });
      note.title = title.trim();
      $("#title").textContent = note.title;
    } catch (e) {
      alert(e.message);
    }
  });
  $("#delete").addEventListener("click", async () => {
    if (!confirm("Delete this note, its transcript and any audio? This can't be undone.")) return;
    await api("DELETE", `/api/notes/${id}`).catch(() => {});
    location.href = "/";
  });
  async function again(summaryOnly) {
    try {
      await api("POST", `/api/notes/${id}/retry`, { summary_only: summaryOnly });
      shown = null;
      poll();
    } catch (e) {
      alert(e.message);
    }
  }
  $("#retry").addEventListener("click", () => again(false));
  $("#resummarize").addEventListener("click", () => again(true));
  poll();
}

if ($("#home")) initHome();
if ($("#note")) initNote();

if (typeof module !== "undefined") module.exports = { clock, Uploader };
