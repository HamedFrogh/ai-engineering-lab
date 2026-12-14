// Tests for the browser's upload queue, run with `node --test tests/js`.
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");

globalThis.document = { querySelector: (sel) => (sel.includes("csrf") ? { content: "token" } : null) };
const { clock, Uploader } = require("../../src/minutes/static/app.js");

// A fake server: stores pieces in order, answers like the real API, and can drop the line on chosen calls.
function server({ dropCalls = [], lostReplies = [] } = {}) {
  const s = { stored: [], calls: 0 };
  globalThis.fetch = async (url, opts) => {
    s.calls += 1;
    if (dropCalls.includes(s.calls)) throw new TypeError("network down");
    const seq = Number(url.split("/").pop());
    let status = 200;
    if (seq === s.stored.length) s.stored.push(opts.body);
    else if (seq > s.stored.length) status = 409;
    const reply = { ok: status === 200, status, json: async () => ({ next_seq: s.stored.length }) };
    if (lostReplies.includes(s.calls)) throw new TypeError("reply lost"); // stored, but the browser never heard
    return reply;
  };
  return s;
}

const blob = (n) => ({ size: 1, n });

test("clock formats times", () => {
  assert.equal(clock(0), "0:00");
  assert.equal(clock(65.9), "1:05");
  assert.equal(clock(3725), "1:02:05");
});

test("pieces arrive once and in order", async () => {
  const s = server();
  const u = new Uploader("n", () => {});
  for (let i = 0; i < 5; i++) u.push(blob(i));
  await u.flush(5000);
  assert.deepEqual(s.stored.map((b) => b.n), [0, 1, 2, 3, 4]);
});

test("a lost reply is not sent twice into the recording", async () => {
  const s = server({ lostReplies: [2] });
  const statuses = [];
  const u = new Uploader("n", (m) => statuses.push(m));
  for (let i = 0; i < 3; i++) u.push(blob(i));
  await u.flush(10000);
  assert.deepEqual(s.stored.map((b) => b.n), [0, 1, 2]);
  assert.ok(statuses.some((m) => m.startsWith("Connection lost")));
  assert.ok(statuses.some((m) => m.startsWith("Connected again")));
});

test("a dropped connection keeps the audio and sends it later", async () => {
  const s = server({ dropCalls: [1] });
  const u = new Uploader("n", () => {});
  u.push(blob(0));
  u.push(blob(1));
  await u.flush(10000);
  assert.deepEqual(s.stored.map((b) => b.n), [0, 1]);
});

test("the server refusing the recording stops it with a message", async () => {
  globalThis.fetch = async () => ({ ok: false, status: 404, json: async () => ({ error: "Not found." }) });
  const shown = [];
  const u = new Uploader("n", (m, fatal) => shown.push([m, fatal]));
  u.push(blob(0));
  await assert.rejects(u.flush(3000), /Not found/);
  assert.deepEqual(shown.at(-1), ["Not found.", true]);
});
