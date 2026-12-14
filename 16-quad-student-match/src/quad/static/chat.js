// Polls for new messages and sends without reloading. The page works without it.
(function () {
  const box = document.querySelector(".chat");
  if (!box) return;
  const list = document.getElementById("messages");
  const form = document.getElementById("send");
  const id = box.dataset.match;
  const csrf = box.dataset.csrf;
  const last = () => {
    const items = list.querySelectorAll("li[data-id]");
    return items.length ? items[items.length - 1].dataset.id : 0;
  };
  const add = (m) => {
    if (list.querySelector('li[data-id="' + m.id + '"]')) return;
    const li = document.createElement("li");
    li.className = m.mine ? "mine" : "theirs";
    li.dataset.id = m.id;
    const span = document.createElement("span");
    span.textContent = m.body;
    const time = document.createElement("time");
    time.textContent = m.at;
    li.append(span, time);
    list.append(li);
    li.scrollIntoView({ block: "end" });
  };
  const poll = async () => {
    try {
      const r = await fetch("/api/chat/" + id + "?after=" + last(), { credentials: "same-origin" });
      if (r.ok) (await r.json()).messages.forEach(add);
    } catch (e) { /* offline: try again later */ }
  };
  form.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const body = form.body.value.trim();
    if (!body) return;
    const data = new FormData();
    data.append("body", body);
    const r = await fetch("/api/chat/" + id, { method: "POST", body: data, headers: { "X-CSRF-Token": csrf }, credentials: "same-origin" });
    if (r.ok) { form.body.value = ""; poll(); }
    else { alert((await r.json()).error || "Couldn't send."); }
  });
  setInterval(poll, 4000);
  if (list.lastElementChild) list.lastElementChild.scrollIntoView({ block: "end" });
})();
