// A small, safe Markdown renderer for model answers. Everything is HTML-escaped first, links are only
// allowed for http(s) and mailto, and an unclosed code fence (common while an answer is still streaming)
// is shown as a code block. No raw HTML from the model ever reaches the page.

const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
export function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ESC[c]);
}

function safeUrl(raw) {
  const url = raw.trim();
  if (/^(https?:\/\/|mailto:)/i.test(url)) return url;
  return null;
}

function inline(text) {
  // Pull code spans out first so nothing inside them is formatted.
  const codes = [];
  let s = text.replace(/`([^`\n]+)`/g, (_, c) => {
    codes.push(`<code>${escapeHtml(c)}</code>`);
    return `\u0000${codes.length - 1}\u0000`;
  });
  const links = [];
  s = s.replace(/\[([^\]\n]+)\]\(([^)\s]+)(?:\s+"[^"]*")?\)/g, (m, label, href) => {
    const url = safeUrl(href);
    if (!url) return m;
    links.push(`<a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer nofollow">${formatText(label)}</a>`);
    return `\u0001${links.length - 1}\u0001`;
  });
  s = formatText(s);
  s = s.replace(/\u0001(\d+)\u0001/g, (_, i) => links[Number(i)]);
  s = s.replace(/\u0000(\d+)\u0000/g, (_, i) => codes[Number(i)]);
  return s;
}

function formatText(raw) {
  let s = escapeHtml(raw);
  s = s.replace(/(^|[\s(])(https?:\/\/[^\s<)]+[^\s<).,;:!?'"])/g, (_, pre, url) =>
    `${pre}<a href="${url}" target="_blank" rel="noopener noreferrer nofollow">${url}</a>`);
  s = s.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/__([^_\n]+)__/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^*\w])\*(?=\S)([^*\n]*?\S)\*(?!\w)/g, "$1<em>$2</em>");
  s = s.replace(/(^|[^_\w])_(?=\S)([^_\n]*?\S)_(?!\w)/g, "$1<em>$2</em>");
  s = s.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
  return s;
}

function codeBlock(lang, code) {
  const name = (lang || "").replace(/[^\w+#.-]/g, "").slice(0, 20);
  return (
    `<div class="code"><div class="code-head"><span>${escapeHtml(name || "code")}</span>` +
    `<button type="button" class="copy-code">Copy</button></div>` +
    `<pre><code${name ? ` data-lang="${escapeHtml(name)}"` : ""}>${escapeHtml(code)}</code></pre></div>`
  );
}

function splitRow(line) {
  let s = line.trim();
  if (s.startsWith("|")) s = s.slice(1);
  if (s.endsWith("|")) s = s.slice(0, -1);
  return s.split("|").map((c) => c.trim());
}

const isTableSep = (line) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(line);
const listItem = /^(\s*)([-*+]|\d{1,9}[.)])\s+(.*)$/;

export function render(md) {
  const lines = String(md ?? "").replace(/\r\n?/g, "\n").split("\n");
  const out = [];
  let i = 0;
  let para = [];
  const flush = () => {
    if (para.length) out.push(`<p>${para.map(inline).join("<br>")}</p>`);
    para = [];
  };
  while (i < lines.length) {
    const line = lines[i];
    const fence = line.match(/^\s*(```|~~~)\s*([^`\s]*)\s*$/);
    if (fence) {
      flush();
      const body = [];
      i++;
      while (i < lines.length && !new RegExp(`^\\s*${fence[1]}\\s*$`).test(lines[i])) body.push(lines[i++]);
      i++; // the closing fence, or past the end while still streaming
      out.push(codeBlock(fence[2], body.join("\n")));
      continue;
    }
    if (/^\s*$/.test(line)) {
      flush();
      i++;
      continue;
    }
    const h = line.match(/^(#{1,6})\s+(.*?)\s*#*\s*$/);
    if (h) {
      flush();
      out.push(`<h${h[1].length}>${inline(h[2])}</h${h[1].length}>`);
      i++;
      continue;
    }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
      flush();
      out.push("<hr>");
      i++;
      continue;
    }
    if (line.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) {
      flush();
      const head = splitRow(line);
      const rows = [];
      i += 2;
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) rows.push(splitRow(lines[i++]));
      const th = head.map((c) => `<th>${inline(c)}</th>`).join("");
      const tb = rows.map((r) => `<tr>${head.map((_, k) => `<td>${inline(r[k] ?? "")}</td>`).join("")}</tr>`).join("");
      out.push(`<div class="table"><table><thead><tr>${th}</tr></thead><tbody>${tb}</tbody></table></div>`);
      continue;
    }
    if (/^\s*>/.test(line)) {
      flush();
      const quote = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) quote.push(lines[i++].replace(/^\s*>\s?/, ""));
      out.push(`<blockquote>${render(quote.join("\n"))}</blockquote>`);
      continue;
    }
    if (listItem.test(line)) {
      flush();
      const items = [];
      while (i < lines.length) {
        const m = lines[i].match(listItem);
        if (m) {
          items.push({ indent: m[1].length, ordered: /\d/.test(m[2]), start: parseInt(m[2], 10), text: [m[3]] });
          i++;
        } else if (/^\s{2,}\S/.test(lines[i]) && items.length) {
          items[items.length - 1].text.push(lines[i].trim());
          i++;
        } else break;
      }
      out.push(renderList(items, 0, items.length));
      continue;
    }
    para.push(line);
    i++;
  }
  flush();
  return out.join("\n");
}

function renderList(items, from, to) {
  const base = items[from].indent;
  const ordered = items[from].ordered;
  const start = ordered && items[from].start !== 1 && Number.isFinite(items[from].start) ? ` start="${items[from].start}"` : "";
  let html = ordered ? `<ol${start}>` : "<ul>";
  let k = from;
  while (k < to) {
    const item = items[k];
    let end = k + 1;
    while (end < to && items[end].indent > base) end++;
    html += `<li>${item.text.map(inline).join("<br>")}`;
    if (end > k + 1) html += renderList(items, k + 1, end);
    html += "</li>";
    k = end;
  }
  return html + (ordered ? "</ol>" : "</ul>");
}
