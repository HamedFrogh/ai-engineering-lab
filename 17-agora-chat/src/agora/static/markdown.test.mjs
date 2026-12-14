// node --test src/agora/static/markdown.test.mjs  (no packages needed)
import assert from "node:assert/strict";
import test from "node:test";
import { render } from "./markdown.js";

const noScript = (html) => {
  assert.ok(!/<script/i.test(html), html);
  assert.ok(!/\son\w+\s*=/i.test(html.replace(/&[a-z#0-9]+;/g, "")) || !/<[^>]+\son\w+=/i.test(html), html);
  assert.ok(!/href="\s*javascript:/i.test(html), html);
  assert.ok(!/<img/i.test(html), html);
};

test("raw HTML from the model is shown as text, never run", () => {
  for (const evil of [
    "<script>alert(1)</script>",
    '<img src=x onerror="alert(1)">',
    "Hello <b onmouseover=alert(1)>there</b>",
    "**<svg onload=alert(1)>**",
    "| a | b |\n|---|---|\n| <script>x</script> | <iframe> |",
    "> <script>alert(1)</script>",
    "- <img src=x onerror=alert(1)>",
    "# <script>alert(1)</script>",
  ]) {
    const html = render(evil);
    noScript(html);
    assert.ok(html.includes("&lt;"), html);
  }
});

test("links only for http, https and mailto", () => {
  assert.match(render("[ok](https://example.com)"), /<a href="https:\/\/example.com"[^>]*rel="noopener noreferrer nofollow">ok<\/a>/);
  for (const bad of ["[x](javascript:alert(1))", "[x](JaVaScRiPt:alert(1))", "[x](data:text/html,hi)", "[x](vbscript:x)"]) {
    const html = render(bad);
    assert.ok(!html.includes("<a "), html);
  }
  assert.ok(!render('[x](https://a.com" onclick="alert(1))').includes('" onclick'), "quote can't break out");
  assert.match(render("see https://example.com/a?b=1&c=2."), /href="https:\/\/example.com\/a\?b=1&amp;c=2"/);
});

test("code fences are escaped, labelled, and work while still streaming", () => {
  const html = render("```python\nif a < b:\n    print('<b>')\n```");
  assert.match(html, /<span>python<\/span>/);
  assert.ok(html.includes("if a &lt; b:"));
  assert.ok(html.includes("print(&#39;&lt;b&gt;&#39;)"));
  const open = render("Here:\n```js\nconst x = 1;");
  assert.match(open, /<pre><code data-lang="js">const x = 1;<\/code><\/pre>/);
  assert.ok(!render("```\n**not bold**\n```").includes("<strong>"));
  assert.ok(!render('```"><script>\nx\n```').includes("<script>"));
});

test("inline formatting", () => {
  assert.equal(render("**bold** and *it* and `a<b` and ~~gone~~"),
    "<p><strong>bold</strong> and <em>it</em> and <code>a&lt;b</code> and <del>gone</del></p>");
  assert.equal(render("snake_case_name stays"), "<p>snake_case_name stays</p>");
  assert.equal(render("2 * 3 * 4"), "<p>2 * 3 * 4</p>");
  assert.equal(render("`**x**`"), "<p><code>**x**</code></p>");
});

test("headings, lists, tables, quotes, rules", () => {
  assert.equal(render("## Title"), "<h2>Title</h2>");
  assert.equal(render("- a\n- b\n  - c\n- d"), "<ul><li>a</li><li>b<ul><li>c</li></ul></li><li>d</li></ul>");
  assert.equal(render("3. x\n4. y"), '<ol start="3"><li>x</li><li>y</li></ol>');
  assert.match(render("| A | B |\n|:--|--:|\n| 1 | 2 |\n| 3 |"), /<th>A<\/th><th>B<\/th>.*<td>1<\/td><td>2<\/td>.*<td>3<\/td><td><\/td>/s);
  assert.equal(render("> quoted\n> more"), "<blockquote><p>quoted<br>more</p></blockquote>");
  assert.equal(render("a\n\n---\n\nb"), "<p>a</p>\n<hr>\n<p>b</p>");
});

test("handles empty, huge and odd input without throwing", () => {
  assert.equal(render(""), "");
  assert.equal(render(null), "");
  const big = "x ".repeat(200000) + "\n".repeat(1000) + "| a |\n|---|\n".repeat(200);
  const t = Date.now();
  render(big);
  assert.ok(Date.now() - t < 2000, "renders 400 kB in under 2 s");
  render("**".repeat(5000) + "*".repeat(5000) + "_".repeat(5000) + "[".repeat(5000));
});
