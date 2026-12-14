# Agora: a ChatGPT-style chat site that runs on free AI models

**Live demo:** https://agora-chat-c578.onrender.com : create an account and chat. With no key it answers with the offline demo model (`AGORA_DEMO_MODEL=1`), which only echoes; add `GEMINI_API_KEY` (or `OPENROUTER_API_KEY`) in Render for real answers. Accounts and chats are wiped when the server restarts unless `DATABASE_URL` points at a Postgres database. It runs on Render's free plan, which sleeps when nobody uses it, so the first visit after a quiet spell can take up to a minute.

Agora is a chat website in the style of ChatGPT or Claude: a sidebar of saved conversations, answers that stream in
word by word, Markdown and code blocks with a Copy button, files and pictures in the question, and a model picker.
The difference is that every model behind it is free: Google Gemini's free tier, the free models on OpenRouter,
and local models through Ollama. It costs nothing to run.

Free models come with a catch. Each provider gives a small quota (a few requests a minute, a few dozen or a few
hundred a day), models get busy, hang, or stop halfway, and some cannot read images. A site that just forwards
questions works for one person and falls over the moment a class or an office uses it together. So most of the
work here is in what happens around the model:

- **Fallback.** If the chosen model is busy, slow to start or broken, the question moves to the next free model,
  and the reply says which one answered. A model that answered "too many requests" is left alone for a short while.
- **Quota protection.** The site counts its own requests to each provider per minute and per day and never goes
  over the cap you set, so one busy afternoon cannot burn the whole day's free quota or get the key blocked.
- **Fair shares.** Each person has a limit on messages per minute, messages per day and tokens per day, so one
  person cannot use up everyone's share.
- **Honest errors.** When every model is out, people get a plain "all the free models are busy, wait a minute"
  message, never a made-up answer. An answer that breaks off is kept and marked as cut off.
- **Long chats.** Older turns are left out to fit the model's context window, newest first, so a long chat keeps
  working instead of failing.
- **Pictures only where they work.** A question with a picture only goes to models that can see it.
- **Stop.** Pressing Stop ends the answer upstream and saves what arrived.

## Features

- Sign up with email and password (optional invite code, or closed sign-up), sessions with CSRF protection
- Conversations: sidebar, search (titles and text), rename, delete, export to Markdown
- Streaming answers, Stop, regenerate, edit the last question
- Markdown rendering that escapes everything first (no HTML from the model ever runs), tables, lists, code blocks
- Attach pictures (PNG, JPEG, WebP, GIF), PDFs (text is read out) and text or code files, by button, paste or drag
- Model picker: "Auto (best free model available)" or a specific model; the list of OpenRouter free models is read
  live from OpenRouter
- Settings: usage today against your limits, change password, delete account
- Admin page: users, disable or enable, per-person daily limit, provider usage against caps
- Light and dark mode, phone layout with a drawer sidebar
- Strict Content Security Policy (no inline scripts or styles), `/metrics` for Prometheus behind a secret
- An offline demo model so the site can be tried with no keys at all

## Results

`agora loadtest` starts the site and a fake upstream that speaks the real Gemini, OpenRouter and Ollama wire formats
and fails on purpose (15% "429 too many requests" and 3% hangs on Gemini, 10% "503" and 4% answers that break off
on OpenRouter, some errors on Ollama). Then 40 simulated people sign up and chat at the same time. Every number
below is checked against the fake upstream's own log, not the site's. From [artifacts/report.md](artifacts/report.md):

| Check | Result |
|---|---|
| Questions sent at once | 240 from 40 people, 39 with a picture |
| Answered | 233; 205 of them only because fallback moved to another model |
| Cut off mid-answer (kept and marked) / clear "busy" message | 4 / 3 |
| Server errors / answers that never ended | 0 / 0 |
| Time to first word | p50 621 ms, p95 1,029 ms |
| Stored answer equals streamed answer | 240 of 240 |
| Answer went to the person who asked | 233 of 233 |
| Provider caps exceeded (per minute and per day) | **0** |
| Pictures sent to a model that can't see | **0** |
| Requests mixing two people's chats | **0** |
| Very long chat sent past the model's context budget | **0** times |
| Stop pressed mid-answer, partial answer saved | 8 of 8 |
| Burst of 12 messages against a limit of 6 a minute | 6 accepted, 6 refused |
| Attempts to read, rename, delete or reuse someone else's chats and files | 144 tried, **0** worked |
| Every model out (quota used up, local model down) | 5 of 5 got a clear "busy" message |

The same test also runs on Postgres in CI. The time-to-first-word gate is 2 s at p95: the test waits 1 s for a
first word before moving on, so a question rescued from a hung model always starts after at least 1 s.

Tests also cover each provider against its fake server, the context builder, file reading (including a hand-built
PDF), fallback, caps, limits, Stop, regenerate and edit, every web route, and a planted bug: when both guards that
keep pictures away from blind models are switched off, the load test catches it.

## Run it

```bash
pip install -e ".[dev]"
AGORA_DEV=1 agora serve          # http://localhost:8000, with the offline demo model
pytest                            # tests
node --test src/agora/static/markdown.test.mjs
agora loadtest --check            # 40 people against failing fake providers
```

To use real free models, add one or more keys:

```bash
export AGORA_SECRET_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
export GEMINI_API_KEY=...         # free key from Google AI Studio
export OPENROUTER_API_KEY=...     # free OpenRouter account; only free models are listed
export OLLAMA_URL=http://localhost:11434   # optional, models on your own machine
agora models                      # shows which models this setup can use
agora serve
```

## Settings

| Variable | What it does |
|---|---|
| `AGORA_SECRET_KEY` | Required outside dev mode; also the Bearer token for `/metrics` and `/admin/maintenance` |
| `DATABASE_URL` | SQLite file (default) or Postgres (`postgres://...` works) |
| `AGORA_ADMIN_EMAILS` | Comma-separated emails that get the admin page |
| `AGORA_INVITE_CODE` / `AGORA_SIGNUP=closed` | Limit who can sign up |
| `GEMINI_API_KEY`, `GEMINI_MODELS` | Gemini free tier and which models to offer |
| `OPENROUTER_API_KEY`, `OPENROUTER_MODELS` | OpenRouter; leave the list empty to use every free model it lists |
| `OLLAMA_URL`, `OLLAMA_MODELS` | Local models; leave the list empty to use every model installed |
| `GEMINI_RPM_CAP`, `GEMINI_DAILY_CAP` (and `OPENROUTER_`, `OLLAMA_`) | The site never sends more than this to the provider |
| `AGORA_USER_RPM`, `AGORA_USER_DAILY_MESSAGES`, `AGORA_USER_DAILY_TOKENS` | Each person's share |
| `AGORA_SYSTEM_PROMPT`, `AGORA_SITE_NAME` | The assistant's instructions and the site's name |
| `AGORA_DEMO_MODEL=1` | Offer the offline demo model (on by default in dev mode) |

Set the provider caps a little under each provider's published free limits, which change from time to time.

## Deploy on Render (free tier)

1. New Web Service from this repository, root directory `17-agora-chat`, runtime Docker (the Dockerfile is here).
2. Add `AGORA_SECRET_KEY`, at least one model key, and `AGORA_ADMIN_EMAILS`.
3. Render's free web service loses its disk when it restarts or sleeps, so point `DATABASE_URL` at a free Postgres
   (Render's free Postgres, which expires after 30 days, or another free Postgres host) to keep accounts and chats.
4. Free services sleep after a quiet spell and take a while to wake; a keep-alive ping to `/healthz` helps.

## Business case

**The problem people pay for.** ChatGPT Plus and Claude Pro cost about $20 a month per person, which is a lot for a
school, a language centre, a small company or students in Kazakhstan and Central Asia. The free consumer apps are
personal accounts: an organisation cannot give them to a group, set limits, see usage, keep chats in its own
database, or brand them.

**Who would pay.**

- Schools, learning centres and university departments that want a shared AI assistant for students, with limits
  and an admin.
- Small companies that want an internal assistant on their own server, with a system prompt that knows their
  products and tone.
- Agencies and freelancers who sell "your own branded AI chat" to clients.

**How to earn.**

- Setup for an organisation: install, brand, set the system prompt and limits, connect free keys: about
  100,000 to 200,000 tenge one time.
- Hosting and support: 15,000 to 30,000 tenge a month per organisation.
- Paid add-ons later: Russian and Kazakh interface, single sign-on, document search over the client's files, a
  paid model for heavy users at cost plus margin.
- As a freelancer: list "private AI chat for your team" on Upwork, Fiverr or Kwork, using this repository as the demo.

**First customers.** Private schools and language centres in Almaty and Astana, IT courses, coworking spaces, and
small companies already using ChatGPT on personal accounts.

**Competitors.** ChatGPT, Gemini and Claude free apps (free but personal, no admin), Open WebUI and LibreChat (open
source and powerful, but heavier to set up and with no quota protection for free tiers by default), Poe and the
OpenRouter chat (consumer products). Agora's angle is small, cheap to host, and built so that free quotas survive
real group use.

**Risks.** Free tiers change and can shrink; some free models may use prompts to improve their products, so tell
customers not to paste private data (the privacy page says this); check each provider's terms before charging for a
service built on its free tier; and heavy users will eventually need a paid model.

## What was not tested for real

- No real Gemini, OpenRouter or Ollama server was called. All providers were tested against fake servers written
  from the public API formats. Run `agora models` with real keys before relying on it.
- The browser interface (app.js, layout, phone drawer, drag and drop, paste) was not opened in a real browser here;
  only the Markdown renderer has automated tests, and the script was checked to parse.
- No real people used it, and the Render deploy steps were not run.
- The Docker image is built and started in CI, not on a real host.
- The provider caps in the settings are examples; real free limits differ by model and change over time.

## Layout

```
src/agora/
  web.py           routes, streaming responses, security headers
  chat.py          the answer loop: fallback, pauses, caps, cut-off answers, Stop
  catalog.py       which models exist and the order to try them
  providers/       Gemini, OpenRouter, Ollama, demo
  context.py       fits the chat into the model's context window
  files.py         pictures, PDFs and text files
  store.py, db.py  accounts, chats, files, usage (SQLite or Postgres)
  quota.py         sliding-window limits stored in the database
  fakes.py         fake upstream speaking the real wire formats, with failures
  loadtest.py      40 people at once; report.py turns it into gates
  templates/, static/   the website
tests/             51 tests
artifacts/         the committed load-test report
```
