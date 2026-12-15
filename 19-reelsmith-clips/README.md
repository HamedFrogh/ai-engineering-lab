# Reelsmith: long talking videos into captioned vertical clips

Upload a podcast, webinar, lesson or talk and get the 3 to 12 moments most worth posting as
TikTok, Reels or Shorts: cut to 15-60 seconds, reframed to 9:16 so the speaker stays in the
middle, with big word-by-word captions and a hook line on screen. Change the words, trim the
start and end, pick a caption style, render, download. Paid by the minute of video uploaded,
with Kaspi and international payments confirmed by hand, so it can start earning in Kazakhstan
without Stripe.

**Live demo:** https://reelsmith-clips.onrender.com (demo mode: videos up to 6 minutes, small fast renders, a
built-in sample video. The free server is slow; see [Deploy](#deploy-on-render)).

It is built to be sold two ways at once: as a **done-for-you clipping service** (you run the
tool, clients pay per clip or per month) and as a **self-serve site** (people buy minutes).
The [business case](#business-case) has the evidence, prices and the first ten customers.

## Features

- **Clip picking without AI costs.** Every sentence window of 15-60 s is scored on hook
  (questions, numbers, "the mistake", "секрет"), whether it stands on its own, payoff, pace,
  story and energy, minus filler, dead air and sagging endings, then the best non-overlapping
  ones are kept. A clip that finishes one point and starts the next is marked down, so two
  stories back to back become two clips. Word lists for English and Russian; other languages (Dari/Persian, Kazakh,
  Turkish, German, French, Spanish) use the language-free signals only.
- **Optional AI second opinion.** With a free Gemini key, the top candidates are re-ranked and
  each gets a title, hook and hashtags. Its score is blended with the local one, never trusted
  alone, and any error, timeout or quota limit falls back to the local ranking.
- **Speech to words** with local faster-whisper (free, any language Whisper knows), or skip it
  by uploading the video's own .srt/.vtt captions, which is instant.
- **9:16 framing that follows the speaker.** A small face detector (YuNet, 230 KB) samples the
  video, splits it into shots and keeps a steady crop on the speaker in each; screen recordings
  and wide group shots use a blurred-background "fit" layout. Audio-only podcasts get
  captions on a dark background.
- **Captions people actually use on Shorts:** 4 styles (bold with the spoken word in yellow,
  clean white, black box, pop), a few words at a time, burned in with libass, plus a downloadable .srt. Every word can be
  edited before rendering.
- **Editor:** preview each clip in the browser, move its start and end (captions follow),
  change the hook, title, layout and style, render again, download MP4, SRT or thumbnail.
- **Minutes and payments:** 15 free minutes at sign-up (clips carry a small "Made with
  Reelsmith" mark), packs of 120/600/2000 minutes. A buyer creates an order with a reference
  like RS-7K2Q9M, pays by Kaspi transfer or an international method you choose, and you mark it
  paid on the admin page; minutes arrive at once. Whole minutes are charged on upload and
  refunded automatically if the video can't be processed.
- **A real website:** sign-up and sign-in (scrypt passwords, CSRF on every form, rate limits),
  account page with password change and account deletion, terms and privacy pages, admin page
  (orders, people, revenue, grant minutes, disable accounts), Prometheus metrics, health check.
  Each person only ever sees their own videos; uploads and renders are deleted after 14 days.
- **Background workers** with leases: a worker that crashes mid-job has its job picked up by
  another; a job that fails three times is refunded. Runs on SQLite (one server) or Postgres
  (row locks on balances, `SKIP LOCKED` job claiming).

## Results

**Clip picking** ([artifacts/eval.md](artifacts/eval.md)): 200 generated talks per language,
each with 3 to 5 known highlights hidden among rambling stretches, some of which use hook words
on purpose to fool it.

| Language | Picked clips on a highlight | Highlights found | Best clip on a highlight | Random windows |
|---|---|---|---|---|
| English | 100% | 100% | 100% | 13% |
| Russian | 98% | 100% | 98% | 13% |

Without the word lists (what Dari or Kazakh videos get) it still lands 79-83% of clips on a
highlight. CI fails if any language drops below 80% precision, 75% recall or 2.5x random.

**Load test** ([artifacts/loadtest.md](artifacts/loadtest.md)): 16 people sign up and each
upload three 5.5-minute videos at the same moment with 15 free minutes (room for two), while
3 workers run and a fourth dies holding a job.

| | |
|---|---|
| Uploads accepted / refused for minutes | 32 / 16 (exactly as expected) |
| Balances that don't add up, or below zero | 0 |
| Other errors | 0 |
| Dead worker's job finished by another | yes |
| Clips rendered | 32 of 32 |
| Upload time p95 (includes reading the video) | 2.8 s |
| Page time p95 while workers render | 19 ms |

The same test runs on Postgres in CI. A test in the suite fires 10 uploads at once at an
account with room for 7 and checks that exactly 7 get in.

**Real speech** (CI job `real-speech`): talks spoken by espeak-ng with planted highlights are
heard by faster-whisper and must come out under 25% word errors with the clip picker still
finding the highlights. The demo video on the site is made the same way.

**77 tests** cover charging and refunds, retries, payment orders, privacy between accounts,
framing, captions, rendering and every page and API route. CI also starts the real site,
signs up, uploads a video with captions, renders a clip and checks it is a 1080x1920 MP4, and
builds and runs the Docker image.

## Run it

Needs Python 3.11+ and ffmpeg (`sudo apt install ffmpeg fonts-dejavu-core`, or
`brew install ffmpeg`).

```bash
cd 19-reelsmith-clips
python -m venv .venv && source .venv/bin/activate
pip install -e ".[whisper,dev]"
REELSMITH_DEV=1 REELSMITH_ADMIN_EMAILS=you@example.com reelsmith serve
```

Open http://localhost:8000, sign up with the admin email, and upload a video. `pytest` runs the
tests; `reelsmith eval`, `reelsmith loadtest` and `reelsmith speech` run the benchmarks.

## Settings

All prices, limits and payment details are environment variables, so nothing needs a code
change to start selling.

| Variable | What it does |
|---|---|
| `REELSMITH_SECRET_KEY` | Long random string. Required unless `REELSMITH_DEV=1` |
| `DATABASE_URL` | `sqlite:////data/reelsmith.db` (default in Docker) or a Postgres URL |
| `REELSMITH_ADMIN_EMAILS` | Comma-separated emails that get the admin page |
| `REELSMITH_PAY_KASPI` | How to pay in tenge, e.g. `Kaspi transfer to +7 7xx xxx xx xx (Hamed F.)`. Blank hides it |
| `REELSMITH_PAY_INTERNATIONAL` | How to pay in dollars, e.g. `Wise or Payoneer: write to you@... for details`. Blank hides it |
| `REELSMITH_CONTACT` | Contact line shown on pricing and order pages |
| `REELSMITH_PACKS` | Replace the packs: `key:name:minutes:kzt:usd;...` |
| `REELSMITH_FREE_MINUTES` | Free minutes at sign-up (default 15) |
| `GEMINI_API_KEY` | Optional: AI re-ranking, titles, hooks and hashtags (free tier is enough) |
| `REELSMITH_TRANSCRIBER` | `whisper` (default in Docker) or `demo` (tests only) |
| `WHISPER_MODEL` | `tiny`, `base` (default), `small`... Bigger is more accurate and slower |
| `REELSMITH_DEMO` | `1` for the public demo: 60 MB / 6 minute uploads, 540x960 renders, files kept 2 days |
| `REELSMITH_MAX_UPLOAD_MB`, `REELSMITH_MAX_VIDEO_MINUTES`, `REELSMITH_KEEP_DAYS`, `REELSMITH_WORKERS` | Limits |
| `REELSMITH_SIGNUP=closed` | Stop new sign-ups (for a private service) |

## Deploy on Render

The Dockerfile bakes in ffmpeg, the speech model and the sample video. On Render: New, Web
Service, this repository, root directory `19-reelsmith-clips`, Docker. Set
`REELSMITH_SECRET_KEY`, and `WHISPER_MODEL=tiny` on the free plan (Render passes it to the
build).

The free plan (0.1 CPU, 512 MB, disk wiped on restart, sleeps after 15 minutes) is enough for
the demo, not for customers: a 5-minute video takes several minutes to transcribe and each
clip a minute or more to render. Uploading captions skips transcription entirely. For paying
customers use a paid instance (Starter, $7/month, or Standard, $25/month, for faster renders)
with a disk mounted at `/data`, or Render Postgres.

## Business case

### Why this, and not something else

I compared several ideas against one question: what are people already paying for, that a
student with no budget, a laptop and Kaspi could sell next week?

- **People pay a lot to turn long videos into Shorts.** OpusClip, the best-known tool, charges
  $15 for 150 minutes and $29 for its Pro plan, and is estimated (third-party, Airbridge) at
  about $329K a month from the App Store alone with about 87K downloads a month. On Fiverr,
  sellers with hundreds of reviews charge about $10 for one captioned 60-second clip.
- **Brands pay clippers per view.** Whop's Content Rewards listed 669 live clipping campaigns
  from 436 brands with $2.42M in budgets on 1 Dec 2026, at a median of $1.50 per 1,000 views.
  The catch: campaigns usually want 40-60% of viewers from the US, UK, Canada or Australia, and
  beginners report earning tens of dollars in their first month. So this is a bonus channel,
  not the main plan.
- **Rejected:** an AI writer for Kaspi product cards (listings sell for 500-7,500 tenge, Kaspi
  has its own assistant, local competitors exist), and AI worksheets for tutors (MagicSchool is
  free, Twee is $7.49/month, and it sits next to BandUp).

Kazakhstan-specific: Stripe isn't available and PayPal can't withdraw here, so the site uses
payment orders confirmed by hand (Kaspi in tenge; Wise, Payoneer or USDT abroad). Paddle,
Polar, Dodo, Gumroad and Whop list Kazakhstan and can be added later for card checkout.

### Who pays and how much

| Customer | What they buy | Price |
|---|---|---|
| Local coaches, gyms, clinics, schools, podcasters in Almaty/Astana | Done-for-you: 10-20 captioned clips a month from their videos, in Russian or Kazakh | 25,000-60,000 ₸ / month |
| Fiverr / Upwork buyers abroad | Done-for-you clips in English | $10 per clip, $40 for 5, $70 for 10 |
| Creators who want to do it themselves | Self-serve minutes on the site | Starter 120 min 4,900 ₸ / $9; Pro 600 min 14,900 ₸ / $29; Agency 2,000 min 39,900 ₸ / $79 |
| Clipping campaigns (Whop) | Clips of brands' long videos, paid per view | about $1.50 per 1,000 views, if the audience fits |

Self-serve prices sit under OpusClip ($15 for 150 min) and are in tenge, which is the opening
locally: no foreign card needed, captions that handle Russian, and a person to talk to.

### First 10 customers

1. Your own fitness brand: clip your own videos first and post them for two weeks. That is the
   portfolio and proof for everyone else.
2. Five coaches, trainers or tutors you already know who post long videos or lives: offer the
   first 5 clips free, then 25,000 ₸ a month.
3. NU clubs, the student podcast and departments that record talks: cheap or free in exchange
   for public credit, which gets the work seen.
4. Two or three Astana/Almaty podcasts on YouTube: send each 3 finished clips of their latest
   episode with a price.
5. A Fiverr gig ("captioned Shorts from your podcast, 24h") with the demo clips as samples.
6. One Whop clipping campaign whose audience rules you can meet, to learn what goes viral.

Ten clients at 25,000 ₸ is 250,000 ₸ a month; at about 15 minutes of your time per client per
week once the tool does the cutting and captions, it fits around study.

### Costs

| | Per month |
|---|---|
| Render free plan (demo) | $0 |
| Render Starter + 10 GB disk for real customers | about $10 |
| Speech recognition | $0 (runs on the server) |
| Gemini (optional) | $0 on the free tier |
| Domain (optional) | about $1 |

Processing one hour of video costs nothing per minute beyond the server, so almost all revenue
is margin.

### Before taking money

These are yours to do; nothing here was set up or sent:

- Set `REELSMITH_PAY_KASPI`, `REELSMITH_PAY_INTERNATIONAL`, `REELSMITH_CONTACT` and
  `REELSMITH_ADMIN_EMAILS` on Render.
- Read and adjust the terms and privacy pages (`src/reelsmith/templates/terms.html`,
  `privacy.html`), especially the refund wording, and check what registering as a sole
  proprietor (ИП) would need once income is regular.
- Only clip videos people own or have rights to; the upload form asks them to confirm this.

## What was not tested for real

- **No real customer videos.** Clip picking is measured on generated talks with known
  highlights and on synthetic speech; real podcasts will be messier. Watch the first ones and
  adjust before charging.
- **Speech recognition** was only run in CI and in the Docker build on espeak-ng voices, not on
  real human recordings, Russian, Dari or Kazakh.
- **Face tracking** was tested on generated videos and the sample (a still photo that moves),
  not real camera footage with several people.
- **The Gemini re-ranking** was only tested against a mocked API, not with a real key.
- **No real payments.** The order flow is tested end to end, but no money has moved. Kaspi
  transfers have to be matched to orders by you.
- **The free Render server is slow**, as described above.

## Layout

```
src/reelsmith/
  web.py         pages, API, sign-in, orders, admin
  store.py       database: people, minutes ledger, projects, clips, orders, jobs
  jobs.py        background workers: transcribe, pick, render
  highlights.py  clip picker          captions.py  ASS captions and styles
  reframe.py     face tracking        media.py     ffmpeg probe and render
  speech.py      faster-whisper       ai.py        optional Gemini re-ranking
  transcript.py  words, SRT/VTT       evaluation.py, loadtest.py, sample.py  benchmarks
  templates/, static/                 site
tests/           77 tests             artifacts/   benchmark reports
```
