# Minutes: record a lecture or meeting, get a transcript and a summary

**Live demo:** https://minutes-notes.onrender.com : create an account, then record or upload audio. Transcripts come from the Whisper `base` model inside the server, with no key; add `GEMINI_API_KEY` in Render for Gemini summaries, or set `MINUTES_TRANSCRIBER=gemini` for faster transcripts. Notes are wiped when the server restarts unless `DATABASE_URL` points at a Postgres database. It runs on Render's free plan, which sleeps when nobody uses it, so the first visit after a quiet spell can take up to a minute.

Minutes is a website that takes notes for you. Press Record in the browser (or upload an audio file), and when you
stop it gives you:

- a full transcript with timestamps, searchable, where clicking a line plays that moment (if you kept the audio)
- a summary with key points, **action items with who and by when**, decisions, and questions left open
- downloads as PDF, Markdown, plain text, and SRT or VTT subtitles

It runs on free speech recognition: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) on the server's own
CPU (free, private, no account needed), or Google Gemini's free tier if you add a key. The summary runs with no AI at
all by default, and can use Gemini's free tier when a key is set. Nothing it needs costs money.

Before anything is recorded, the site shows a **"Tell everyone you're recording"** notice and asks you to confirm
that everyone who can be heard knows and agrees. The server refuses to start a recording or accept an upload
without that confirmation.

Most of the work is in the parts that break when real people use a note-taker:

- **Recordings survive bad connections.** The browser sends audio every 5 seconds in numbered pieces. A piece sent
  twice is ignored, a piece that arrives early is refused with the number the server wants next, and when the
  connection drops the audio waits on the device and is sent when it comes back. Closing the tab mid-recording
  still produces a note: a recording that goes quiet for 20 minutes is finished on its own.
- **Long recordings work.** A two-hour lecture is cut into 10-minute parts, transcribed part by part with the right
  times, and joined. Progress is shown as "Transcribing part 3 of 12".
- **A crashed worker loses nothing.** Each note is leased to one worker. If the worker dies, another one picks the
  note up after the lease runs out, and minutes are never charged twice.
- **The summary only says what was said.** Every summary item points at the moment in the transcript that says it.
  Items from Gemini that nothing in the transcript backs up are dropped, so a made-up task never reaches the page.
  If Gemini is busy or out of free quota, the local summariser takes over.
- **Free quotas are protected.** Each person has a daily limit on notes and audio minutes, and the site never sends
  Gemini more requests a minute or a day than you allow.
- **Privacy by default.** Audio is deleted once the transcript is done, unless the person ticks "Keep the audio".
  People only ever see their own notes.

## Features

- Record in the browser (with a level meter, pause, discard, and the screen kept awake) or upload mp3, m4a, wav,
  ogg, webm, mp4 and more
- Choose the language or let it detect. Any language Whisper knows is transcribed; the free local summary finds
  action items and decisions in English and Russian only (Gemini, if set up, summarises other languages too)
- Notes list with search across titles and transcripts; rename, delete, redo the summary, retry a failed note
- Sign up with email and password (optional invite code or closed sign-up), CSRF protection, change password,
  delete account with all notes and audio
- Admin page: users, switch off accounts, per-person minute limits, usage of the free Gemini quota, clean-up
- Strict Content Security Policy (no inline scripts), microphone allowed only for the site itself, `/metrics` for
  Prometheus behind a secret
- An offline demo transcriber, so the site can be tried with no model and no key

## Results

All numbers come from reports committed in [artifacts/](artifacts/) and rerun in CI, which fails if any gate fails.

**Summary quality** (local summariser, no AI), on generated meetings with speech-to-text style noise (missing
full stops, filler words, lowercase names, sentences cut across lines), plus hand-written transcripts that were
written after the rules were finished and never used to tune them:

| Test set | Action items found | Action items correct | Owner right | Due date right | Decisions found | Points at the right moment |
|---|---|---|---|---|---|---|
| 400 English meetings | 90.5% | 100% | 99.3% | 99.2% | 82.1% | 100% |
| 400 Russian meetings | 89.1% | 97.7% | 100% | 85.1% | 80.4% | 100% |
| Hand-written, English (4) | 50% | 67% | 100% | 83% | 33% | 100% |
| Hand-written, Russian (2) | 75% | 75% | 100% | 67% | 50% | 100% |

The hand-written set is small, but it is the honest number: rules work well on the patterns they were built for
and miss requests phrased in ways they don't know ("ping her today about the icons"). Gemini's free tier, when
a key is set, is meant to close that gap; it was only tested against a mocked API here.

**Many people at once** (24 people, 48 notes, 62 minutes of real audio files made with ffmpeg; half recorded live in
random-sized pieces with resends and out-of-order pieces, half uploaded in four formats; 3 workers; the speech model
is replaced by a stand-in that reads a tag hidden in each file, so any mix-up between people shows):

| Check | Result |
|---|---|
| Notes finished | 48 / 48 |
| Transcripts containing someone else's audio | 0 |
| Transcripts with missing, extra or duplicated parts | 0 |
| Summaries missing the spoken action item | 0 |
| People charged the wrong minutes | 0 |
| Audio parts transcribed twice | 0 of 93 |
| Wait from upload to finished note, p95 | 15 s (gate 60 s) |
| Attempts to read, change, export or delete someone else's note | 0 of 7 kinds succeeded |
| A worker killed while transcribing part 2 of 3 | finished by another worker after the lease, no duplicates, charged once |

The same load test passes on Postgres in CI (jobs are claimed with `SKIP LOCKED`).

**Real speech recognition.** A CI job speaks three scripts (a standup, a lecture, a client call) with the espeak-ng
voice, puts them through the whole pipeline with faster-whisper, and fails if the word error rate is above 30% or
fewer than 75% of the spoken action items are found. With Whisper `base.en` the word error rate is 6.1% (2.8% to
9.3% per script) and 3 of the 4 spoken tasks are found with the right owner; the fourth was misheard by the speech
model ("collect the homework on Thursday" came out as "collect the phone where concerts date"). The voice is
synthetic and clean, so this says the pipeline works with a real model, not how it does in a noisy room.

## Run it

You need Python 3.11 or newer and ffmpeg.

```bash
pip install -e ".[whisper]"          # the website plus local speech recognition
export MINUTES_SECRET_KEY=$(python -c "import secrets; print(secrets.token_hex(32))")
minutes serve                         # http://localhost:8000
```

To try it with no speech model at all: `MINUTES_DEV=1 MINUTES_TRANSCRIBER=demo minutes serve`.

Other commands:

```bash
minutes transcribe lecture.mp3        # transcribe and summarise one file in the terminal
minutes eval --check                  # summary quality gates
minutes loadtest --check              # 24 people at once (add --database postgresql+psycopg://... for Postgres)
minutes asr --check                   # real Whisper on synthetic speech (needs espeak-ng)
minutes worker                        # a separate background worker, if you run the website with MINUTES_WORKERS=0
pytest && node --test tests/js/*.test.js
```

## Settings

| Variable | Default | What it does |
|---|---|---|
| `MINUTES_SECRET_KEY` | required | Long random string; also the bearer token for `/metrics` and `/admin/maintenance` |
| `DATABASE_URL` | `sqlite:///minutes.db` | SQLite file or `postgresql+psycopg://...` |
| `MINUTES_DATA_DIR` | `data` | Where audio waits while it is transcribed |
| `MINUTES_TRANSCRIBER` | `auto` | `whisper`, `gemini`, `demo`, or `auto` (Whisper if installed, else Gemini if a key is set) |
| `WHISPER_MODEL` | `base` | `tiny`, `base`, `small`, ... (bigger is better and needs more memory) |
| `MINUTES_SUMMARIZER` | `auto` | `gemini` (falls back to local) or `local` |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | empty, `gemini-3.8-flash` | Free key from Google AI Studio |
| `GEMINI_RPM_CAP`, `GEMINI_DAILY_CAP` | 8, 400 | Never send Gemini more than this per minute and per day |
| `MINUTES_NOTES_PER_DAY`, `MINUTES_AUDIO_MINUTES_PER_DAY` | 20, 240 | Per-person daily limits |
| `MINUTES_MAX_MINUTES_PER_NOTE`, `MINUTES_MAX_UPLOAD_MB` | 180, 200 | Longest note and biggest upload |
| `MINUTES_PIECE_MINUTES` | 10 | Long audio is cut into parts this long |
| `MINUTES_WORKERS` | 1 | Background workers inside the web process (0 to run `minutes worker` separately) |
| `MINUTES_KEEP_AUDIO` | off | Keep audio by default (people can still choose per note) |
| `MINUTES_ADMIN_EMAILS` | empty | Comma-separated emails that see the admin page |
| `MINUTES_INVITE_CODE`, `MINUTES_SIGNUP` | empty, `open` | Require a code to sign up, or `closed` |

## Deploy on Render (free tier)

1. New Web Service from this repository, root directory `18-minutes-notes`, runtime Docker. The image includes
   ffmpeg and the Whisper `base` model, so nothing is downloaded at start-up.
2. Add a free Render Postgres database and set `DATABASE_URL` to its internal URL (with `postgresql+psycopg://`),
   plus `MINUTES_SECRET_KEY` and `MINUTES_ADMIN_EMAILS`.
3. Keep `MINUTES_WORKERS=1`. The free instance has 512 MB of memory and a shared CPU: Whisper `base` fits, and
   transcribes roughly at the speed of the audio or a little slower. For faster notes, set `GEMINI_API_KEY` and
   `MINUTES_TRANSCRIBER=gemini`. Whisper stays in the image, so switching back is one setting.

Render's free disk is wiped on every restart or deploy, and free services sleep after 15 minutes without visits.
Notes and transcripts are safe in Postgres; only audio still waiting to be transcribed, or audio a person chose to
keep, lives on the disk. A note whose audio was lost shows an error with a clear message instead of hanging. For
kept audio that survives restarts, use a paid disk.

## Recording and the law

Recording people without their knowledge is illegal in many places (for example, many US states and EU countries
require everyone's consent), and lecturers or employers may have their own rules. The site asks for confirmation
every time, the sign-up page and the privacy page say so, and the server enforces it, but whoever runs the site is
responsible for following local law. With Whisper, audio never leaves the server; with Gemini, audio and text go to
Google and the privacy page says so.

## Business case

**The problem people pay for.** Students record lectures and never listen to them again; teams leave meetings
without a written list of who does what. Otter, Fireflies and similar tools solve this, but they cost about $10 to
$30 a month per person, mostly work in English, send audio to a foreign cloud, and are awkward to pay for from
Kazakhstan and Central Asia. Russian and Kazakh-speaking users are poorly served.

**Who would pay.**

- Students, especially before exams: a cheap monthly plan for lecture notes in Russian and English.
- Lecturers and private schools that want recorded lessons turned into notes for students.
- Small companies, agencies and clinics that want meeting minutes with action items, with audio kept on their own
  server (Whisper runs locally, nothing goes to a third party).
- Freelancers: "transcribe and summarise your recordings" is a steady gig on Upwork, Fiverr and Kwork.

**How to earn.**

- Student plan: about 1,500 to 2,500 tenge a month for a few hours of audio; free plan with a small daily limit.
- Team plan: about 10,000 to 25,000 tenge a month per team, with an admin and higher limits.
- Private install for a company or school (on their server, their branding, audio never leaves): 150,000 to
  300,000 tenge one time, plus 20,000 to 40,000 tenge a month for support.
- Freelance transcription and minutes: charge per audio hour, using this tool to do the work in minutes.

**First customers.** Students and study groups at universities in Almaty and Astana, IT and language courses,
coworking spaces, and small agencies already paying for Otter or using voice notes in Telegram.

**Competitors.** Otter.ai, Fireflies, tl;dv and Notta (polished, but priced in dollars and English-first), Zoom and
Teams built-in summaries (only inside those apps, paid plans), and Telegram bots that transcribe voice messages (no
summaries, no long recordings). Minutes' angle is free to run, Russian and English summaries, private by default,
and recordings that survive bad mobile connections.

**Risks.** Local Whisper on a small server is slow for long audio, so busy plans need a bigger machine or the
Gemini free tier (which can change or shrink). The rule-based summariser misses requests phrased in unusual ways
(see the hand-written results above). Kazakh summaries are not supported yet. Recording laws make consent a real
product feature, not a checkbox to hide.

## What was not tested for real

- The browser recorder (microphone, MediaRecorder, pause, wake lock, level meter) was not opened in a real browser
  here. The upload queue it uses has automated tests, and the load test sends audio exactly the way it does.
- Real Whisper was not run on this machine; it runs only in CI, on synthetic espeak-ng speech, not on real people
  in a real room.
- Gemini (transcription and summary) was only tested against a mocked API written from its public format.
- No real people used it. The Docker image is built and started in CI; the live demo linked at the top was set up
  separately, and its recording page was not tried in a real browser as part of this work.
- Summary quality was measured on generated meetings and six hand-written transcripts; real meetings will score
  lower than the generated ones.

## Layout

```
src/minutes/
  web.py            pages, API, security headers
  store.py, db.py   accounts, notes, pieces of recordings, job queue with leases (SQLite or Postgres)
  jobs.py           the pipeline: convert, cut into parts, transcribe, summarise; background workers
  audio.py          ffmpeg and ffprobe
  transcribe/       faster-whisper, Gemini, demo
  summarize/        local rules (English and Russian), Gemini with grounding checks
  export.py         PDF, Markdown, text, SRT, VTT
  quota.py          sliding-window limits stored in the database
  evaluation.py     generated and hand-written meetings, summary gates
  loadtest.py       24 people at once, a killed worker; report.py turns it into gates
  asrcheck.py       real Whisper on synthetic speech
  templates/, static/   the website
eval/heldout/       hand-written transcripts with answers
eval/asr/           scripts spoken in the real-speech check
tests/              41 Python tests and 5 JavaScript tests
artifacts/          committed reports
```
