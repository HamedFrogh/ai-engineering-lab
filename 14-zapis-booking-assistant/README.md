# Zapis: a booking assistant for salons and clinics, in Russian, Kazakh and English

**Live demo:** https://zapis-booking-assistant.onrender.com : the web chat for a sample salon, Aru Beauty Studio. It runs with no AI key. The admin page is at `/admin?key=...` with the `ZAPIS_ADMIN_KEY` set in Render. Telegram and WhatsApp turn on when `TELEGRAM_BOT_TOKEN` or `WHATSAPP_TOKEN` and `WHATSAPP_PHONE_ID` are added; `ZAPIS_LLM=gemini` plus `GEMINI_API_KEY` adds the optional Gemini reader. Bookings are wiped when the server restarts. It runs on Render's free plan, which sleeps when nobody uses it, so the first visit after a quiet spell can take up to a minute.

Small service businesses in Kazakhstan take most bookings by WhatsApp, Telegram and Instagram
messages. Someone has to answer every "можно на маникюр завтра в 5?" by hand, check a paper or
Excel schedule, confirm, and remember to remind the client. Messages that arrive at 11 pm or
during a busy shift get answered late, and no-shows cost money.

Zapis answers those messages itself. It reads what the client wants (service, day, time or part
of the day) in Russian, Kazakh or English, books a real free slot with a real staff member,
confirms, sends reminders 24 h and 2 h before, lets clients cancel or move by chat, keeps a
waitlist for full days, and hands over to a person when asked. The owner sees the day's schedule
on a small admin page.

```
> Сәлеметсіз бе! Жұма күні кешке педикюр бар ма?
Бұл уақытта бос орын жоқ.
Педикюр, 18 желтоқсан (жм). Бос уақыт:
1) 18 желтоқсан (жм) 09:00 (Dana)
2) 18 желтоқсан (жм) 13:30 (Dana)
3) 18 желтоқсан (жм) 16:45 (Dana)
Нөмірін немесе басқа уақытты жазыңыз.
> 2
Атыңыз кім және телефон нөміріңіз? Мысалы: Әлия, +7 701 123 45 67
> Ақбота, 8 701 555 44 33
Жазамын: Педикюр, 18 желтоқсан (жм) 13:30, шебер Dana, 9 000 ₸. Дұрыс па?
> иә
Дайын! Сіз жазылдыңыз: Педикюр, 18 желтоқсан (жм) 13:30, шебер Dana. Жазылу нөмірі 1. ...
```

It works with no AI at all: a rule-based reader handles the three languages, so it costs nothing
to run and answers in about a millisecond. Gemini can be switched on as a fallback for messages
the rules can't read.

## Results

From [`artifacts/report.md`](artifacts/report.md). `zapis experiment --write` rebuilds it in
about 10 seconds, and CI reruns it and fails if any of 11 gates is missed.

| Check | Result |
|---|---|
| 600 simulated customers (RU/KK/EN) on calendars already ~30% booked | 100% end with the right booking, 3.9 messages on average |
| Asked for a free time | 70 of 70 got exactly that time |
| Asked for a taken time | 290 offered the nearest free times instead |
| Cancel / move by chat | 100 of 100 cancels, 98 of 100 moves to the next day |
| Hand-written messy messages, held out (typos, slang, "manikyur zavtra v 5") | **92%** read exactly right (23 of 25) |
| 64 threads booking one slot at the same moment | exactly 1 wins |
| A month of parallel random booking | 0 overlapping bookings |
| Availability vs. a brute-force checker | 69,120 slots, 0 mismatches |
| Reminders over 3 weeks, 5-minute timer | 273 sent: 0 late, missing, doubled or unwanted |
| Reply time without AI | p99 about 5 ms |

Be careful with the 100%: the simulated customers and the parser were written by the same
person, so it shows the common phrasings are covered, not that every real client will be
understood. The 25 held-out messy messages are the more honest number, and real clients will
still write things neither set has. When Zapis can't read a message, it asks a follow-up question
rather than guessing, and "позовите администратора" always reaches a person.

## What it does

- **Booking engine** (`engine.py`): staff working hours, breaks, services with durations and
  prices, a 10-minute buffer between clients, minimum notice, how far ahead people can book,
  closed days. SQLite with `BEGIN IMMEDIATE` transactions, so two clients can never get the same
  slot, even from two server processes. A client can't be booked in two places at once.
- **Language reader** (`nlu.py`): service names and slang, dates ("завтра", "ертең", "19го",
  "the 23rd", "22.12", "в пятницу", "келесі дүйсенбі"), times ("в 5" means 17:00 at a salon,
  "сағат 3-те", "пол третьего", "2:45pm", "noon"), parts of the day, Kazakh phone numbers in any
  format, names, yes/no, intents (book, cancel, move, prices, my bookings, address, human).
- **Conversation** (`dialog.py`): asks only for what is missing, offers three times spread over
  the day or the three nearest to what was asked, re-offers if someone takes the slot meanwhile,
  waitlist with "0" on a full day, cancel and move with the business's cancel rule.
- **Channels** (`channels.py`, `service.py`): a web chat widget for the business's site or
  Instagram link, a Telegram bot webhook, and the WhatsApp Cloud API webhook (signature checked).
  Reminders and waitlist offers go out on the same channel the client used.
- **Admin**: day schedule, mark done or no-show, handoff requests, CSV export, Prometheus metrics.
  Protected by a key.
- **One file per business** (`business.json`): name, time zone, address and payment info in three
  languages, services, staff, hours, rules. `zapis validate` checks it.

## Run it

```bash
pip install -e ".[dev]"
zapis chat --now 2026-12-14T09:00        # talk to it in the terminal
ZAPIS_ADMIN_KEY=change-me zapis serve    # web chat on http://localhost:8000, admin on /admin?key=change-me
pytest                                   # 47 tests
zapis experiment --write --check         # the benchmark
```

Or with Docker: `docker build -t zapis . && docker run -p 8000:8000 -e ZAPIS_ADMIN_KEY=change-me zapis`.

### Settings

| Variable | What it does |
|---|---|
| `ZAPIS_BUSINESS` | path to the business file (default: the sample salon) |
| `ZAPIS_DB` | SQLite file (default `zapis.db`) |
| `ZAPIS_ADMIN_KEY` | key for `/admin` and `/api/admin/*`; admin is closed without it |
| `ZAPIS_TICK_SECONDS` | how often reminders and waitlist offers are checked (default 60) |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_WEBHOOK_SECRET` | Telegram bot; webhook URL is `/telegram/<secret>` |
| `WHATSAPP_TOKEN`, `WHATSAPP_PHONE_ID`, `WHATSAPP_APP_SECRET`, `WHATSAPP_VERIFY_TOKEN` | WhatsApp Cloud API; webhook URL is `/whatsapp`, refused without the app secret |
| `ZAPIS_LLM=gemini`, `GEMINI_API_KEY`, `ZAPIS_GEMINI_MODEL` | optional AI fallback for messages the rules can't read |

### Deploy on Render (free tier)

New Web Service from this repo, root directory `14-zapis-booking-assistant`, runtime Docker (or
Python with build `pip install .` and start `zapis serve --port $PORT`). Set `ZAPIS_ADMIN_KEY`.

Two things to know about the free tier: it sleeps after 15 minutes without traffic, so the
reminder timer stops too. Point a free external cron (cron-job.org, or a GitHub Actions schedule)
at `POST /api/admin/tick` every 5 minutes with the admin key; that also keeps it awake. And its
disk is wiped on every deploy, so for a real client use a paid instance with a persistent disk
(check Render's current prices) or move the database to Postgres.

## Business case

**Who pays.** Beauty salons, barbershops, nail studios, small clinics and dental offices, tutors
and fitness studios in Almaty, Astana and Shymkent that take bookings by WhatsApp or Instagram
DMs and don't use a booking system, or use one that their clients won't open.

**The problem it solves.** An administrator's time on the phone and in chats, bookings lost
outside working hours, and no-shows. Reminders the day before and two hours before are the
usual way salons try to cut no-shows (Zapis does not measure how much they help).

**What to charge.** When I checked on 14 Dec 2026, a Kaspi classifieds listing offered setting up
a WhatsApp/Telegram booking bot for 50,000 ₸, Altegio's lowest plan was listed around 7,000 ₸ a
month for up to two staff, and YCLIENTS started at 1,600 ₽ a month in Russia with no published
Kazakhstan price. A reasonable start:

- setup 30,000 to 60,000 ₸ (business file, Telegram bot, widget on their Instagram link,
  training the admin), then
- 5,000 to 10,000 ₸ a month for hosting, changes to staff and prices, and support,
- or a free first month for the first three clients in exchange for a testimonial.

The selling point against Altegio or YCLIENTS is not more features; it's that clients keep
writing in the messenger they already use, in Kazakh or Russian, and the owner doesn't have to
move their whole business into a new system.

**How to find the first customers.** Salons near you on 2GIS and Instagram that answer DMs with
"напишите в WhatsApp". Walk in with the demo on your phone and offer a free pilot for one
master's schedule. Ask the first happy owner to introduce you to two others. Freelance boards
(Kwork, fl.ru, Upwork) for "chat bot for booking" jobs.

**Competitors.** Altegio, YCLIENTS, Dikidi and Booksy (full booking systems with apps), Wazzup
and Chat2Desk (WhatsApp inboxes for teams), and freelancers who build bots in Salebot or
BotHelp. Zapis is smaller and cheaper to run than all of them, and it owns the conversation in
three languages. It does not have their client apps, online payments or marketing tools.

**Costs to know about.** Telegram bots are free. WhatsApp Cloud API needs a Meta Business account
and a verified number; Meta charges per conversation for some message types (reminders are
"utility" messages), so check Meta's current price list for Kazakhstan before quoting a client.

## What was not tested for real

- **No real Telegram, WhatsApp or Gemini calls.** The webhooks and senders are tested against
  fake HTTP clients with the documented request formats. A real bot token, WhatsApp number and
  Gemini key were never used.
- **No real clients.** All conversations are simulated or hand-written by one person. Real
  messages will include voice notes, photos, emoji and phrasings that neither set covers.
- **Kazakh** was written by a non-native speaker and should be checked by one before going live.
- **One server process per business** is the tested setup. SQLite handles several processes on one
  disk (the double-booking test uses separate connections), but not several machines.
- **Prices and competitor details** above are from listings checked on one day and will change.

## Layout

```
src/zapis/
  business.json   sample salon (services, staff, hours, rules, texts)
  config.py       loading and validating a business file
  engine.py       slots, bookings, cancel, move, reminders, waitlist (SQLite)
  nlu.py          reading Russian, Kazakh and English messages
  texts.py        every reply in three languages
  dialog.py       the conversation
  llm.py          optional Gemini fallback
  channels.py     web outbox, Telegram, WhatsApp
  service.py      FastAPI app: chat, webhooks, admin, metrics, timer
  simulate.py     simulated customers for the benchmark
  messy.py        hand-written dev and held-out messages
  experiment.py   the benchmark
  report.py       gates and the Markdown report
```
