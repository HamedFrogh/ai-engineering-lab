# Quad: friends, study buddies and dates, only with verified students

**Live demo:** https://quad-students.onrender.com : public demo mode (`QUAD_DEMO=1`): sign up with any made-up name@demo.edu address, the email code shows on screen, any picture passes the card check and is never stored, and 12 demo students are created on each start (`QUAD_DEMO_USERS=12`). Everything is wiped when the server restarts. Real universities, real email and admin card checks need `QUAD_DEMO` removed, SMTP settings, `QUAD_ADMIN_EMAILS` and a Postgres `DATABASE_URL`. It runs on Render's free plan, which sleeps when nobody uses it, so the first visit after a quiet spell can take up to a minute.

Campus apps for meeting people have one recurring problem: anyone can sign up. Fake profiles, people who left
university years ago, and adults who should not be talking to 17-year-old first-years all end up in the same
feed. Quad only lets someone browse, like or chat after two checks: they confirmed an email at their university's
domain, and an admin looked at their student ID card. Then they pick what they are here for (friends, study
buddies, dates) and see students from their own university, or from others if they want.

The hard part is not the matching. It is making sure the rules hold in every corner: no one unverified is ever
shown, under-18s never appear in dating, a block really cuts contact, a ban really removes someone, and an ID
photo does not stay on the server. So the project comes with an audit that simulates 1,500 students and checks
every profile shown, every like and every message against an independent copy of the rules.

## How verification works

1. **University email.** Sign-up only accepts addresses at the domains in `universities.json`, and the account
   stays locked until the 6-digit code sent there is entered (codes are keyed-hashed, expire after 30 minutes and
   lock after 5 wrong tries). This proves the person can read a university mailbox, which is good but not enough:
   graduates and staff often keep theirs.
2. **Student ID card.** The student uploads a photo of the card. It is encrypted at rest, only an admin can see
   it, every view is logged, and it is deleted the moment the admin approves or rejects it (or after 14 days if
   nobody reviews it). The admin confirms the name, university, date of birth and expiry date.
3. **What is kept.** Only "verified", the university, and an expiry date (the card's end date or the next 31
   August, whichever is first). After that the student has to re-verify.

Until both checks pass, the student can only fill in a profile. They are not shown to anyone and cannot like or
message.

## Safety rules

- **Dating is 18+ only**, based on the date of birth the admin checked on the card, and the student must also
  confirm the dating rules. Under-18s never appear in dating, and dating cards never show to them.
- **Under-18s** only see students from their own university, and in friends mode only other under-18s (a
  setting can allow mixed-age friends). Study mode works for everyone at the same university.
- **Mutual likes only.** No one can message someone who didn't like them back. Two people liking each other at the
  same moment get exactly one match.
- **Block** ends the match, hides both people from each other everywhere, and stops all messages.
- **Report** goes to the admin queue with the last 50 messages of that chat (only that chat, and the view is
  logged). Three different people reporting someone hides them until an admin decides. An "underage" report
  hides them at once and turns their dating off.
- **Ban** ends every match and session and removes the person from discovery.
- **Rate limits** on likes (60 a day), messages (10 a minute, 300 a day), reports, sign-ups, logins and codes, kept in
  the database so they hold across restarts and several servers.
- **No exact location**, no phone numbers, no photos of people in this version (just a first initial), and
  minimal data. Old chats of ended matches are deleted after 30 days, and "Delete my account" deletes everything.
- **Privacy, terms and safety pages** are included with placeholder contact details to fill in.

Security basics: scrypt password hashing, session tokens stored only as hashes, CSRF tokens on every form,
strict Content-Security-Policy and other security headers, sign-up and password reset that don't reveal whether
an email has an account, generic login errors.

## Results

From `quad audit` ([full report](artifacts/report.md)): 1,500 simulated students at 3 universities (some under
18, some unverified, some with dating turned off, some banned), 3,000 rounds of browsing, liking, blocking,
reporting and chatting, all checked against an independent oracle that restates the rules from scratch.

| Check | Result |
|---|---|
| Profiles shown in discovery | 62,922 in 3,000 searches, **0** broke a rule |
| Likes for pairs that aren't allowed (blocked, unverified, under-18 in dating, ...) | 2,547 tried, **0** accepted |
| Messages from outsiders, after unmatch, block or ban | 1,527 tried, **0** accepted |
| Matches | 698 made, 0 without two likes, 0 mutual likes missed |
| Two people liking each other at the same moment | 100 of 100 pairs got exactly one match |
| Like limit (60 a day) | 60 of 80 accepted |
| Message limit (10 a minute) | 10 of 25 accepted, fine again a minute later |
| Banned users (20) | 0 live matches, 0 sessions, shown 0 times |
| Deleted accounts (25) | 0 rows left anywhere |
| Student card photos (60) | stored unencrypted 0, kept after review 0, left after 14 days 0 |
| Under-18s approved with dating open | 0 |
| Still verified after 31 August | 0 |
| Discovery speed | p50 0.6 ms, p95 31 ms (SQLite) |

The same audit runs on Postgres in CI (800 students, 1,200 rounds), where likes really race each other. A test
plants a bug (dating allowed for 17-year-olds) and checks that the audit catches it, so a passing audit means
something.

## Run it

```bash
pip install -e ".[dev]"
QUAD_DEV=1 quad demo          # 12 verified demo students at demo.edu, password demo-password-1
QUAD_DEV=1 quad serve         # http://localhost:8000; in dev mode emails are printed to the console
quad audit --write --check    # the safety audit; --database for Postgres
pytest
```

To try the admin side, add your email to `QUAD_ADMIN_EMAILS` before signing up; admins see `/admin` with the ID
card queue, reports and user search.

## Settings

| Variable | Default | What it does |
|---|---|---|
| `QUAD_SECRET_KEY` | required | signs codes and encrypts ID photos; the site refuses to start without it (except dev mode) |
| `DATABASE_URL` | `sqlite:///quad.db` | SQLite, or Postgres (`postgres://...` works) for anything real |
| `QUAD_ADMIN_EMAILS` | none | comma-separated admin emails |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD` | none, 587 | where verification emails are sent from |
| `QUAD_MAIL_FROM` | `Quad <no-reply@example.com>` | the From line |
| `QUAD_CONTACT_EMAIL` | `privacy@your-domain.example` | shown on the privacy and safety pages |
| `QUAD_SITE_NAME` | `Quad` | the name on every page and email |
| `QUAD_UNIVERSITIES` | built-in file | path to your own universities JSON (domains, whether a card is needed, yearly expiry) |
| `QUAD_MINORS_FRIENDS_WITH_ADULTS` | off | allow under-18s in friends mode with adults from their university |
| `QUAD_DEV` | off | console email, no secret needed, `quad demo` allowed; never in production |

`/admin/maintenance` (POST) and `/metrics` need `Authorization: Bearer <QUAD_SECRET_KEY>`. The site also runs
maintenance every hour on its own while it is awake.

## Deploy on Render (free tier)

New Web Service from this repo, root directory `16-quad-student-match`, runtime Docker. Set `QUAD_SECRET_KEY` (a
long random string), `QUAD_ADMIN_EMAILS` and the SMTP variables. Render's free web services have no lasting disk,
so use a free Postgres (Render's own free Postgres, Neon or Supabase) through `DATABASE_URL`, or everything is
lost on each restart. Free SMTP options: a Gmail account with an app password, or the free tier of Brevo or
similar. The free tier sleeps when idle, so the hourly maintenance only runs while someone is using it; a free
cron service calling `/admin/maintenance` once a day covers that.

`universities.json` ships with Nazarbayev University and Astana IT University as examples. Confirm each
university's real student email domain (staff and students often use different ones) before going live.

## Business case

**Who pays.**
1. **Students**, for extras: see who liked you, more likes per day, filters across universities. Freemium
   dating and friend apps earn mostly this way.
2. **Universities and student unions**, who want a safe study-buddy and friends tool for first-years and
   international students (loneliness and drop-out in year one are their problem). A paid, branded copy for one
   university, with their own admins, is an easier first sale than thousands of student subscriptions.
3. **Local businesses near campus** (cafés, coworking, tutors, language schools), for clearly marked offers to
   verified students. Verified-student audiences are what student-discount sites charge for.

**What to charge** (starting points, not tested with buyers):
- Premium for students: about 990 to 1,490 ₸ a month, or a few hundred tenge for a week of extras during exam
  season.
- A university copy: a setup fee (for example 300,000 to 500,000 ₸ including adding their domains, admin training
  and their branding) and a yearly fee for hosting and support.
- Local offers: a flat monthly fee per business, shown only in friends and study modes.

**First customers.** Start at one university where you know people. Ask the student union or a large student
club to be the admins who check cards, launch it at orientation week, and count verified sign-ups and matches in
the first month. Those numbers are the pitch to the university administration and to the next campus.

**Competitors.** General dating and friend apps (Tinder, Bumble with its friends mode, Badoo, Telegram dating
bots) are far bigger, but anyone can join and none checks that you are a student. University Telegram chats are
free and already where students are, which is the real competition. The edge has to be safety (verified,
age-checked, block and report that work) and finding the right study partner fast. I did not research which
campus-only apps exist in Kazakhstan; check that before pitching.

**Risks.** Dating and minors together is sensitive: keep dating strictly 18+, keep under-18s separated as the
default here, have a working report inbox, and get the privacy and terms pages checked by a lawyer before
launch. Checking ID cards by hand takes admin time; that is why a university or union running its own copy is a
good fit. Kazakhstan's personal data law applies to the database, so host it where the law allows and say so in
the privacy policy.

## What was not tested for real

- No real students used it: every number above comes from simulated people.
- No real emails were sent; email is tested through an in-memory outbox and the console in dev mode.
- The university email domains in `universities.json` are examples and were not confirmed with the universities.
- No real student ID cards were checked; the card review flow is tested with generated images.
- The pages were tested through HTTP in CI and by hand with curl, not looked at in a browser or on a phone.
- Not deployed to Render; the Docker image is built and started in CI.
- The privacy policy and terms are templates, not legal advice.
- Prices and competitor details are rough starting points from general knowledge, not research with buyers.

## Layout

```
src/quad/
  rules.py       who may see, like and message whom (the rules in one place)
  core.py        accounts, email codes, ID card review, profiles, discovery, likes, matches, chat, reports, admin
  web.py         FastAPI pages, sessions, CSRF, security headers
  db.py          tables (SQLite or Postgres)
  security.py    passwords, tokens, photo encryption, image checks
  ratelimit.py   database-backed rate limits
  audit.py       the simulated campus and the independent oracle
  report.py      gates and the markdown report
  cli.py         quad serve | audit | check | maintenance | validate | demo
  templates/, static/   the site (mobile-first, no JavaScript framework)
tests/           rules, core flows, web pages, the audit and a planted bug
artifacts/       the committed audit report
```
