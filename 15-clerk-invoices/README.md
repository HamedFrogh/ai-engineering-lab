# Clerk: invoices and receipts to a checked spreadsheet

**Live demo:** https://clerk-invoices.onrender.com : drop one of the PDFs in `corpus/` to try it. Nothing is stored. Scanned documents need the optional Gemini reader: set `CLERK_LLM=gemini` and `GEMINI_API_KEY` in Render. Set `CLERK_API_KEY` to close it to the public. It runs on Render's free plan, which sleeps when nobody uses it, so the first visit after a quiet spell can take up to a minute.

Bookkeepers, accountants and small-business owners still type supplier invoices into Excel, 1C, Xero or
QuickBooks by hand: vendor, BIN, number, dates, every line, VAT and total. It is slow, and the expensive
mistakes are the quiet ones: a total that doesn't match its lines, VAT at the wrong rate, a mistyped BIN, the
same invoice paid twice.

Clerk does the typing and the checking. Drop a batch of PDFs (Russian, Kazakh or English invoices, Kazakh
"Счет на оплату" / "Төлемге шот", till receipts) on its web page and get back one table: every field read out,
every document checked, and anything doubtful in a review queue with the reason in plain words. Download the
result as an Excel file (documents, line items, review sheet), CSV, or bills CSVs shaped for Xero and
QuickBooks imports.

| Check | What it catches |
|---|---|
| Lines add up | line items that don't sum to the subtotal |
| VAT matches its rate | VAT added on top (subtotal × rate) or included in the price (total × rate / (100 + rate)) |
| Subtotal + VAT = total | totals that were edited or mistyped |
| BIN check digit | a Kazakh BIN/IIN that cannot exist (one digit typed wrong) |
| Dates | due date before the issue date |
| Duplicates | the same file, or the same vendor + number + total, twice in a batch |
| Readability | scans and photos with no text layer, and any document where a key field could not be found |

It works with no AI: the reader uses the PDF's own text layer with its layout kept, and label words in three
languages, so it costs nothing to run and reads a document in about 10 ms. An optional AI reader (Gemini, with
your key) handles scans and odd layouts; anything it reads still goes to review, so a person looks before it
reaches the books.

## Results

From `clerk experiment` on the committed corpus ([full report](artifacts/report.md)):

| | Result |
|---|---|
| Fields read exactly right, 5 layouts (138 documents, RU/KK/EN, invoices and receipts) | 100% |
| Fields read exactly right, held-out layout (26 documents, other words and column order) | 100% |
| Fields read right on 15 hand-typed invoices in wordings the generator never makes | 78% |
| Planted problems flagged (wrong total, wrong VAT, lines off, bad BIN, due before issue, duplicate) | 67/67 |
| Clean documents sent to review by mistake | 0/89 |
| Scans with no text layer sent to review | 6/6 |
| Documents passed as OK with a wrong total, VAT or tax id (incl. the hand-typed set) | 0 |

How to read these numbers honestly:

- The 162 PDFs come from a generator in this repo (`clerk corpus`), written by the same person as the reader.
  100% means the common layouts are covered, not that every real invoice will be read. The held-out layout was
  not used to change the reader, but its author did see it once before writing the reader.
- The 15 hand-typed invoices are the realistic test: 78% of fields right, and every one of them went to review
  rather than through as OK. That is the point of the design: when it is unsure it says so, it does not guess.
- All gates are checked in CI on every push, and the benchmark is rerun there from the committed PDFs.

## Run it

```bash
pip install -e ".[dev]"
clerk read corpus/ --out result.xlsx     # a folder or files; prints one line per document
clerk serve                              # web page on http://localhost:8000
clerk experiment                         # the benchmark; --write to refresh artifacts/
pytest
```

API: `POST /api/extract` with one or more `files` (multipart, PDFs). `?format=json` (default) returns the
fields, flags and a summary; `xlsx`, `csv`, `lines_csv`, `xero` or `quickbooks` returns that file. Nothing is
stored; each request is read in memory and forgotten.

## Settings

| Variable | Default | What it does |
|---|---|---|
| `CLERK_API_KEY` | none | require an `X-API-Key` header; set this before putting it on the internet with client documents |
| `CLERK_LLM` | off | set to `gemini` to read scans and unreadable documents with Gemini |
| `GEMINI_API_KEY` | none | your Gemini key (free tier is enough to try it) |
| `CLERK_GEMINI_MODEL` | `gemini-3.8-flash` | the model to use |
| `CLERK_MAX_FILES` / `CLERK_MAX_FILE_MB` | 100 / 10 | batch limits |

## Deploy on Render (free tier)

New Web Service from this repo, root directory `15-clerk-invoices`, runtime Docker (the Dockerfile is here), or
Python with build `pip install .` and start `clerk serve --port $PORT`. Set `CLERK_API_KEY`. No disk or
database is needed. The free tier sleeps when idle, so the first request after a pause takes longer.

Before using it with a client's real documents, agree with them where it runs and who can reach it. The service
keeps nothing, but the documents pass through the host (and through Google if the AI reader is on).

## Business case

**Who pays.**
1. Small businesses and their outsourced accountants in Kazakhstan, who key in dozens to hundreds of supplier
   invoices a month (Счет на оплату, ЭСФ printouts, receipts) for 1C or Excel.
2. Clients abroad on Fiverr and Upwork, where "invoice / receipt data entry to Excel" is a common job. Some gigs
   start around $40 for 20 invoices, done by hand.
3. Bookkeepers using Xero or QuickBooks who want bills pre-filled and checked.

**What to charge, and how** (suggested starting points, not tested with buyers):
- As a service on Fiverr/Upwork: sell the result, not the tool, at a per-document price (for example $1 to $2
  per invoice, with a minimum per order). Clerk does the bulk; you check the review queue by hand, which is
  where the value is. Your cost per order is mostly your review time.
- For local accountants and firms: a setup with their usual suppliers checked (a few typical invoices each),
  then a monthly fee by volume, for example a few thousand ₸ for up to 200 documents. Host one copy per client
  with its own API key, or run batches for them.
- Custom work: an export shaped for a client's 1C import, or extra checks they care about (VAT rate by
  supplier, a supplier list to match against).

**First customers.** Offer to process one month of a local accountant's or shop's invoices for free and show
them the review sheet (the BIN and VAT checks are the hook). Ask accountant friends, small-business groups in
Telegram, and coworking spaces in Almaty and Astana. On Fiverr/Upwork, start with a small fixed-price gig and
a sample output made from the corpus here.

**Competitors.** Manual data-entry freelancers (cheap, slow, no checks). International extraction tools such as
Nanonets, Docparser, Rossum and Klippa (general-purpose, usually paid monthly; I did not check how well they
handle Kazakh invoices or BIN checks). At least one Kazakh startup advertises reading invoice photos and checking the BIN, so the local
idea is not new; the edge here is price, checks, a review queue, and doing the work as a service.

**Risks.** Real invoices vary more than this corpus, so expect a share of documents in review at first.
Scans and photos need the AI reader (or typing). Client documents are confidential: get consent, use the API
key, and don't keep copies.

## What was not tested for real

- No real supplier invoices: every number above comes from generated PDFs and 15 hand-typed texts.
- The AI reader was only tested against a mocked Gemini answer, never the real API.
- The Xero and QuickBooks CSV layouts follow their import templates but were never imported into either.
- The Excel file was checked by opening it with openpyxl, not in Excel or LibreOffice by a person.
- The web page was not tried in a browser; the API behind it is tested in CI.
- Kazakh label words need a check by a native speaker.
- Prices and competitor details come from one day's search and may be out of date.

## Layout

```
src/clerk/
  extract.py   text-layer reader: fields and line items, RU/KK/EN labels
  numbers.py   amounts and dates as people write them
  bin.py       Kazakh BIN/IIN check digit
  checks.py    the bookkeeper's checks and the review queue
  llm.py       optional Gemini reader for scans (off by default)
  pipeline.py  one batch: read, AI where needed, check
  export.py    xlsx, csv, Xero and QuickBooks CSVs
  service.py   FastAPI web page and API
  corpus.py    the generator for the benchmark PDFs (dev extras)
  unseen.py    15 hand-typed invoices in unseen wordings
  experiment.py, report.py   benchmark and gates
corpus/        162 committed PDFs and truth.json
```
