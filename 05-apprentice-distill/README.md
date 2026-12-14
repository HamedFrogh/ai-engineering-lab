# Apprentice: distill an LLM classifier into a 2 MB model that knows when to ask

Teams put an LLM behind every customer message to route it to the right queue. It works, but every
message is a paid call with a second of latency. Apprentice uses the LLM as a teacher instead: it buys
a couple of thousand labels from it, trains a small student model that runs in a tenth of a
millisecond on a CPU, and puts the two in a **cascade**. The student answers the messages it is sure
about, and only the rest go to the LLM.

The hard part is not training the student. It is knowing when the student can be trusted, picking
which labels to buy, and noticing when the traffic changes. That is what this project is about.

On [Banking77](data/banking77/ATTRIBUTION.md) (13,083 real online-banking messages, 77 intents),
with the offline teacher (see [Limits](#limits)):

| | Accuracy (human labels) | LLM calls | Cost per 1M messages |
|---|---|---|---|
| LLM only | 93.96% | 100% | $243.98 |
| Student only | 83.37% | 0% | $0 |
| **Cascade** | **93.82%** | **26.2%** | **$63.88** |

The cascade gives up 0.14 points of accuracy and saves 74% of the LLM spend. The student cost
**$0.49 of LLM labels** to train, is 1.9 MB on disk, and answers in 0.07 ms per message.

Every number here comes from [`artifacts/report.md`](artifacts/report.md), which CI rebuilds from
scratch and fails if any of these gates is missed:

| Gate | Limit | Result |
|---|---|---|
| Cascade accuracy vs LLM alone | at most 0.5 pt lower | 0.14 pt lower |
| LLM calls saved | at least 50% | 73.8% |
| Calibration error after temperature scaling | at most 0.05 | 0.033 (was 0.794) |
| Active learning vs random labelling | must not be worse | +2.5 pt at 2,000 labels |
| Days from a product launch to the drift alert | at most 1 | 0 (same day) |
| Accuracy kept by overnight retraining after the launch | at least +2 pt | +2.9 pt |

## Try it

```text
$ apprentice classify "my card payment was declined at the shop" "how do I top up with apple pay" \
    "I was charged twice for one coffee" "where is my new card? it's been two weeks" "hi"
declined_card_payment                         100.0%  student  my card payment was declined at the shop
top_up_by_cash_or_cheque                       57.5%  unsure   how do I top up with apple pay
transaction_charged_twice                      99.9%  student  I was charged twice for one coffee
card_arrival                                  100.0%  student  where is my new card? it's been two weeks
wrong_amount_of_cash_received                   3.8%  unsure   hi
```

The Apple Pay message is about a product the student was never trained on (it launches mid-week in
the simulation below), so it isn't confident and asks. "hi" isn't an intent at all. With
`GEMINI_API_KEY` set, `unsure` messages go to Gemini; without it they come back marked `unsure` so a
caller can route them to a person.

## How it works

```
                 ┌───────────── buy labels (active learning) ─────────────┐
                 ▼                                                        │
 unlabelled  ┌────────┐  labels  ┌──────────────┐  temperature  ┌─────────┴──┐
 traffic ───►│  LLM   ├─────────►│   student    ├──────────────►│ calibrated │
             │teacher │          │ hashed TF-IDF│   scaling     │  student   │
             └────────┘          │ + linear SVM │               └─────┬──────┘
                 ▲               └──────────────┘                     │
                 │                                                    ▼
                 │          confidence < threshold           ┌──────────────┐
                 └───────────────────────────────────────────┤   cascade    ├──► label
                   (and every LLM answer is tomorrow's       └──────┬───────┘
                    training data)                                  │
                                                       escalation rate, new intents
                                                                    ▼
                                                          drift alert → retrain overnight
```

1. **Teacher.** [`teacher.py`](src/apprentice/teacher.py) asks Gemini to label 20 messages per call.
   The response is constrained by a JSON schema whose `enum` is the 77 intent names, so it can only
   answer with a real label; anything else fails loudly. Messages are passed as data, not
   instructions. Answers are cached by model, prompt version and text, so a rerun never pays twice.
   429s and 5xx are retried with backoff.
2. **Active learning.** [`active.py`](src/apprentice/active.py) buys labels in rounds of 250. Each
   round, half the batch is the messages where the student's top two intents are closest (the ones
   it would learn most from) and half is random, which keeps the set from piling up on one
   confusing corner. At 2,000 labels this is 2.5 points better than random labelling, which is the
   it reaches random labelling's 2,000-label accuracy with fewer than 1,750 labels.
3. **Student.** [`student.py`](src/apprentice/student.py): word 1–2 grams and character 3–5 grams,
   hashed into 2×32,768 features, TF-IDF weighted, and a linear SVM. Hashing means there is no
   vocabulary to go stale. The model is saved as one `.npz` of float16 numbers, loaded with
   `allow_pickle=False`, so loading a model can never run code. An intent the student was never
   trained on gets an intercept it can't win with, so it is never predicted by accident.
4. **Calibration.** A raw SVM score is not a probability: before scaling, the student's confidence
   was off by 79 points on average (ECE 0.794). One temperature, fitted on a 600-message set
   labelled by people, brings that to 0.033. The cascade depends on this: a threshold of 0.8 has to
   mean right 8 times in 10.
5. **Threshold.** [`cascade.py`](src/apprentice/cascade.py) picks the lowest confidence at which the
   cascade is still at least as accurate as the LLM alone on that audited set, so the trade-off is
   chosen on data, not by hand. The full curve is in the report:

   | Threshold | Handled by student | Accuracy |
   |---|---|---|
   | 0.5 | 87.3% | 89.86% |
   | 0.7 | 77.0% | 93.06% |
   | **0.755 (chosen)** | **73.8%** | **93.82%** |
   | 0.9 | 61.9% | 95.14% |

   Above about 0.8 the cascade is *more* accurate than the LLM alone, because on messages the
   student is sure about it is right more often than the LLM is.
6. **Drift.** [`drift.py`](src/apprentice/drift.py) replays a week of traffic. On day 3 the bank
   launches virtual cards and Apple Pay / Google Pay, and about 1 message in 8 is about five intents
   the student has never seen. Two alarms that need no human labels watch the traffic: escalation
   rate well above its first-day baseline, and the LLM answering with intents the student doesn't
   know. The second fires on launch day (6.6% of traffic). That night the student is retrained on
   everything the LLM labelled and recalibrated:

   | Day | Escalated | New intents seen | Cascade accuracy | Without retraining |
   |---|---|---|---|---|
   | 2 | 27.2% | 0.0% | 93.20% | 93.20% |
   | 3 (launch) | 33.6% | 6.6% | 87.80% (alert) | 87.80% |
   | 4 | 23.6% | 0.0% | 90.00% | 87.40% |
   | 6 | 23.2% | 0.0% | 93.40% | 89.00% |

   Launch day itself still costs accuracy: the student confidently files "my virtual card doesn't
   work" under the old card intents, and confident mistakes don't escalate. That is the honest limit
   of any cascade, and why the alert matters.
7. **Service.** [`service.py`](src/apprentice/service.py) puts the cascade behind FastAPI:
   `POST /v1/classify`, `GET /v1/stats` (share answered by the student, LLM spend against sending
   everything to the LLM), `GET /healthz`. Input size is capped. If the LLM fails the request gets a
   502 rather than a half answer.

## Run it

```bash
cd 05-apprentice-distill
pip install -e ".[dev]"

apprentice distill -v              # whole pipeline, about 20 s, offline teacher; fails if a gate is missed
apprentice distill --ship          # ...and copy the model and report into artifacts/
apprentice classify "where is my card"
apprentice serve                   # http://127.0.0.1:8000/docs
apprentice info
pytest
```

```bash
curl -s localhost:8000/v1/classify -H 'content-type: application/json' \
  -d '{"texts": ["I was charged twice for one coffee"]}'
# {"results":[{"label":"transaction_charged_twice","confidence":0.9994,"source":"student"}]}
```

### With a real LLM

```bash
export GEMINI_API_KEY=...                         # free tier is enough; never commit it
export APPRENTICE_GEMINI_MODEL=gemini-3.8-flash   # optional
apprentice distill -v --cache .apprentice/labels.jsonl
```

The pipeline then labels what it buys during active learning, the audit set, the test set and the
week of escalations with Gemini, a few thousand messages in batches of 20. Check your quota before a
full run, or start with `--quick`. The cache means a second run
costs nothing. `APPRENTICE_TEACHER=simulated` forces the offline teacher even with a key set.
`APPRENTICE_PRICE_IN` / `APPRENTICE_PRICE_OUT` (USD per million tokens) change the cost model.

## Design choices

- **Linear SVM, not a small transformer.** A fine-tuned small transformer would likely make the
  student more accurate, but needs a GPU or minutes of CPU to train, a 90 MB model and a deep-learning runtime.
  This student retrains in about a second, which is what makes nightly retraining after an alert
  cheap, and the cascade closes most of the accuracy gap anyway.
- **Calibrate on human labels, not teacher labels.** Fitting the temperature to the LLM's answers
  teaches the student to be confident where the LLM is, including where the LLM is wrong. 600
  audited messages is a day of one person's time, and it is the only human labelling the system needs.
- **The threshold is a business decision made explicit.** `Config.tolerance` says how much accuracy
  below the LLM is acceptable; the curve in the report shows what each choice costs.
- **No pickle anywhere.** The model is numbers in an `.npz`; the label cache is JSONL.

## Limits

- **The numbers above use a simulated teacher**, not a real LLM, so that CI is free and every run is
  reproducible. It returns the true Banking77 label 94% of the time and otherwise one of the three
  intents most similar to it (88% on messages under 30 characters). A real LLM's accuracy on this
  dataset will differ, and so will every number that depends on it. The Gemini path is tested only against a mocked API (batching, the
  schema constraint, retries, rejecting labels outside the list); it has not been run against the
  real Gemini API here.
- Costs are estimates from token counts at assumed prices ($0.30 in, $2.50 out per million tokens,
  700 tokens of prompt per message for the intent list). Batching 20 messages per call shares the
  prompt and makes real labelling cheaper than shown.
- The drift scenario is replayed from Banking77, not real production traffic, and retraining is
  triggered by the alert only; a real system would also retrain on a schedule.
- English only. Student latency was measured on one CPU core of a development machine.

## Stack

Python 3.11+, scikit-learn (LinearSVC), SciPy, NumPy, httpx, FastAPI, Gemini API (JSON-schema
constrained output), pytest, ruff, GitHub Actions.

Data: Banking77 by PolyAI, CC BY 4.0. See [data/banking77/ATTRIBUTION.md](data/banking77/ATTRIBUTION.md).
