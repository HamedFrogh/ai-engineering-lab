# Sentinel: catch payment-fraud rings that hide behind normal-looking accounts

Fraud rings in payments, marketplaces and lending open dozens of accounts, and the careful ones
make half of them look ordinary: normal amounts, verified phones, a few everyday transfers. A model
that scores each account on its own sees nothing. The ring gives itself away only in how its
accounts connect: shared devices, money passed along a chain, sign-ups in the same few days.
Sentinel compares account-only gradient boosting with graph methods on a simulated payments
network, including a relational GraphSAGE written from scratch in NumPy, and serves a review queue
over an API that can score a brand-new account the moment it appears.

| Detector (test accounts that joined after the training cut-off, 3 seeds) | PR-AUC | Camouflaged fraud caught at 1% false positives | Precision of the top 150 |
|---|---|---|---|
| Rule: many accounts on one device, or a sign-up burst | 0.040 | 0% | 0% |
| Gradient boosting on account features | 0.617 | 10% | 70% |
| + hand-made graph features (degrees, shared-device counts) | 0.448 | 13% | 57% |
| + neighbour-averaged features (SIGN) | 0.766 | 47% | 83% |
| Relational GraphSAGE (NumPy) | 0.720 | 47% | 77% |
| **GraphSAGE + SIGN, rank average** | **0.805** | **52%** | **86%** |

All numbers are means over three simulated worlds from [`artifacts/report.md`](artifacts/report.md).
`sentinel report --seeds 3 --write` rebuilds it in about 4 minutes, and CI retrains every detector
on one seed and fails if any of 4 gates is missed.

One ring from the review queue (seed 0): 11 accounts, all fraud, 5 of them camouflaged. The
account-only model scored five of the eleven between 0.01 and 0.28, below any sensible
threshold. The graph ensemble ranks all 11 in the top 4% of accounts, because they share 34
device links, pass money along 10 transfers and all signed up within 2.7 days.

## Why a simulated world

Real fraud labels are private, and the public sets either have no graph or no rings. The simulator
(`simulate.py`) builds the hard parts on purpose, so the comparison means something:

- **20,891 accounts** in friend circles, **110 rings** of 4 to 12 members, 4.3% fraud.
- **Camouflage:** half the ring members get ordinary amounts, verification and cover transfers to
  innocent accounts.
- **Confounders:** shared kiosk devices used by 10 to 40 innocent people each, and families
  sharing one phone. These make "many accounts on one device" a poor signal on its own.
- **Real-world labels:** a temporal split (train on accounts that joined before day 84, test on
  later ones), with 15% of the training fraud not yet reported, as with chargebacks that arrive late.

## How it works

```
accounts + device links + transfers
        │
        ├─ account features (12) ───────────────► gradient boosting            (baseline)
        ├─ + degree / shared-device features ───► gradient boosting
        ├─ + SIGN: features averaged over device ► gradient boosting  ─┐
        │    and transfer neighbours, 1 and 2 hops                     ├─ rank average ─► review queue
        └─ relational GraphSAGE (NumPy) ───────────────────────────────┘
             h' = ReLU(W_self h + W_device mean(h over device-mates)
                       + W_transfer mean(h over transfer partners))
             2 layers, hand-written backprop, Adam, class-balanced loss,
             early stopping on validation PR-AUC, best of 3 random starts
```

- **GraphSAGE from scratch** (`sage.py`): separate weights for each relation, because sharing a
  phone and sending money mean different things. The backward pass is hand-written and checked
  against finite differences. Training takes about 70 seconds on one CPU core.
- **Inductive scoring** (`scorer.py`): the model learns how to combine a node with its neighbours,
  not an embedding per account, so a new account is scored as soon as it has links. The API inserts
  it, rescores the graph and explains the result with its device-mates and transfer partners.
- **Metrics that match the job:** PR-AUC because fraud is rare; recall at a 1% false-positive rate;
  how many camouflaged members are caught, since those are the point; and precision of the top 150,
  a day's work for a review team.

## What the numbers say, honestly

- **The graph is what finds camouflaged fraud.** Account-only boosting catches 10% of camouflaged
  members at 1% false positives; anything that looks at neighbours catches 47 to 52%.
- **The simple graph method beats the clever one.** SIGN (average the neighbours' features, then
  boost) is the strongest single model, and GraphSAGE is less stable across seeds (±0.04 PR-AUC).
  The two make different mistakes, so their average has the highest mean, though on one of
  the three seeds SIGN alone edged it out.
- **Naive graph features made things worse** (0.448 vs 0.617). Degrees and shared-device counts
  mostly flag kiosk users and families, which is exactly why the confounders are in the simulator.
- **The rule alone is useless here** (0.040), for the same reason.

## Run it

```bash
pip install -e ".[dev]"
sentinel report --seeds 3 --write   # every detector on three worlds, ~4 min, writes artifacts/
sentinel check                      # gates on the committed report
sentinel train                      # train and save the GraphSAGE scorer (~80 s)
sentinel queue --limit 10           # today's review queue
sentinel serve --port 8000          # then:
curl -s 'localhost:8000/v1/queue?limit=5'
curl -s localhost:8000/v1/accounts/20592              # score, device-mates, transfer partners, suspected ring
curl -s -X POST localhost:8000/v1/accounts -H 'content-type: application/json' \
  -d '{"features": {"account_age_days": 1, "transfers_out": 1}, "new_devices": 1,
       "transfers": [{"counterparty": 20592, "amount": 40}]}'
```

Everything runs offline; there are no API keys.

## Limits

- The data is simulated. The simulator is built to be hard in realistic ways, but real fraud has
  patterns it doesn't, and the absolute numbers will not carry over.
- The API serves GraphSAGE alone; the stronger ensemble with SIGN and boosting runs in batch.
- A brand-new account with one payment to a flagged account still scores low: the model learned
  that ring evidence comes mostly from shared devices and repeated transfers, not one payment.
- Training is full-batch on one graph snapshot. A production system would sample neighbourhoods
  (as PyG or DGL do), update the graph as a stream and retrain on a schedule.
- Three seeds give a rough spread, not a confidence interval.

## Stack

Python 3.11+, NumPy (GraphSAGE and its backprop), SciPy sparse matrices, scikit-learn
(HistGradientBoosting), FastAPI and Uvicorn, pytest, Ruff, GitHub Actions.
