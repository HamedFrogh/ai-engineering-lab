# Marquee: a two-stage recommender, tested offline and in a simulated A/B test

Most recommender demos stop at "matrix factorisation gets recall X on MovieLens". Production
recommenders are a pipeline: several cheap retrievers find a few hundred candidates out of the
catalogue, a ranker orders them using features ALS can't see, a vector index makes retrieval fast,
and nothing ships until an A/B test says users actually click more. Marquee builds that whole loop
in NumPy, SciPy and scikit-learn, and checks every stage in CI.

| What | Result |
|---|---|
| ALS + learned ranker vs ALS alone, offline | **nDCG@10 +13%** (0.1365 vs 0.1205), recall@10 20.7% vs 18.7% |
| Same change, A/B test on 6,000 simulated users | **+9.6% clicks per user** (95% CI +5.2% to +14.1%, p = 2e-5) |
| CUPED variance reduction | **43% less variance**: 980 users per arm for 80% power instead of 1,707 |
| A/A sanity check, 1,000 splits | 5.9% false positives without CUPED, 6.6% with (about 5% expected) |
| IVF-PQ index, 100,000 items × 64 dimensions | **99.8% recall@10** scanning 1.9% of the catalogue, 8 bytes per item instead of 256 |

All numbers come from [`artifacts/report.md`](artifacts/report.md), which CI rebuilds from scratch
(about 30 seconds) and fails if any of 9 gates is missed.

## Why a simulated world

Real logs can tell you what users did with the recommendations they were shown. They can't tell you
what they would have clicked on a slate you never showed them, so on public data you can't run an
A/B test, only replay. [`world.py`](src/marquee/world.py) simulates 6,000 users and 2,000 titles in 12
genres where the truth is known:

- every user has a long-run taste (one to three genres) and a **mood**: they watch in runs of a few
  titles from one genre before moving on, the way people binge;
- popularity has a long tail, and heavier users click more;
- clicks follow a **position-biased** model: a title in slot 1 is examined about three times as often as one
  in slot 8, so the order of a slate matters, not just its contents.

Offline evaluation uses only the logged history, exactly as it would on real data. The A/B test asks
the world. Watching in runs is what gives the ranker something to learn that ALS misses; how strong
that effect is was chosen for the simulation, so the size of the lift is a property of this world,
not a prediction for yours.

## How it works

```
  watch history ──► ALS (long-run taste) ──────► top 100 ┐
                ──► co-watch item-to-item ─────► top 50  ├─► ~160 candidates ──► ranker (12 features) ──► top 10
                ──► popularity ────────────────► top 20  ┘                       logistic regression
                                                                                 trained on "what did they watch next"
  ALS item vectors ──► IVF-PQ index (for catalogues where scoring every title is too slow)
```

1. **Retrieval** ([`retrieval.py`](src/marquee/retrieval.py)). Implicit-feedback ALS (Hu, Koren and
   Volinsky 2008) with exact alternating least squares, so each user's solve touches only the titles
   they watched. Co-watch similarity keeps each title's 100 nearest neighbours. ALS can also
   **fold in** a brand-new user from a handful of watches with one 16×16 solve, which is how the
   service handles cold start without retraining.
2. **Candidates and features** ([`rank.py`](src/marquee/rank.py)). The three retrievers together
   contain 61% of what users actually watch next. For each candidate the ranker sees ALS score and
   rank, co-watch score and rank, popularity, trending, how much of the user's history and of their
   **last five watches** is in that genre, and co-watch similarity to the last five and the last one.
3. **Ranker.** A logistic regression on standardised features, trained on 3,000 users with their next
   two watches as labels (time-based split: the ranker never sees the future). Its weights read like
   a story: ALS score +0.55, similarity to the last five watches +0.40, popularity +0.24. Recency is
   the second-strongest signal. Gradient-boosted trees did no better here, and a linear model trains
   in a second and saves as plain numbers.
4. **Offline evaluation** ([`metrics.py`](src/marquee/metrics.py)) on each user's two most recent
   watches, which no model saw:

   | Model | Recall@10 | nDCG@10 | nDCG@10, lightest 25% of users | Catalogue coverage |
   |---|---|---|---|---|
   | Popularity | 4.7% | 0.0284 | 0.0388 | 2.1% |
   | Co-watch | 17.7% | 0.1145 | 0.1529 | 30.2% |
   | ALS | 18.7% | 0.1205 | 0.1576 | 32.4% |
   | **ALS + ranker** | **20.7%** | **0.1365** | **0.1667** | 30.8% |

   The ranker gives up a little catalogue coverage: it leans on popularity, a known trade-off worth
   watching in a real system.
5. **A/B test** ([`experiment.py`](src/marquee/experiment.py)). Users are split 50/50; control gets
   ALS slates, treatment the re-ranked slates; the metric is clicks per user over four sessions.
   **CUPED** (Deng et al. 2013) uses each user's clicks in the week *before* the test, when everyone
   saw control, to subtract variance unrelated to the treatment. Same users, same test, a confidence
   interval about 25% narrower, and 43% fewer users needed for the same power. An **A/A check**
   splits users who all saw control 1,000 ways to confirm the test calls about 5% of them
   significant. The offline and online results agree in direction, which CI also checks.
6. **Vector index** ([`ann.py`](src/marquee/ann.py)). IVF-PQ, the design behind FAISS's
   `IndexIVFPQ`, written from scratch. Maximum inner product search is turned into nearest-neighbour
   search by adding one coordinate, sqrt(M² − |x|²), to every item. k-means splits the catalogue
   into 256 cells; each item's residual is compressed to 8 one-byte codes; distances come from
   lookup tables; the best 100 are re-scored exactly:

   | nprobe | Recall@10 | Recall@10, codes only | Catalogue scanned |
   |---|---|---|---|
   | 2 | 97.6% | 69.5% | 0.6% |
   | 8 | 99.8% | 56.9% | 1.9% |
   | 16 | 99.1% | 42.5% | 4.9% |

   Codes alone are lossy: re-scoring is what makes it accurate, and the "codes only" recall falling
   as more cells are scanned shows why (more approximate candidates crowd out the right ones).
7. **Service** ([`service.py`](src/marquee/service.py)), FastAPI over the shipped model:
   recommendations for a known user (optionally without re-ranking, to compare), for a new user
   from their recent watches, and "because you watched" neighbours. The model is saved as plain
   arrays in `.npz` files and loaded with `allow_pickle=False`.

## Run it

```bash
cd 06-marquee-recsys
pip install -e ".[dev]"

marquee build -v            # simulate, train, evaluate, benchmark, A/B test; fails if a gate is missed
marquee build --ship        # ...and copy the model and report into artifacts/
marquee recommend --user 42
marquee recommend --items 5 17 230     # cold start: a new user who watched three titles
marquee serve               # http://127.0.0.1:8000/docs
pytest
```

```text
$ marquee recommend --user 42 -k 5
user 42, 17 watches, most recent: 576 (animation), 1527 (animation), 377 (drama), 1706 (animation), 673 (drama)
  ALS only   190 (animation), 1801 (animation), 248 (drama), 1833 (animation), 19 (animation)
  re-ranked  248 (drama), 190 (animation), 1801 (animation), 1833 (animation), 1045 (animation)
```

```bash
curl -s localhost:8000/v1/recommendations -H 'content-type: application/json' \
  -d '{"recent_items": [5, 17, 230], "k": 3}'
# {"items":[{"item":501,"genre":"romance"},{"item":1929,"genre":"romance"},{"item":1582,"genre":"romance"}]}
```

## Limits

- **The data is simulated**, for the reason above. The pipeline takes any (user, item, time) log, but
  the A/B test needs the simulated world. On real data you'd swap it for a real experiment.
- The world's binge behaviour is what the ranker exploits; the size of the lift depends on it.
- In pure NumPy the IVF-PQ search loop runs in Python per query, so at 100,000 items it is about as
  fast as exact search done in one BLAS call. The index earns its place on scanned items and memory,
  which is what decides speed in a compiled implementation and at millions of items.
- The A/A false-positive rate comes from re-splitting one set of outcomes, and a normal
  approximation; 6.6% on 1,000 splits is slightly above 5%. CI fails above 8%.
- One ranking model and one experiment metric. No diversity re-ranking, no feature store, no
  sequential testing.

## Stack

Python 3.11+, NumPy, SciPy (sparse matrices, statistics), scikit-learn (logistic regression),
FastAPI, pytest, ruff, GitHub Actions.
