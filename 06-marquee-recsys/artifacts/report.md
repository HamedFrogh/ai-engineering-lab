# Marquee report

6,000 simulated users, 2,000 titles, 239,382 watches. Offline metrics are on each user's two most recent watches, which no model saw.

## Offline

| Model | Recall@10 | nDCG@10 | nDCG@10, lightest 25% of users | Catalogue coverage | Novelty (bits) |
|---|---|---|---|---|---|
| Popularity | 4.73% | 0.0284 | 0.0388 | 2.1% | 7.81 |
| Co-watch (item-to-item) | 17.72% | 0.1145 | 0.1529 | 30.2% | 9.095 |
| ALS | 18.71% | 0.1205 | 0.1576 | 32.4% | 9.074 |
| ALS + ranker | 20.69% | 0.1365 | 0.1667 | 30.8% | 8.987 |

Candidates (ALS 100 + co-watch 50 + popular 20) contain 60.9% of the next watches. Re-ranking takes 0.704 ms per user.

Ranker weights (standardised features): als_score +0.547, covisit_with_last_5 +0.399, log_popularity +0.242, als_rank -0.158, log_user_watches -0.138, covisit_score -0.103, log_trending -0.093, same_genre_as_last +0.083, covisit_rank -0.064, genre_share_last_5 +0.063, genre_share_all_time -0.038, covisit_with_last_1 +0.029

## IVF-PQ index (100,000 items, 64 dimensions)

Codes take 8 bytes per item instead of 256 as float32. Built in 1.87 s. Exact search: 0.674 ms per query (one BLAS call).

| nprobe | Recall@10 (re-scored) | Recall@10 (codes only) | Catalogue scanned | ms per query |
|---|---|---|---|---|
| 2 | 97.6% | 69.5% | 0.57% | 0.206 |
| 4 | 99.5% | 65.6% | 0.89% | 0.355 |
| 8 | 99.8% | 56.9% | 1.87% | 0.705 |
| 16 | 99.1% | 42.5% | 4.94% | 1.263 |

## A/B test (3,000 users per arm, 4 sessions each)

| Analysis | Clicks per user, control | Treatment | Lift | 95% CI | p | Users per arm for 80% power |
|---|---|---|---|---|---|---|
| Plain | 1.974 | 2.195 | +11.2% | +5.3% to +17.1% | 0.0002 | 1,707 |
| CUPED | 1.989 | 2.181 | +9.6% | +5.2% to +14.1% | 2e-05 | 980 |

CUPED removed 43% of the variance (pre-period correlation 0.6525). A/A check, 1000 splits: 5.9% significant without CUPED, 6.6% with (expected about 5%).

## Gates

| Gate | Value | Limit | |
|---|---|---|---|
| ranker_ndcg_lift_vs_als_min | 0.1328 | 0.05 | pass |
| als_ndcg_vs_popularity_min | 4.243 | 2.0 | pass |
| ann_recall_at_10_min | 0.9978 | 0.95 | pass |
| ann_scanned_fraction_max | 0.0187 | 0.05 | pass |
| ann_bytes_per_item_max | 8.0 | 16 | pass |
| ab_p_value_max | 2e-05 | 0.05 | pass |
| cuped_variance_reduction_min | 0.4257 | 0.2 | pass |
| aa_false_positive_rate_max | 0.066 | 0.08 | pass |
| offline_online_agree_min | 1 | 1 | pass |
