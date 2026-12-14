# Sentinel report

20,891 accounts, 4.3% fraud in 110 rings, 50% of ring members camouflaged; 30,060 device links, 119,543 transfers. Train on accounts that joined before day 84 (15% of their fraud not reported yet); test on everyone who joined after. Mean ± std over seeds [0, 1, 2].

| Detector | PR-AUC | Recall at 1% false positives | Camouflaged fraud caught at 1% FP | Precision of top 150 | Fraud in top 150 |
|---|---|---|---|---|---|
| Rule: device sharing + signup burst | 0.040 ± 0.004 | 0% ± 0% | 0% ± 0% | 0% ± 0% | 0% ± 0% |
| Gradient boosting, account features | 0.617 ± 0.025 | 55% ± 3% | 10% ± 2% | 70% ± 7% | 53% ± 4% |
| + hand-made graph features | 0.448 ± 0.024 | 43% ± 6% | 13% ± 4% | 57% ± 6% | 43% ± 5% |
| + neighbour-averaged features (SIGN) | 0.766 ± 0.016 | 70% ± 4% | 47% ± 2% | 83% ± 6% | 63% ± 7% |
| Relational GraphSAGE (NumPy) | 0.720 ± 0.040 | 68% ± 5% | 47% ± 4% | 77% ± 7% | 59% ± 8% |
| GraphSAGE + SIGN, rank average | 0.805 ± 0.018 | 74% ± 2% | 52% ± 6% | 86% ± 10% | 65% ± 4% |

## The largest suspected ring in the review queue (seed 0)

- 11 accounts, 11 truly fraud (5 camouflaged), 11 from the same real ring
- 34 shared-device links and 10 transfer links among them; all joined within 2.7 days
- account-only model scores: [0.903, 0.839, 0.825, 0.109, 0.834, 0.012, 0.283, 0.939, 0.849, 0.018, 0.019]
- graph ensemble scores (rank): [0.988, 0.985, 0.984, 0.979, 0.979, 0.973, 0.972, 0.971, 0.967, 0.965, 0.962]
