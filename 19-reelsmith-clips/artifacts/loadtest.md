# Load test

| | |
|---|---|
| Database | sqlite |
| People at once | 16 |
| Uploads each, at the same moment | 3 videos of 330.0 s |
| Workers | 3 (plus one that dies holding a job) |
| Uploads accepted | 32 (expected 32) |
| Refused: not enough minutes | 16 (expected 16) |
| Other errors | 0 |
| Balances that don't add up | 0 |
| Balances below zero | 0 |
| Videos not finished | 0 |
| Dead worker's job picked up again | yes |
| Renders finished | 32 of 32 |
| Upload time p50 / p95 | 2620.7 / 2775.3 ms |
| Page time p95 while workers are busy | 18.6 ms |
| All videos analysed after | 23.9 s |
| Everything done after | 60.9 s |

All gates pass.
