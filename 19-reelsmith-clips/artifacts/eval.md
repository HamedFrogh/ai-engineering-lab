# Clip picking benchmark

200 generated talks per language, each with 3 to 5 known highlights hidden among rambling stretches (some rambles contain hook words on purpose).

| Language | Picked clips on a highlight | Highlights found | Best clip on a highlight | Without word lists | Random windows | Evenly spaced | Median clip |
|---|---|---|---|---|---|---|---|
| en | 95% | 99% | 98% | 83% / 97% | 13% / 26% | 15% / 31% | 26.2 s |
| ru | 93% | 99% | 94% | 79% / 98% | 13% / 31% | 13% / 34% | 22.9 s |

The last three columns show clips on a highlight / highlights found. "Without word lists" is the same picker using only questions, numbers, pace, pauses, distinct words and length, which is what videos in languages without word lists (Persian, Kazakh) get.

All gates pass.
