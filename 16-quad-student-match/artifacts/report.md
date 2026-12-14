# Quad safety audit

1,500 simulated students at 3 universities (sqlite), 3,000 rounds of browsing, liking, blocking, reporting and chatting, checked against an independent oracle. Took 68.3 s.

| Check | Result |
|---|---|
| Profiles shown in discovery | 62,922 in 3,000 searches, **0** broke a rule |
| Likes for pairs that aren't allowed (blocked, unverified, under-18 in dating, ...) | 2,547 tried, **0** accepted |
| Messages from outsiders, after unmatch, block or ban | 1,527 tried, **0** accepted |
| Matches | 698 made, 0 without two likes, 0 mutual likes missed |
| Two people liking each other at the same moment | 100 of 100 pairs got exactly one match |
| Like limit (60 a day) | 60 of 80 accepted |
| Message limit (10 a minute) | 10 of 25 accepted, next one fine a minute later: True |
| Banned users (20) | 0 live matches, 0 sessions, shown 0 times |
| Deleted accounts (25) | 0 rows left anywhere |
| Student card photos (60) | stored unencrypted: 0, kept after review: 0, left after 14 days: 0 |
| Under-18s approved with dating open | 0 |
| Still verified after 31 August | 0 |
| Discovery speed | p50 0.64 ms, p95 31.39 ms |

## Gates

All gates pass.
