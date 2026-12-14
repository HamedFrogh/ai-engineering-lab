"""Gates on the audit results, and the Markdown report."""

from __future__ import annotations

import json
from pathlib import Path

GATES = [
    ("shown_violations", "==", 0, "profiles shown that break a rule"),
    ("forbidden_likes_accepted", "==", 0, "likes accepted for a pair that isn't allowed"),
    ("forbidden_messages_accepted", "==", 0, "messages accepted that shouldn't be"),
    ("matches_without_two_likes", "==", 0, "matches without two likes behind them"),
    ("mutual_likes_without_match", "==", 0, "mutual likes that didn't become a match"),
    ("live_matches_between_blocked", "==", 0, "live matches between people who blocked each other"),
    ("banned_live_matches", "==", 0, "live matches left for banned users"),
    ("banned_sessions_left", "==", 0, "sessions left for banned users"),
    ("banned_shown_in_discovery", "==", 0, "banned users shown in discovery"),
    ("rows_left_after_deletion", "==", 0, "rows left after account deletion"),
    ("id_photos_stored_unencrypted", "==", 0, "ID photos stored without encryption"),
    ("id_photos_kept_after_review", "==", 0, "ID photos kept after review"),
    ("id_photos_left_after_14_days", "==", 0, "unreviewed ID photos older than 14 days"),
    ("minors_approved_with_dating_open", "==", 0, "under-18s approved with dating left open"),
    ("verified_after_31_august", "==", 0, "verifications that outlived 31 August"),
    ("profiles_shown", ">=", 5000, "profiles shown (the audit must exercise discovery)"),
    ("matches_made", ">=", 50, "matches made"),
    ("messages_sent", ">=", 300, "messages sent"),
    ("forbidden_likes_tried", ">=", 500, "forbidden likes tried"),
    ("forbidden_messages_tried", ">=", 300, "forbidden messages tried"),
    ("discover_p95_ms", "<=", 250, "discovery p95 latency in ms"),
]


def failures(result: dict) -> list[str]:
    out = []
    for key, op, target, label in GATES:
        value = result.get(key)
        ok = value is not None and (
            (op == "==" and value == target) or (op == ">=" and value >= target) or (op == "<=" and value <= target)
        )
        if not ok:
            out.append(f"{label}: {value} (needs {op} {target})")
    likes_ok = result.get("likes_accepted") == result.get("likes_limit") and result.get("likes_tried", 0) > result.get(
        "likes_limit", 0
    )
    if not likes_ok:
        out.append(f"like limit: {result.get('likes_accepted')} accepted of {result.get('likes_tried')} tried")
    if result.get("messages_accepted") != result.get("messages_per_minute_limit") or not result.get(
        "message_allowed_after_a_minute"
    ):
        out.append(f"message limit: {result.get('messages_accepted')} accepted in a minute")
    if result.get("race_pairs_with_exactly_one_match") != result.get("race_pairs"):
        out.append(
            f"simultaneous likes: {result.get('race_pairs_with_exactly_one_match')} of {result.get('race_pairs')} "
            "made exactly one match"
        )
    return out


def markdown(result: dict) -> str:
    r = result
    lines = [
        "# Quad safety audit",
        "",
        f"{r['users']:,} simulated students at 3 universities ({r['database']}), {r['rounds']:,} rounds of browsing, "
        f"liking, blocking, reporting and chatting, checked against an independent oracle. Took {r['seconds']} s.",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| Profiles shown in discovery | {r['profiles_shown']:,} in {r['discover_calls']:,} searches, "
        f"**{r['shown_violations']}** broke a rule |",
        f"| Likes for pairs that aren't allowed (blocked, unverified, under-18 in dating, ...) | "
        f"{r['forbidden_likes_tried']:,} tried, **{r['forbidden_likes_accepted']}** accepted |",
        f"| Messages from outsiders, after unmatch, block or ban | {r['forbidden_messages_tried']:,} tried, "
        f"**{r['forbidden_messages_accepted']}** accepted |",
        f"| Matches | {r['matches_made']:,} made, {r['matches_without_two_likes']} without two likes, "
        f"{r['mutual_likes_without_match']} mutual likes missed |",
        f"| Two people liking each other at the same moment | {r['race_pairs_with_exactly_one_match']} of "
        f"{r['race_pairs']} pairs got exactly one match |",
        f"| Like limit ({r['likes_limit']} a day) | {r['likes_accepted']} of {r['likes_tried']} accepted |",
        f"| Message limit ({r['messages_per_minute_limit']} a minute) | {r['messages_accepted']} of "
        f"{r['messages_tried_in_a_minute']} accepted, next one fine a minute later: "
        f"{r['message_allowed_after_a_minute']} |",
        f"| Banned users ({r['banned']}) | {r['banned_live_matches']} live matches, "
        f"{r['banned_sessions_left']} sessions, "
        f"shown {r['banned_shown_in_discovery']} times |",
        f"| Deleted accounts ({r['accounts_deleted']}) | {r['rows_left_after_deletion']} rows left anywhere |",
        f"| Student card photos ({r['id_photos_uploaded']}) | stored unencrypted: "
        f"{r['id_photos_stored_unencrypted']}, kept after review: {r['id_photos_kept_after_review']}, "
        f"left after 14 days: {r['id_photos_left_after_14_days']} |",
        f"| Under-18s approved with dating open | {r['minors_approved_with_dating_open']} |",
        f"| Still verified after 31 August | {r['verified_after_31_august']} |",
        f"| Discovery speed | p50 {r['discover_p50_ms']} ms, p95 {r['discover_p95_ms']} ms |",
        "",
    ]
    if r.get("violation_kinds"):
        lines += ["Rule breaks by kind: " + ", ".join(f"{k} {v}" for k, v in r["violation_kinds"].items()), ""]
    fails = failures(r)
    lines += ["## Gates", ""]
    lines += [f"- FAIL: {f}" for f in fails] if fails else ["All gates pass."]
    return "\n".join(lines) + "\n"


def write(result: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (folder / "report.md").write_text(markdown(result), encoding="utf-8")
