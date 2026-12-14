"""Gates for the load test and the summary evaluation, and the Markdown report."""

from __future__ import annotations

from . import evaluation

WAIT_P95_GATE_S = 60  # stand-in speech model, 3 workers, 48 notes queued at once on a CI machine


def load_failures(r: dict) -> list[str]:
    bad: list[str] = []

    def gate(ok: bool, text: str):
        if not ok:
            bad.append(text)

    h = r["http"]
    gate(h["done"] == h["notes"], f"{h['notes'] - h['done']} notes didn't finish: {h['not_done'][:3]}")
    gate(h["cross_person_leaks"] == 0, f"{h['cross_person_leaks']} transcripts contain someone else's audio")
    gate(h["transcripts_with_missing_or_extra_parts"] == 0, "some transcripts have missing or extra parts")
    gate(h["notes_with_duplicate_segments"] == 0, "some transcripts have duplicate segments")
    gate(h["notes_missing_the_action_item"] == 0, "some summaries missed the action item")
    gate(h["people_charged_wrong_minutes"] == 0, "some people were charged the wrong number of minutes")
    gate(h["notes_with_wrong_audio_kept"] == 0, "audio was kept or deleted against the person's choice")
    gate(not h["leftover_temp_files"], f"temporary files left behind: {h['leftover_temp_files'][:3]}")
    gate(h["pieces_transcribed_twice"] == 0, "some audio was transcribed twice")
    gate(h["wait_p95_s"] <= WAIT_P95_GATE_S, f"p95 wait {h['wait_p95_s']} s > {WAIT_P95_GATE_S} s")
    for p in h["probes"]:
        gate(p["ok"], f"probe '{p['probe']}': expected {p['expected']}, got {p['got']}")
    c = r["crash"]
    gate(c["worker_stopped_mid_note"], "the crash test didn't stop the worker")
    gate(not c["another_worker_took_it_before_the_lease_ran_out"], "a note was taken while its worker held it")
    gate(c["picked_up_after_lease"] and c["status"] == "done", "the note wasn't finished after the crash")
    gate(c["segments_found"] == c["segments_expected"], f"after the crash: {c['segments_found']} segments")
    gate(c["duplicate_segments"] == 0, "duplicate segments after the crash")
    gate(c["minutes_charged"] == c["minutes_expected"], f"charged {c['minutes_charged']} minutes after the crash")
    t = r["two_workers"]
    gate(t["done"] == t["notes"], "two workers: not every note finished")
    gate(t["pieces_transcribed"] == t["pieces_expected"], f"two workers transcribed {t['pieces_transcribed']} parts")
    gate(t["pieces_transcribed_twice"] == 0, "two workers transcribed the same audio twice")
    s = r["stale"]
    gate(not s["finished_too_early"], "an active recording was finished")
    gate(s["finished_after_quiet_period"] and s["status"] == "done", "an abandoned recording wasn't finished")
    gate(s["has_transcript"], "the abandoned recording has no transcript")
    return bad


def load_markdown(r: dict) -> str:
    h = r["http"]
    lines = [
        f"## Load test ({r['database']}, {r['workers']} workers)",
        "",
        f"{h['people']} people at once made {h['notes']} notes ({h['recorded_live']} recorded live in pieces, "
        f"{h['uploaded']} uploaded), {h['audio_minutes']} minutes of real audio files made with ffmpeg, cut into "
        "1-minute parts. The speech model is a stand-in that reads a tag hidden in each file.",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| Notes finished | {h['done']} / {h['notes']} |",
        f"| Transcripts containing someone else's audio | {h['cross_person_leaks']} |",
        f"| Transcripts with missing or extra parts | {h['transcripts_with_missing_or_extra_parts']} |",
        f"| Duplicate segments | {h['notes_with_duplicate_segments']} |",
        f"| Summaries missing the spoken action item | {h['notes_missing_the_action_item']} |",
        f"| People charged the wrong minutes | {h['people_charged_wrong_minutes']} |",
        f"| Audio kept or deleted against the person's choice | {h['notes_with_wrong_audio_kept']} |",
        f"| Audio parts transcribed twice | {h['pieces_transcribed_twice']} of {h['pieces_transcribed']} |",
        f"| Wait from upload to finished note, p50 / p95 | {h['wait_p50_s']} s / {h['wait_p95_s']} s "
        f"(gate {WAIT_P95_GATE_S} s) |",
        "",
        "Things that must be refused or handled:",
        "",
    ]
    grouped: dict[str, list[bool]] = {}
    for p in h["probes"]:
        grouped.setdefault(p["probe"], []).append(p["ok"])
    for name, oks in grouped.items():
        lines.append(f"- {'✅' if all(oks) else '❌'} {name}" + (f" ({len(oks)} times)" if len(oks) > 1 else ""))
    c, t, s = r["crash"], r["two_workers"], r["stale"]
    lines += [
        "",
        f"- {'✅' if c['status'] == 'done' and c['duplicate_segments'] == 0 else '❌'} A worker stopped dead while "
        f"transcribing part 2 of 3; nobody touched the note until its lease ran out, then another worker finished it: "
        f"{c['segments_found']}/{c['segments_expected']} segments, {c['duplicate_segments']} duplicates, "
        f"{c['minutes_charged']} minutes charged (should be {c['minutes_expected']}).",
        f"- {'✅' if t['pieces_transcribed_twice'] == 0 and t['done'] == t['notes'] else '❌'} Two workers on one "
        "queue "
        f"of {t['notes']} notes: {t['pieces_transcribed']} parts transcribed (expected {t['pieces_expected']}), "
        f"{t['pieces_transcribed_twice']} twice.",
        f"- {'✅' if s['status'] == 'done' and not s['finished_too_early'] else '❌'} A recording whose browser "
        "vanished was finished and transcribed after 20 quiet minutes, and not before.",
    ]
    bad = load_failures(r)
    lines += ["", "All gates pass." if not bad else "Failing: " + "; ".join(bad)]
    return "\n".join(lines) + "\n"


def eval_markdown(r: dict) -> str:
    def row(name, x):
        return (
            f"| {name} | {x['meetings']} | {x['gold_action_items']} | {x['action_recall']} | {x['action_precision']} | "
            f"{x['owner_accuracy']} | {x['due_accuracy']} | {x['decision_recall']} | {x['grounded']} |"
        )

    lines = [
        "## Summary quality (local summariser, no AI)",
        "",
        "| Test set | Meetings | Action items | Found (recall) | Correct (precision) | Owner right | Due date right | "
        "Decisions found | Points at the right moment |",
        "|---|---|---|---|---|---|---|---|---|",
        row("Synthetic English, speech-to-text noise", r["synthetic"]["en"]),
        row("Synthetic Russian, speech-to-text noise", r["synthetic"]["ru"]),
        row("Synthetic English, clean text", r["synthetic"]["en_no_noise"]),
    ]
    for lang, x in r["heldout"].items():
        lines.append(row(f"Held-out, hand-written ({lang})", x))
    lines += [
        "",
        "Gates on the synthetic sets: " + ", ".join(f"{k} ≥ {v}" for k, v in evaluation.GATES.items()) + ".",
        "The held-out transcripts were written after the rules were finished and were not used to tune them; "
        "they are small, so treat their numbers as rough.",
    ]
    for lang, x in r["heldout"].items():
        if x["example_misses"]:
            lines.append(f"\nHeld-out {lang} misses: " + "; ".join(x["example_misses"]))
        if x["example_extras"]:
            lines.append(f"\nHeld-out {lang} extra items: " + "; ".join(x["example_extras"]))
    bad = evaluation.failures(r)
    lines += ["", "All gates pass." if not bad else "Failing: " + "; ".join(bad)]
    return "\n".join(lines) + "\n"
