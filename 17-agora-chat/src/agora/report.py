"""Gates on the load test, and the markdown report."""

from __future__ import annotations

TTFT_P95_GATE_MS = 2000


def failures(r: dict) -> list[str]:
    m, up = r["main"], r["upstream"]
    bad = []

    def gate(ok: bool, text: str):
        if not ok:
            bad.append(text)

    gate(m["server_errors"] == 0, f"{m['server_errors']} server errors")
    gate(m["streams_without_end"] == 0, f"{m['streams_without_end']} answers that never finished")
    gate(m["answered"] >= 0.95 * m["requests"], f"only {m['answered']} of {m['requests']} answered")
    gate(m["rescued_by_fallback"] >= 1, "fallback never rescued an answer")
    gate(m["stored_mismatches"] == 0, f"{m['stored_mismatches']} stored answers differ from what was streamed")
    gate(m["answered_right_person"] == m["answered_total"], "an answer was meant for someone else")
    gate(m["with_image_ended_cleanly"] == m["with_image"], "an image question never finished")
    gate(
        m["answered"] + m["cut_off_mid_answer"] + m["refused_with_message"] == m["requests"],
        "some questions ended without an answer or a message",
    )
    # The load test waits 1 s for a first word before moving to the next model, so a question rescued
    # from a hung model starts after at least 1 s. p95 under 2 s means fallback stays quick under load.
    gate(
        m["ttft_p95_ms"] is not None and m["ttft_p95_ms"] <= TTFT_P95_GATE_MS,
        f"first word p95 {m['ttft_p95_ms']} ms (gate {TTFT_P95_GATE_MS} ms)",
    )
    gate(up["cap_violations"] == 0, f"{up['cap_violations']} free-quota caps exceeded")
    gate(up["images_sent_to_blind_models"] == 0, "an image went to a model that can't see")
    gate(up["requests_mixing_two_people"] == 0, "a request mixed two people's chats")
    gate(r["long_chat"]["requests_over_budget"] == 0, "a long chat was sent past the model's budget")
    gate(r["long_chat"]["answered"] == r["long_chat"]["messages"], "the long chat went unanswered")
    gate(r["stop"]["saved_as_stopped"] == r["stop"]["pressed"], "a stopped answer was not saved as stopped")
    b = r["burst"]
    gate(
        b["accepted"] == b["limit"] and b["refused_429"] == b["sent"] - b["limit"], f"burst let {b['accepted']} through"
    )
    i = r["isolation"]
    gate(i["leaks"] == 0, f"{i['leaks']} of {i['probes']} probes reached someone else's data")
    gate(i["csrf_blocked"] and i["anonymous_blocked"], "CSRF or sign-in check missing")
    gate(i["victim_chats_intact"] == i["victim_chats"], "someone else's chat was changed")
    gate(r["all_busy"]["honest_busy_message"] == r["all_busy"]["sent"], "no honest message when every model is out")
    return bad


def markdown(r: dict) -> str:
    m, up, i = r["main"], r["upstream"], r["isolation"]
    caps = up["caps"]
    cap_lines = "; ".join(
        f"{n}: {c['requests']} sent (cap {c['per_day_cap']}), "
        f"busiest minute {c['max_in_any_minute']} (cap {c['per_minute_cap']})"
        for n, c in caps.items()
    )
    by_model = ", ".join(f"{k} {v}" for k, v in m["answered_by"].items())
    bad = failures(r)
    rows = [
        ("Questions sent at once", f"{m['requests']} from {r['users']} people, {m['with_image']} with an image"),
        (
            "Questions with an image answered by a model that can see",
            f"{m['with_image_answered']} of {m['with_image']}",
        ),
        ("Answered", f"{m['answered']} ({m['rescued_by_fallback']} only because fallback moved to another model)"),
        ("Cut off mid-answer (kept, marked)", str(m["cut_off_mid_answer"])),
        ("No model could answer, clear message shown", str(m["refused_with_message"])),
        ("Server errors / answers that never ended", f"{m['server_errors']} / {m['streams_without_end']}"),
        ("Time to first word", f"p50 {m['ttft_p50_ms']} ms, p95 {m['ttft_p95_ms']} ms"),
        (
            "Stored answer equals streamed answer",
            f"{m['stored_checked'] - m['stored_mismatches']} of {m['stored_checked']}",
        ),
        ("Answer was for the person who asked", f"{m['answered_right_person']} of {m['answered_total']}"),
        ("Free-quota caps exceeded (upstream's own log)", f"**{up['cap_violations']}**. {cap_lines}"),
        ("Images sent to a model that can't see", f"**{up['images_sent_to_blind_models']}**"),
        ("Requests mixing two people's chats", f"**{up['requests_mixing_two_people']}**"),
        (
            "Very long chat (6 x 27k characters) sent past the budget",
            f"**{r['long_chat']['requests_over_budget']}** times",
        ),
        ("Stop pressed mid-answer, partial answer saved", f"{r['stop']['saved_as_stopped']} of {r['stop']['pressed']}"),
        (
            "Burst of 12 messages, limit 6 a minute",
            f"{r['burst']['accepted']} accepted, {r['burst']['refused_429']} refused",
        ),
        (
            "Attempts to read, rename, delete or reuse someone else's chats and files",
            f"{i['probes']} tried, **{i['leaks']}** worked",
        ),
        (
            "Every model out (quota used, local model down)",
            f"{r['all_busy']['honest_busy_message']} of {r['all_busy']['sent']} got a clear 'busy' message",
        ),
    ]
    out = [
        "# Agora load test",
        "",
        f"{r['users']} simulated people on {r['database']}, against fake Gemini, OpenRouter and Ollama servers "
        "that speak the real wire formats and fail on purpose (429s, 5xx, hangs, answers that break off). "
        f"Took {r['elapsed_s']} s.",
        "",
        "| Check | Result |",
        "|---|---|",
        *[f"| {a} | {b} |" for a, b in rows],
        "",
        f"Answers by model: {by_model}.",
        "",
        "Upstream outcomes: " + ", ".join(f"{k} {v}" for k, v in up["outcomes"].items()) + ".",
        "",
        "## Gates",
        "",
        "All gates pass." if not bad else "\n".join(f"- FAIL: {b}" for b in bad),
        "",
    ]
    return "\n".join(out)
