from itertools import pairwise

from minutes.summarize import local
from minutes.transcribe.base import Segment, clean


def segs(*lines: str, step: float = 5.0) -> list[Segment]:
    return [Segment(i * step, i * step + step - 0.5, t) for i, t in enumerate(lines)]


def actions(*lines: str) -> list[dict]:
    return local.summarize(segs(*lines), len(lines) * 5)["action_items"]


def test_owner_and_due_from_a_plain_promise():
    (a,) = actions("Okay, next topic.", "Aigerim will send the report to the client by Friday.")
    assert a["owner"] == "Aigerim" and a["due"] == "friday" and "report" in a["task"]
    assert a["at"] == 5.0


def test_a_request_to_a_named_person():
    (a,) = actions("Dias, can you update the pricing table by Wednesday?")
    assert a["owner"] == "Dias" and a["due"] == "wednesday"


def test_reported_promise():
    (a,) = actions("Marat said he'll book the room for the workshop tomorrow.")
    assert a["owner"] == "Marat" and a["due"] == "tomorrow"


def test_things_that_are_not_tasks():
    assert actions("Should we move the launch to March?") == []
    assert actions("Aigerim won't be able to send it this week.") == []
    assert actions("Last year Dias sent the report late.") == []


def test_russian_task_owner_is_a_name_not_a_word():
    (a,) = actions("Айгерим, подготовь, пожалуйста, отчёт до пятницы.")
    assert a["owner"] == "Айгерим" and a["due"] == "до пятницы"
    assert actions("Уже отправили отчёт клиенту.") == []


def test_decisions_and_questions_are_separate():
    s = local.summarize(
        segs("We decided to launch on the first of February.", "Who will translate the page into Kazakh?"), 10
    )
    assert s["decisions"] and "February" in s["decisions"][0]["text"]
    assert s["questions"] and "Kazakh" in s["questions"][0]["text"]
    assert s["method"] == "local" and s["language"] == "en"


def test_empty_recording():
    s = local.summarize([], 30)
    assert s["title"] == "Empty recording" and s["action_items"] == []


def test_clean_removes_overlaps_and_clamps_to_the_end():
    out = clean([Segment(0, 6, "a"), Segment(5, 9, "b"), Segment(8, 40, "c"), Segment(2, 3, " ")], 30)
    assert [s.text for s in out] == ["a", "b", "c"]
    assert all(b.start >= a.end for a, b in pairwise(out))
    assert out[-1].end <= 31  # one second of slack for a length that ffprobe rounds down
