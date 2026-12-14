from agora.context import IMAGE_TURNS, Turn, build, estimate


def turns(n: int, size: int = 30) -> list[Turn]:
    out = []
    for i in range(n):
        out.append(Turn("user", f"question {i} " + "x" * size, [], []))
        out.append(Turn("assistant", f"answer {i} " + "y" * size, [], []))
    return out


def test_everything_fits_when_small():
    msgs, used, dropped = build("be kind", turns(3), budget=10_000, vision=False)
    assert msgs[0].role == "system"
    assert [m.role for m in msgs[1:]] == ["user", "assistant"] * 3
    assert dropped == 0
    assert used <= 10_000


def test_oldest_turns_go_first_and_budget_holds():
    history = turns(50, size=300)
    msgs, used, dropped = build("sys", history, budget=1_000, vision=False)
    assert used <= 1_000
    assert dropped > 0
    assert "question 49" in msgs[-1].text or "answer 49" in msgs[-1].text
    # never starts with an answer whose question was dropped
    assert msgs[1].role == "user"


def test_one_huge_question_is_cut_not_dropped():
    history = [Turn("user", "start " + "z" * 100_000, [], [])]
    msgs, used, _ = build("sys", history, budget=2_000, vision=False)
    assert len(msgs) == 2 and msgs[1].text.startswith("start")
    assert used <= 2_000


def test_images_only_on_recent_turns_and_only_for_vision_models():
    png = ("image/png", b"\x89PNG....")
    history = []
    for i in range(5):
        history.append(Turn("user", f"look {i}", [], [png]))
        history.append(Turn("assistant", "ok", [], []))
    history.append(Turn("user", "and this", [], [png]))
    msgs, _, _ = build("sys", history, budget=50_000, vision=True)
    with_images = [m for m in msgs if m.images]
    assert len(with_images) == IMAGE_TURNS
    assert msgs[-1].images
    msgs, _, _ = build("sys", history, budget=50_000, vision=False)
    assert not any(m.images for m in msgs)


def test_files_go_into_the_question():
    t = Turn("user", "summarise", [("notes.txt", "alpha beta")], [])
    msgs, _, _ = build("sys", [t], budget=5_000, vision=False)
    assert '<file name="notes.txt">' in msgs[1].text and "alpha beta" in msgs[1].text


def test_estimate_is_conservative():
    assert estimate("") >= 1
    assert estimate("a" * 300) >= 75  # about 4 chars per token in English; we assume 3
