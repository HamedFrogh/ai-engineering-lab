"""A small version of the load test, and proof that its checks catch a planted bug."""

from __future__ import annotations

import asyncio

from agora import catalog, chat
from agora.loadtest import run
from agora.report import failures


def test_small_load_test_is_clean():
    r = asyncio.run(run(users=8, messages=2))
    m, up = r["main"], r["upstream"]
    assert m["server_errors"] == 0 and m["streams_without_end"] == 0
    assert m["stored_mismatches"] == 0
    assert m["answered_right_person"] == m["answered_total"]
    assert up["cap_violations"] == 0 and up["images_sent_to_blind_models"] == 0
    assert up["requests_mixing_two_people"] == 0
    assert r["isolation"]["leaks"] == 0
    assert r["stop"]["saved_as_stopped"] == r["stop"]["pressed"]
    assert r["all_busy"]["honest_busy_message"] == r["all_busy"]["sent"]


def test_planted_bug_images_to_blind_models_is_caught(monkeypatch):
    """Two layers keep images away from blind models (the model order and the context builder); break both."""
    original = catalog.Catalog.chain
    build = chat.build

    async def blind_first(self, wanted, needs_vision):
        models = await original(self, wanted, False)
        return sorted(models, key=lambda m: m.vision)  # the bug: ignores whether a model can see

    monkeypatch.setattr(catalog.Catalog, "chain", blind_first)
    monkeypatch.setattr(chat, "build", lambda system, turns, budget, vision: build(system, turns, budget, True))
    r = asyncio.run(run(users=12, messages=3, seed=5))
    assert r["upstream"]["images_sent_to_blind_models"] > 0
    assert any("image" in f for f in failures(r))
