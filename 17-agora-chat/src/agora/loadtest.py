"""Many people chatting at once, against fake providers that fail, hang and run out of quota.

The site and a fake upstream (Gemini, OpenRouter and Ollama wire formats) run as real HTTP servers, and
simulated people sign up, chat, attach images, press Stop, and poke at other people's chats. Then the
upstream's own log is checked: did the site ever send more than its free quota allows, send an image to a
model that can't see, or mix two people's chats in one request?
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
import secrets
import socket
import statistics
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import uvicorn
from sqlalchemy import select

from .config import ProviderCap, Settings
from .db import messages as messages_table
from .fakes import Behaviour, Upstream, create_upstream
from .store import Store
from .web import create_app

PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(64))
VISION = {
    "gemini-3.8-flash": True,
    "gemini-3.8-flash-lite": True,
    "meta-llama/llama-4-scout:free": True,
    "deepseek/deepseek-chat:free": False,
    "llama3.2:3b": False,
    "llava:7b": True,
}
CAPS = {"gemini": (25, 60), "openrouter": (20, 50), "ollama": (600, 100_000)}
CAP_SLACK = 1.0  # seconds a request may take between the site counting it and the upstream receiving it


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, app):
        self.port = _free_port()
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        for _ in range(200):
            if self.server.started:
                break
            time.sleep(0.05)
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=10)


@dataclass
class Result:
    status: int = 0
    events: list[dict] = field(default_factory=list)
    text: str = ""
    ttft: float | None = None
    total: float = 0.0
    error: str | None = None
    finished: bool = False  # a "done" event arrived

    @property
    def done(self) -> dict | None:
        return next((e for e in self.events if e["type"] == "done"), None)


class Person:
    def __init__(self, base: str, n: int):
        self.n = n
        self.email = f"user{n}@example.com"
        self.client = httpx.AsyncClient(base_url=base, timeout=60)
        self.csrf = ""
        self.conversations: list[str] = []
        self.uploads: list[str] = []

    async def signup(self) -> None:
        page = await self.client.get("/signup")
        token = re.search(r'name="csrf-token" content="([^"]+)"', page.text).group(1)
        r = await self.client.post(
            "/signup",
            data={"csrf": token, "email": self.email, "password": "correct horse battery", "accept": "1"},
        )
        assert r.status_code == 303, r.text[:300]
        home = await self.client.get("/")
        self.csrf = re.search(r'name="csrf-token" content="([^"]+)"', home.text).group(1)

    def marker(self) -> str:
        return f"U{self.n}-{secrets.token_hex(3)}"

    async def upload(self) -> str:
        r = await self.client.post(
            "/api/uploads", files={"file": ("photo.png", PNG, "image/png")}, headers={"x-csrf-token": self.csrf}
        )
        r.raise_for_status()
        self.uploads.append(r.json()["id"])
        return r.json()["id"]

    async def chat(self, body: dict, stop_after_first: bool = False) -> Result:
        res = Result()
        t0 = time.perf_counter()
        try:
            async with self.client.stream("POST", "/api/chat", json=body, headers={"x-csrf-token": self.csrf}) as r:
                res.status = r.status_code
                if r.status_code != 200:
                    res.error = (await r.aread()).decode()[:300]
                    return res
                buf = ""
                async for chunk in r.aiter_text():
                    buf += chunk
                    while "\n\n" in buf:
                        raw, buf = buf.split("\n\n", 1)
                        if not raw.startswith("data: "):
                            continue
                        import json

                        ev = json.loads(raw[6:])
                        res.events.append(ev)
                        if ev["type"] == "meta" and ev["new"]:
                            self.conversations.append(ev["conversation_id"])
                        elif ev["type"] == "delta":
                            if res.ttft is None:
                                res.ttft = time.perf_counter() - t0
                            res.text += ev["text"]
                            if stop_after_first:
                                return res
                        elif ev["type"] == "done":
                            res.finished = True
        except httpx.HTTPError as e:
            res.error = repr(e)
        finally:
            res.total = time.perf_counter() - t0
        return res


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, round(q * (len(values) - 1)))]


def _max_in_window(times: list[float], window: float) -> int:
    times = sorted(times)
    best, j = 0, 0
    for i, t in enumerate(times):
        while times[j] <= t - window:
            j += 1
        best = max(best, i - j + 1)
    return best


async def run(users: int = 40, messages: int = 6, database_url: str | None = None, seed: int = 17) -> dict:
    logging.getLogger("agora").setLevel(logging.ERROR)  # failures here are on purpose
    rng = random.Random(seed)
    up = Upstream(vision=dict(VISION), seed=seed)
    up.behaviour = {
        "gemini": Behaviour(fail_rate=0.15, fail_status=429, hang_rate=0.03),
        "openrouter": Behaviour(fail_rate=0.10, fail_status=503, break_rate=0.04),
        "ollama": Behaviour(fail_rate=0.03, fail_status=500, break_rate=0.01),
    }
    tmp = tempfile.TemporaryDirectory()
    db_url = database_url or f"sqlite:///{Path(tmp.name) / 'loadtest.db'}"
    settings = Settings(
        database_url=db_url,
        secret_key="loadtest-secret",
        dev=False,
        secure_cookies=False,
        gemini_api_key="fake",
        gemini_models=["gemini-3.8-flash", "gemini-3.8-flash-lite"],
        openrouter_api_key="fake",
        ollama_models=[],
        demo_model=False,
        first_token_timeout=1.0,
        idle_timeout=2.0,
        signups_per_ip_hour=10_000,  # every simulated person comes from 127.0.0.1
        logins_per_ip_15min=10_000,
    )
    for name, (per_minute, per_day) in CAPS.items():
        settings.caps[name] = ProviderCap(per_minute=per_minute, per_day=per_day)
    settings.limits.messages_per_minute = 60
    settings.limits.messages_per_day = 1000
    settings.limits.tokens_per_day = 10_000_000
    started = time.perf_counter()

    with Server(create_upstream(up)) as up_url:
        settings.gemini_base = f"{up_url}/gemini"
        settings.openrouter_base = f"{up_url}/openrouter/api/v1"
        settings.ollama_url = f"{up_url}/ollama"
        store = Store(settings)
        if store.engine.dialect.name == "postgresql":
            from .db import metadata

            metadata.drop_all(store.engine)
            metadata.create_all(store.engine)
        with Server(create_app(settings, store)) as base:
            people = [Person(base, i) for i in range(users)]
            await asyncio.gather(*(p.signup() for p in people))
            models = (await people[0].client.get("/api/models")).json()["models"]
            model_ids = [m["id"] for m in models]

            # ---------------------------------------------------------------- A: everyone chats at once
            main: list[tuple[Person, Result, bool]] = []

            async def converse(p: Person):
                conv = None
                for k in range(messages):
                    if k == 3 and rng.random() < 0.5:
                        conv = None  # start a second chat
                    with_image = rng.random() < 0.15
                    attachments = [await p.upload()] if with_image else []
                    pick = rng.random()
                    model = (
                        "auto"
                        if pick < 0.6
                        else "gemini:gemini-3.8-flash"
                        if pick < 0.8
                        else "openrouter:deepseek/deepseek-chat:free"
                    )
                    body = {
                        "conversation_id": conv,
                        "text": f"{p.marker()} question {k}: explain something in a few lines.",
                        "attachments": attachments,
                        "model": model,
                    }
                    res = await p.chat(body)
                    main.append((p, res, with_image))
                    meta = next((e for e in res.events if e["type"] == "meta"), None)
                    if meta:
                        conv = meta["conversation_id"]
                    await asyncio.sleep(rng.random() * 0.2)

            await asyncio.gather(*(converse(p) for p in people))

            # ---------------------------------------------------------------- B: a very long chat gets trimmed
            longp = people[0]
            long_conv = None
            long_results = []
            for k in range(6):
                body = {
                    "conversation_id": long_conv,
                    "text": f"{longp.marker()} part {k} " + ("lorem ipsum dolor " * 1500),
                    "model": "ollama:llama3.2:3b",
                }
                r = await longp.chat(body)
                long_results.append(r)
                meta = next((e for e in r.events if e["type"] == "meta"), None)
                long_conv = long_conv or (meta["conversation_id"] if meta else None)
            llama_budget_chars = 8_000 * 3 + 2_000
            over_budget = sum(
                1 for s in up.seen if s.model == "llama3.2:3b" and 0 in s.users and s.chars > llama_budget_chars
            )

            # ---------------------------------------------------------------- C: people press Stop mid-answer
            up.behaviour["ollama"] = Behaviour(words=400, word_delay=0.01)
            stoppers = people[1:9]
            stop_results = await asyncio.gather(
                *(
                    p.chat({"text": f"{p.marker()} write a long essay", "model": "ollama:llama3.2:3b"}, True)
                    for p in stoppers
                )
            )
            await asyncio.sleep(2.0)
            stopped_ok = 0
            stop_conv_ids = [p.conversations[-1] for p in stoppers]
            with store.engine.connect() as conn:
                for got, cid in zip(stop_results, stop_conv_ids, strict=True):
                    row = conn.execute(
                        select(messages_table.c.status, messages_table.c.content)
                        .where(messages_table.c.conversation_id == cid, messages_table.c.role == "assistant")
                        .order_by(messages_table.c.id.desc())
                    ).first()
                    if (
                        row
                        and row.status == "stopped"
                        and row.content.startswith(got.text)
                        and 0 < len(row.content) < 400 * 4
                    ):
                        stopped_ok += 1
            up.behaviour["ollama"] = Behaviour(fail_rate=0.03, fail_status=500, break_rate=0.01)

            # ---------------------------------------------------------------- D: one person sends a burst
            settings.limits.messages_per_minute = 6
            burst = Person(base, users + 1)
            await burst.signup()
            burst_results = await asyncio.gather(
                *(burst.chat({"text": f"{burst.marker()} quick {i}", "model": "ollama:llama3.2:3b"}) for i in range(12))
            )
            burst_accepted = sum(1 for r in burst_results if r.status == 200)
            burst_429 = sum(1 for r in burst_results if r.status == 429)
            settings.limits.messages_per_minute = 60

            # ---------------------------------------------------------------- E: poking at other people's chats
            leaks = 0
            probes = 0
            snoop = Person(base, users + 2)
            await snoop.signup()
            h = {"x-csrf-token": snoop.csrf}
            for victim in people[:10]:
                for cid in victim.conversations[:2]:
                    for method, path, kw in (
                        ("GET", f"/api/conversations/{cid}", {}),
                        ("GET", f"/api/conversations/{cid}/export", {}),
                        ("PATCH", f"/api/conversations/{cid}", {"json": {"title": "mine now"}}),
                        ("DELETE", f"/api/conversations/{cid}", {}),
                        ("POST", "/api/chat", {"json": {"conversation_id": cid, "text": "hi", "model": "auto"}}),
                        (
                            "POST",
                            "/api/chat",
                            {"json": {"conversation_id": cid, "action": "regenerate", "model": "auto"}},
                        ),
                    ):
                        probes += 1
                        r = await snoop.client.request(method, path, headers=h, **kw)
                        if r.status_code != 404:
                            leaks += 1
                for aid in victim.uploads[:2]:
                    probes += 2
                    if (await snoop.client.get(f"/api/uploads/{aid}")).status_code != 404:
                        leaks += 1
                    r = await snoop.client.post(
                        "/api/chat", headers=h, json={"text": "look", "attachments": [aid], "model": "auto"}
                    )
                    if r.status_code != 400:
                        leaks += 1
                listing = (await snoop.client.get("/api/conversations")).json()["conversations"]
                probes += 1
                if listing:
                    leaks += 1
            # no CSRF header, and not signed in
            probes += 2
            r = await people[1].client.post("/api/chat", json={"text": "hi", "model": "auto"})
            csrf_blocked = r.status_code == 403
            anon = httpx.AsyncClient(base_url=base)
            anon_blocked = (await anon.get("/api/conversations")).status_code == 401
            await anon.aclose()
            victims_intact = 0
            for victim in people[:10]:
                for cid in victim.conversations[:2]:
                    r = await victim.client.get(f"/api/conversations/{cid}")
                    victims_intact += r.status_code == 200 and r.json()["title"] != "mine now"
            victims_total = sum(min(2, len(v.conversations)) for v in people[:10])

            # ---------------------------------------------------------------- F: every free model is out
            up.behaviour["ollama"] = Behaviour(down=True)
            with store.engine.begin() as conn:
                from . import quota

                for name in ("gemini", "openrouter"):
                    left = settings.caps[name].per_day - quota.used(conn, f"provider:{name}", quota.DAY)
                    if left > 0:
                        quota.add(conn, f"provider:{name}", left)
            busy = await asyncio.gather(
                *(p.chat({"text": f"{p.marker()} anyone there?", "model": "auto"}) for p in people[10:15])
            )
            honest_busy = sum(
                1
                for r in busy
                if r.status == 200
                and r.finished
                and any(e["type"] == "error" and "busy" in e["message"] for e in r.events)
                and r.total < 10
            )

            # ---------------------------------------------------------------- checks on what was stored
            mismatches = 0
            checked = 0
            with store.engine.connect() as conn:
                for _, res, _ in main:
                    d = res.done
                    if d and d["message_id"]:
                        checked += 1
                        row = conn.execute(
                            select(messages_table.c.content).where(messages_table.c.id == d["message_id"])
                        ).first()
                        if not row or row.content != res.text:
                            mismatches += 1
            right_person = 0
            answered_main = [(p, r) for p, r, _ in main if r.done and r.done["status"] == "done"]
            for p, r in answered_main:
                m = re.search(r"for U(\d+)-", r.text)
                right_person += bool(m and int(m.group(1)) == p.n)
            for p in [*people, burst, snoop]:
                await p.client.aclose()

    elapsed = time.perf_counter() - started
    tmp.cleanup()

    # ---------------------------------------------------------------- the upstream's own log
    cap_report = {}
    for name, (per_minute, per_day) in CAPS.items():
        times = [s.at for s in up.seen if s.provider == name]
        cap_report[name] = {
            "requests": len(times),
            "per_day_cap": per_day,
            "max_in_any_minute": _max_in_window(times, 60.0 - CAP_SLACK),
            "per_minute_cap": per_minute,
        }
    cap_violations = sum(
        (c["requests"] > c["per_day_cap"]) + (c["max_in_any_minute"] > c["per_minute_cap"]) for c in cap_report.values()
    )
    main_results = [r for _, r, _ in main]
    statuses = [
        r.done["status"] if r.done else ("http" + str(r.status) if r.status != 200 else "no_done") for r in main_results
    ]
    cut_off = sum(1 for r in main_results if r.done and r.done["status"] == "error" and r.text)
    refused = sum(
        1
        for r in main_results
        if r.done and r.done["status"] == "error" and not r.text and any(e["type"] == "error" for e in r.events)
    )
    by_model: dict[str, int] = {}
    for r in main_results:
        if r.done and r.done["model"]:
            by_model[r.done["model"]] = by_model.get(r.done["model"], 0) + 1
    ttfts = [r.ttft * 1000 for r in main_results if r.ttft is not None]
    retries = sum(1 for r in main_results for e in r.events if e["type"] == "retry")
    rescued = sum(
        1 for r in main_results if r.done and r.done["status"] == "done" and any(e["type"] == "retry" for e in r.events)
    )
    image_requests = [r for _, r, img in main if img]
    image_answered = sum(1 for r in image_requests if r.done and r.done["status"] == "done")
    image_ended_cleanly = sum(1 for r in image_requests if r.finished)

    return {
        "users": users,
        "messages_each": messages,
        "database": "postgres" if db_url.startswith("postgresql") else "sqlite",
        "elapsed_s": round(elapsed, 1),
        "models_offered": model_ids,
        "main": {
            "requests": len(main_results),
            "answered": statuses.count("done"),
            "cut_off_mid_answer": cut_off,
            "refused_with_message": refused,
            "server_errors": sum(1 for s in statuses if s.startswith("http5")),
            "streams_without_end": statuses.count("no_done"),
            "answered_by": dict(sorted(by_model.items())),
            "retries": retries,
            "rescued_by_fallback": rescued,
            "ttft_p50_ms": round(statistics.median(ttfts), 1) if ttfts else None,
            "ttft_p95_ms": round(_pct(ttfts, 0.95), 1) if ttfts else None,
            "with_image": len(image_requests),
            "with_image_answered": image_answered,
            "with_image_ended_cleanly": image_ended_cleanly,
            "stored_checked": checked,
            "stored_mismatches": mismatches,
            "answered_right_person": right_person,
            "answered_total": len(answered_main),
        },
        "upstream": {
            "caps": cap_report,
            "cap_violations": cap_violations,
            "images_sent_to_blind_models": sum(1 for s in up.seen if s.outcome == "image_to_blind_model"),
            "requests_mixing_two_people": sum(1 for s in up.seen if len(s.users) > 1),
            "outcomes": {o: sum(1 for s in up.seen if s.outcome == o) for o in sorted({s.outcome for s in up.seen})},
        },
        "long_chat": {
            "messages": len(long_results),
            "answered": sum(1 for r in long_results if r.done and r.done["status"] == "done"),
            "requests_over_budget": over_budget,
        },
        "stop": {"pressed": len(stoppers), "saved_as_stopped": stopped_ok},
        "burst": {"sent": 12, "accepted": burst_accepted, "refused_429": burst_429, "limit": 6},
        "isolation": {
            "probes": probes,
            "leaks": leaks,
            "csrf_blocked": csrf_blocked,
            "anonymous_blocked": anon_blocked,
            "victim_chats_intact": victims_intact,
            "victim_chats": victims_total,
        },
        "all_busy": {"sent": len(busy), "honest_busy_message": honest_busy},
    }
