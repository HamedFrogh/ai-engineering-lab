from conftest import event
from fastapi.testclient import TestClient

from conduit.service import create_app


def test_produce_fire_late_and_restart(tmp_path):
    c = TestClient(create_app(tmp_path))
    first = [
        event(1, 1_000),
        event(2, 20_000, kind="purchase", amount=1_000, schema=2, currency="EUR"),
        event(2, 20_000, kind="purchase", amount=1_000, schema=2, currency="EUR"),
        {"event_id": "broken", "schema": 1},
    ]
    r = c.post("/v1/events", json={"events": first}).json()
    assert (r["valid"], r["duplicates"], r["dead_letters"]) == (2, 1, 1)
    assert c.get("/v1/windows", params={"key": "eu-west"}).json()["windows"] == []  # not fired yet

    c.post("/v1/events", json={"events": [event(3, 700_000)]})
    w = c.get("/v1/windows", params={"key": "eu-west"}).json()["windows"][0]
    assert (w["start"], w["events"], w["revenue_cents"]) == (0, 2, 1_080)

    r = c.post("/v1/events", json={"events": [event(4, 30_000)]}).json()
    assert r["late"]["tumbling_1m"] == 1
    assert 'conduit_late_events_total{op="tumbling_1m"} 1' in c.get("/metrics").text

    # A restart picks up from the committed checkpoint: nothing lost, nothing counted twice.
    c2 = TestClient(create_app(tmp_path))
    assert c2.get("/v1/stats").json()["valid"] == 4
    r = c2.post("/v1/events", json={"events": [event(3, 700_000)]}).json()
    assert r["duplicates"] == 1


def test_schema_registry_endpoint(tmp_path):
    c = TestClient(create_app(tmp_path))
    bad = c.post("/v1/schemas", json={"fields": {"event_id": {"type": "str", "required": True}}})
    assert bad.status_code == 409 and bad.json()["detail"]["problems"]
    assert c.get("/v1/windows", params={"op": "nope"}).status_code == 404
