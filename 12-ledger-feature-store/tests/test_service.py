import pytest
from fastapi.testclient import TestClient

from ledger.service import create_app
from ledger.simulate import DAY, HOUR


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(n_customers=300))


def test_order_is_visible_at_once_ticket_waits_for_the_night(client):
    before = client.get("/v1/features/7").json()["features"]
    now = 180 * DAY
    r = client.post(
        "/v1/events", json={"source": "orders", "customer": 7, "ts": now + 60, "fields": {"amount_cents": 2500}}
    ).json()
    assert r["visible"]
    after = client.get("/v1/features/7").json()["features"]
    assert after["orders_7d"] == before["orders_7d"] + 1 and after["days_since_order"] == 0

    r = client.post("/v1/events", json={"source": "tickets", "customer": 7, "ts": now + 120}).json()
    assert not r["visible"] and r["visible_at"] == 181 * DAY + 2 * HOUR
    assert client.get("/v1/features/7").json()["features"]["tickets_30d"] == after["tickets_30d"]
    assert "ledger_pending_events 1" in client.get("/metrics").text

    client.post("/v1/clock", params={"to": 181 * DAY + 3 * HOUR})
    assert client.get("/v1/features/7").json()["features"]["tickets_30d"] == after["tickets_30d"] + 1


def test_score_registry_time_travel_and_errors(client):
    p = client.get("/v1/score/7").json()["p_order_next_7d"]
    assert 0 <= p <= 1
    assert "daily_rollup" in client.get("/v1/registry").json()["sources"]
    past = client.get("/v1/as-of/7", params={"day": 100}).json()
    assert past["at"] == 100 * DAY and "orders_30d" in past["features"]
    assert client.get("/v1/features/99999").status_code == 404
    assert client.post("/v1/events", json={"source": "daily_rollup", "customer": 1, "ts": 0}).status_code == 422
    assert client.post("/v1/clock", params={"to": 0}).status_code == 409
