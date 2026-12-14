from fastapi.testclient import TestClient

from tempo.service import create_app


def test_forecast_and_order_endpoints(small_forecaster):
    c = TestClient(create_app(small_forecaster))
    assert c.get("/healthz").json()["series"] == 15
    r = c.get("/v1/forecast/1/2?horizon=21&level=95").json()
    assert len(r["days"]) == 21
    assert all(d["low"] <= d["median"] <= d["high"] for d in r["days"])
    assert c.get("/v1/forecast/9/9").status_code == 404

    fat = c.post("/v1/order", json={"store": 1, "product": 2, "price": 10, "unit_cost": 2}).json()
    thin = c.post("/v1/order", json={"store": 1, "product": 2, "price": 10, "unit_cost": 8}).json()
    assert fat["critical_ratio"] == 0.8 and thin["critical_ratio"] == 0.2
    assert fat["order"] > thin["order"]  # a fat margin makes running out costlier than leftovers
    stocked = c.post(
        "/v1/order", json={"store": 1, "product": 2, "price": 10, "unit_cost": 2, "on_hand": fat["stock_target"] + 0.01}
    ).json()
    assert stocked["order"] == 0
    assert c.post("/v1/order", json={"store": 1, "product": 2, "price": 5, "unit_cost": 6}).status_code == 422
    assert "tempo_orders_total 3" in c.get("/metrics").text
