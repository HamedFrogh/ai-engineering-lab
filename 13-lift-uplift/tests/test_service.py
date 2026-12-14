import pytest
from fastapi.testclient import TestClient

from lift.learners import fit
from lift.service import create_app


@pytest.fixture(scope="module")
def client(pilot):
    c = pilot["c"]
    return TestClient(create_app(fit("t_learner", c.x, pilot["t"], pilot["y"], pilot["e"])))


LAPSING_BARGAIN_HUNTER = {
    "tenure_months": 30,
    "orders_12m": 1,
    "days_since_last": 75,
    "avg_basket": 70,
    "email_open_rate": 0.5,
    "discount_share": 0.7,
    "app_user": 0,
    "support_contacts_90d": 0,
    "region": 1,
}
ANNOYED = {
    "tenure_months": 30,
    "orders_12m": 4,
    "days_since_last": 20,
    "avg_basket": 70,
    "email_open_rate": 0.05,
    "discount_share": 0.1,
    "app_user": 1,
    "support_contacts_90d": 4,
    "region": 1,
}


def test_persuadable_gets_a_coupon_and_annoyed_customer_does_not(client):
    yes = client.post("/v1/decide", json=LAPSING_BARGAIN_HUNTER).json()
    no = client.post("/v1/decide", json=ANNOYED).json()
    assert yes["send_coupon"] and yes["uplift"] > 0.1 and yes["p_buy_with"] > yes["p_buy_without"]
    assert not no["send_coupon"] and no["uplift"] < 0 and no["segment"].startswith("sleeping dog")


def test_batch_policy_metrics_and_validation(client):
    r = client.post("/v1/decide/batch", json={"customers": [LAPSING_BARGAIN_HUNTER, ANNOYED]}).json()
    assert r["coupons"] == 1 and len(r["decisions"]) == 2
    assert client.get("/v1/policy").json()["learner"] == "t_learner"
    assert "lift_decisions_total" in client.get("/metrics").text
    bad = dict(LAPSING_BARGAIN_HUNTER, email_open_rate=3)
    assert client.post("/v1/decide", json=bad).status_code == 422
    assert client.post("/v1/decide/batch", json={"customers": []}).status_code == 422


def test_service_refuses_the_response_model(pilot):
    c = pilot["c"]
    with pytest.raises(ValueError):
        create_app(fit("response", c.x, pilot["t"], pilot["y"], pilot["e"]))
