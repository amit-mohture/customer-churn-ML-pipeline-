from fastapi.testclient import TestClient

from src.app import FEATURES, app


client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_predict_returns_a_probability():
    sample = {c: 0 for c in FEATURES}
    reply = client.post("/predict", json={"customer": sample})
    assert reply.status_code == 200
    assert 0 <= reply.json()["churn_probability"] <= 1


def test_unknown_column_is_rejected():
    reply = client.post("/predict", json={"customer": {"banana": 1}})
    assert reply.status_code == 422
