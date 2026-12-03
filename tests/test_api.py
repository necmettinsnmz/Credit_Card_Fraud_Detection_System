import pytest

from fraud_detection.config import FEATURES
from fraud_detection.web import create_app


@pytest.fixture()
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def _sample_payload() -> dict[str, float]:
    payload = {name: 0.0 for name in FEATURES}
    payload["Amount"] = 42.5
    payload["Hour"] = 14
    return payload


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["feature_count"] == 30


def test_home_page_renders(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"FraudGuard Autoencoder" in resp.data


def test_api_predict_valid_payload(client):
    resp = client.post("/api/v1/predict", json=_sample_payload())
    assert resp.status_code == 200
    data = resp.get_json()
    assert set(data.keys()) == {
        "is_fraud",
        "reconstruction_error",
        "risk_score",
        "threshold",
        "top_contributing_features",
    }
    assert len(data["top_contributing_features"]) == 3


def test_api_predict_invalid_payload_returns_400(client):
    bad = _sample_payload()
    bad["Hour"] = 30
    resp = client.post("/api/v1/predict", json=bad)
    assert resp.status_code == 400
    assert "error" in resp.get_json()

    resp_non_json = client.post("/api/v1/predict", data="not-json")
    assert resp_non_json.status_code == 400
