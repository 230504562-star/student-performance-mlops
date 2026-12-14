"""API tests (need fastapi + httpx and a trained model in models/)."""

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from student_perf.api.main import app  # noqa: E402

STUDENT = {
    "sex": "F", "age": 17, "Medu": 3, "Fedu": 2, "studytime": 3, "failures": 0,
    "absences": 4, "G1": 13, "G2": 14,
}


def test_health_and_predict():
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        r = client.post("/predict", json=STUDENT)
        assert r.status_code == 200
        assert 0 <= r.json()["predicted_grade"] <= 20


def test_invalid_input_rejected():
    with TestClient(app) as client:
        r = client.post("/predict", json={**STUDENT, "age": 99})
        assert r.status_code == 422


def test_metrics_endpoint():
    with TestClient(app) as client:
        client.post("/predict", json=STUDENT)
        assert "prediction_requests_total" in client.get("/metrics").text
