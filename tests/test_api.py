"""Automated verification tests for the StressLens FastAPI backend and all 6 models."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.main import app
from ml.config import MODEL_IDS


def test_health_and_models():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert len(data["loaded_models"]) == 6

        m = client.get("/api/models")
        assert m.status_code == 200
        ids = [item["model_id"] for item in m.json()["models"]]
        assert ids == MODEL_IDS


def test_predict_all_six_models():
    sample = "I have been feeling completely overwhelmed with deadlines and cannot sleep properly this week."
    with TestClient(app) as client:
        for mid in MODEL_IDS:
            r = client.post("/api/predict", json={
                "text": sample,
                "model_id": mid,
                "include_explanation": False,
                "explanation_method": "none",
            })
            assert r.status_code == 200, f"Failed for {mid}: {r.text}"
            body = r.json()
            assert body["model_id"] == mid
            assert 0.0 <= body["probability_stress"] <= 1.0
            assert 0.0 <= body["probability_no_stress"] <= 1.0
            assert abs(body["probability_stress"] + body["probability_no_stress"] - 1.0) < 0.01
            assert "NOT a medical" in body["disclaimer"]
            assert "Zero-retention" in body["privacy_notice"]


def test_predict_with_lime_and_shap():
    sample = "Everything is piling up at work and I feel anxious and exhausted every single morning."
    with TestClient(app) as client:
        r = client.post("/api/predict", json={
            "text": sample,
            "model_id": "logistic_regression",
            "include_explanation": True,
            "explanation_method": "both",
        })
        assert r.status_code == 200
        body = r.json()
        assert body["lime_attributions"] is not None and len(body["lime_attributions"]) > 0
        assert body["shap_attributions"] is not None and len(body["shap_attributions"]) > 0


def test_input_validation():
    with TestClient(app) as client:
        r = client.post("/api/predict", json={"text": "hi", "model_id": "distilbert"})
        assert r.status_code == 422

        r2 = client.post("/api/predict", json={"text": "A valid sentence here", "model_id": "nonexistent"})
        assert r2.status_code == 422


def test_results_endpoints():
    with TestClient(app) as client:
        for endpoint in [
            "/api/results/summary",
            "/api/results/ablation",
            "/api/results/xai",
            "/api/results/dataset",
            "/api/results/training-logs",
        ]:
            r = client.get(endpoint)
            assert r.status_code == 200, f"Failed {endpoint}: {r.text}"
