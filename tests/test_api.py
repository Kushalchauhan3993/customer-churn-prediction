"""
tests/test_api.py
=================
Integration tests for Flask API endpoints.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import pytest

# Only run API tests if model files exist
MODEL_READY = (Path("models/best_model.pkl").exists() and
               Path("models/preprocessor.pkl").exists())


VALID_CUSTOMER = {
    "gender":           "Female",
    "SeniorCitizen":    0,
    "Partner":          "Yes",
    "Dependents":       "No",
    "tenure":           12,
    "Contract":         "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod":    "Electronic check",
    "MonthlyCharges":   65.0,
    "TotalCharges":     780.0,
    "PhoneService":     "Yes",
    "MultipleLines":    "No",
    "InternetService":  "Fiber optic",
    "OnlineSecurity":   "No",
    "OnlineBackup":     "No",
    "DeviceProtection": "No",
    "TechSupport":      "No",
    "StreamingTV":      "Yes",
    "StreamingMovies":  "Yes",
}


@pytest.fixture
def client():
    """Create a Flask test client."""
    from src.web_app import create_app
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


# ── Health check ─────────────────────────────────────────

class TestHealthEndpoint:
    def test_health_returns_200_or_503(self, client):
        resp = client.get("/health")
        assert resp.status_code in [200, 503]

    def test_health_json_has_status(self, client):
        resp = client.get("/health")
        data = json.loads(resp.data)
        assert "status" in data


# ── Index page ───────────────────────────────────────────

class TestIndexPage:
    def test_index_returns_200(self, client):
        resp = client.get("/")
        assert resp.status_code == 200

    def test_index_html_content(self, client):
        resp = client.get("/")
        assert b"ChurnGuard" in resp.data or b"churn" in resp.data.lower()


# ── API predict ──────────────────────────────────────────

@pytest.mark.skipif(not MODEL_READY, reason="Model not trained yet")
class TestAPIPredictEndpoint:
    def test_predict_returns_200(self, client):
        resp = client.post(
            "/api/predict",
            data=json.dumps(VALID_CUSTOMER),
            content_type="application/json",
        )
        assert resp.status_code == 200

    def test_predict_response_structure(self, client):
        resp = client.post(
            "/api/predict",
            data=json.dumps(VALID_CUSTOMER),
            content_type="application/json",
        )
        data = json.loads(resp.data)
        assert data["status"] == "success"
        result = data["result"]
        for key in ["prediction", "churn_probability", "risk_tier",
                    "will_churn", "retention_actions"]:
            assert key in result, f"Missing key: {key}"

    def test_predict_probability_in_range(self, client):
        resp = client.post(
            "/api/predict",
            data=json.dumps(VALID_CUSTOMER),
            content_type="application/json",
        )
        data = json.loads(resp.data)
        prob = data["result"]["churn_probability"]
        assert 0 <= prob <= 1

    def test_predict_invalid_json_returns_400(self, client):
        resp = client.post(
            "/api/predict",
            data="not-json",
            content_type="application/json",
        )
        assert resp.status_code == 400

    def test_predict_missing_field_returns_422(self, client):
        bad = dict(VALID_CUSTOMER)
        del bad["tenure"]
        resp = client.post(
            "/api/predict",
            data=json.dumps(bad),
            content_type="application/json",
        )
        assert resp.status_code == 422

    def test_predict_invalid_contract_returns_422(self, client):
        bad = dict(VALID_CUSTOMER)
        bad["Contract"] = "Daily"
        resp = client.post(
            "/api/predict",
            data=json.dumps(bad),
            content_type="application/json",
        )
        assert resp.status_code == 422

    def test_batch_predict_endpoint(self, client):
        payload = {"customers": [VALID_CUSTOMER, VALID_CUSTOMER]}
        resp = client.post(
            "/api/predict/batch",
            data=json.dumps(payload),
            content_type="application/json",
        )
        assert resp.status_code == 200
        data = json.loads(resp.data)
        assert data["total"] == 2
        assert data["succeeded"] == 2

    def test_batch_empty_list_returns_400(self, client):
        resp = client.post(
            "/api/predict/batch",
            data=json.dumps({"customers": []}),
            content_type="application/json",
        )
        assert resp.status_code == 400

    def test_model_info_endpoint(self, client):
        resp = client.get("/api/model/info")
        assert resp.status_code in [200, 503]
        if resp.status_code == 200:
            data = json.loads(resp.data)
            assert "model_name" in data

    def test_404_api_returns_json(self, client):
        resp = client.get("/api/nonexistent")
        assert resp.status_code == 404
        data = json.loads(resp.data)
        assert "error" in data


# ── High-risk customer smoke test ────────────────────────

@pytest.mark.skipif(not MODEL_READY, reason="Model not trained yet")
class TestHighRiskCustomer:
    """High-risk profile: short tenure, M2M contract, fiber, no security."""

    HIGH_RISK = {
        **VALID_CUSTOMER,
        "tenure":         2,
        "Contract":       "Month-to-month",
        "InternetService":"Fiber optic",
        "OnlineSecurity": "No",
        "TechSupport":    "No",
        "MonthlyCharges": 95.0,
        "TotalCharges":   190.0,
    }

    def test_high_risk_profile_detected(self, client):
        resp = client.post(
            "/api/predict",
            data=json.dumps(self.HIGH_RISK),
            content_type="application/json",
        )
        data = json.loads(resp.data)
        prob = data["result"]["churn_probability"]
        # High-risk customer should have above-average churn probability
        assert prob > 0.35, f"Expected high-risk probability > 0.35, got {prob}"

    def test_low_risk_profile(self, client):
        low_risk = {
            **VALID_CUSTOMER,
            "tenure":         60,
            "Contract":       "Two year",
            "OnlineSecurity": "Yes",
            "TechSupport":    "Yes",
            "MonthlyCharges": 45.0,
            "TotalCharges":   2700.0,
        }
        resp = client.post(
            "/api/predict",
            data=json.dumps(low_risk),
            content_type="application/json",
        )
        data = json.loads(resp.data)
        prob = data["result"]["churn_probability"]
        # Low-risk customer should have below-average churn probability
        assert prob < 0.65, f"Expected low-risk probability < 0.65, got {prob}"
