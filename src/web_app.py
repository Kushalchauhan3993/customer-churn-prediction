"""
src/web_app.py
==============
Flask web application + REST API for Customer Churn Prediction.

Routes
------
GET  /                   → Main prediction form (HTML)
POST /predict            → Single prediction (form submission → HTML result)
POST /api/predict        → Single prediction (JSON → JSON)
POST /api/predict/batch  → Batch predictions (JSON array → JSON)
GET  /api/model/info     → Model metadata
GET  /health             → Health check
"""

from __future__ import annotations

import logging
import os
import traceback
from pathlib import Path

import yaml
from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    redirect,
    url_for,
)
from flask_cors import CORS

from src.model_inference import ChurnInferenceEngine, CustomerInput, SAMPLE_CUSTOMER

# ─────────────────────────────────────────────────────────
# App factory
# ─────────────────────────────────────────────────────────

log = logging.getLogger(__name__)


def create_app(config_path: str = "config/config.yaml") -> Flask:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent.parent / "templates"),
        static_folder=str(Path(__file__).parent.parent / "static"),
    )
    app.secret_key = cfg["web"]["secret_key"]
    CORS(app)

    # ── Load inference engine ─────────────────────────────
    try:
        engine = ChurnInferenceEngine(config_path).load()
        app.config["ENGINE"]   = engine
        app.config["READY"]    = True
        log.info("✅ Model loaded successfully.")
    except Exception as exc:
        log.error("⚠️  Could not load model: %s", exc)
        app.config["ENGINE"]   = None
        app.config["READY"]    = False

    # ─────────────────────────────────────────────────────
    # HTML Routes
    # ─────────────────────────────────────────────────────

    @app.route("/")
    def index():
        return render_template("index.html",
                               sample=SAMPLE_CUSTOMER,
                               model_ready=app.config["READY"])

    @app.route("/predict", methods=["POST"])
    def predict_form():
        """Handle form submission and render result page."""
        if not app.config["READY"]:
            return render_template("index.html",
                                   error="Model not loaded. Please train first.",
                                   model_ready=False,
                                   sample=SAMPLE_CUSTOMER)
        try:
            form = request.form.to_dict()
            # Cast numeric fields
            form["SeniorCitizen"]  = int(form.get("SeniorCitizen", 0))
            form["tenure"]         = int(form.get("tenure", 0))
            form["MonthlyCharges"] = float(form.get("MonthlyCharges", 0))
            form["TotalCharges"]   = float(form.get("TotalCharges", 0))

            engine  = app.config["ENGINE"]
            result  = engine.predict(form)
            info    = engine.model_info()

            return render_template(
                "result.html",
                result=result.to_dict(),
                customer=form,
                model_info=info,
            )

        except Exception as exc:
            log.error("Prediction error: %s", traceback.format_exc())
            return render_template(
                "index.html",
                error=f"Prediction failed: {str(exc)}",
                model_ready=True,
                sample=SAMPLE_CUSTOMER,
            )

    # ─────────────────────────────────────────────────────
    # JSON API Routes
    # ─────────────────────────────────────────────────────

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        """
        Single prediction endpoint.

        Request body (JSON):
        {
            "gender": "Female",
            "tenure": 3,
            ...
        }
        """
        if not app.config["READY"]:
            return jsonify({"error": "Model not loaded"}), 503

        data = request.get_json(silent=True)
        if not data:
            return jsonify({"error": "Invalid JSON payload"}), 400

        try:
            engine = app.config["ENGINE"]
            result = engine.predict(data)
            return jsonify({
                "status":  "success",
                "result":  result.to_dict(),
            }), 200
        except Exception as exc:
            log.error("API predict error: %s", exc)
            return jsonify({"error": str(exc)}), 422

    @app.route("/api/predict/batch", methods=["POST"])
    def api_predict_batch():
        """
        Batch prediction endpoint.

        Request body (JSON):
        {
            "customers": [ {...}, {...}, ... ]
        }
        """
        if not app.config["READY"]:
            return jsonify({"error": "Model not loaded"}), 503

        payload = request.get_json(silent=True)
        if not payload or "customers" not in payload:
            return jsonify({"error": "Expected JSON with 'customers' key"}), 400

        customers = payload["customers"]
        if not isinstance(customers, list) or len(customers) == 0:
            return jsonify({"error": "customers must be a non-empty list"}), 400

        if len(customers) > 1000:
            return jsonify({"error": "Batch limit is 1000 records"}), 400

        engine  = app.config["ENGINE"]
        results, errors = engine.predict_batch(customers)

        return jsonify({
            "status":       "success",
            "total":        len(customers),
            "succeeded":    len(results),
            "failed":       len(errors),
            "predictions":  results,
            "errors":       errors,
        }), 200

    @app.route("/api/model/info", methods=["GET"])
    def api_model_info():
        """Return metadata about the loaded model."""
        if not app.config["READY"]:
            return jsonify({"status": "not_loaded"}), 503
        engine = app.config["ENGINE"]
        return jsonify({
            "status": "ready",
            **engine.model_info(),
        }), 200

    @app.route("/health", methods=["GET"])
    def health():
        """Kubernetes / load-balancer health probe."""
        status = "healthy" if app.config["READY"] else "degraded"
        code   = 200 if app.config["READY"] else 503
        return jsonify({"status": status}), code

    # ─────────────────────────────────────────────────────
    # Error handlers
    # ─────────────────────────────────────────────────────

    @app.errorhandler(404)
    def not_found(e):
        if request.path.startswith("/api"):
            return jsonify({"error": "Endpoint not found"}), 404
        return render_template("index.html",
                               error="Page not found (404)",
                               model_ready=app.config["READY"],
                               sample=SAMPLE_CUSTOMER), 404

    @app.errorhandler(500)
    def server_error(e):
        if request.path.startswith("/api"):
            return jsonify({"error": "Internal server error"}), 500
        return render_template("index.html",
                               error="Something went wrong (500)",
                               model_ready=app.config["READY"],
                               sample=SAMPLE_CUSTOMER), 500

    return app


# ─────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s | %(name)s | %(message)s")

    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)

    application = create_app()
    application.run(
        host=cfg["web"]["host"],
        port=cfg["web"]["port"],
        debug=cfg["web"]["debug"],
    )
