"""Flask web UI and REST API for real-time fraud scoring."""

from __future__ import annotations

import logging
import os

from flask import Flask, jsonify, render_template, request

from fraud_detection.config import FEATURES, TEMPLATES_DIR
from fraud_detection.predictor import FraudPredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def create_app(predictor: FraudPredictor | None = None) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__, template_folder=str(TEMPLATES_DIR))
    active_predictor = predictor or FraudPredictor()
    app.config["PREDICTOR"] = active_predictor

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "model_loaded": True,
                "threshold": active_predictor.threshold,
                "feature_count": len(FEATURES),
            }
        ), 200

    @app.post("/predict")
    def predict_form():
        try:
            payload = {name: request.form.get(name) for name in FEATURES}
            result = active_predictor.predict(payload)
        except ValueError as exc:
            return (
                render_template("index.html", prediction_text=f"Validation error: {exc}", css_class="danger"),
                400,
            )
        except Exception:
            logger.exception("Unexpected error during form prediction")
            return (
                render_template(
                    "index.html",
                    prediction_text="Unexpected inference error.",
                    css_class="danger",
                ),
                500,
            )

        if result.is_fraud:
            prediction_text = "High Fraud Suspicion Detected"
            css_class = "danger"
        else:
            prediction_text = "Transaction Appears Legitimate"
            css_class = "success"

        return render_template(
            "index.html",
            prediction_text=prediction_text,
            css_class=css_class,
            risk_score=result.risk_score,
            raw_score=round(result.reconstruction_error, 4),
            top_features=result.top_contributing_features,
        )

    @app.post("/api/v1/predict")
    def predict_api():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400

        try:
            result = active_predictor.predict(payload)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            logger.exception("Unexpected error during API prediction")
            return jsonify({"error": "Internal inference error."}), 500

        return jsonify(result.to_dict()), 200

    return app


def main() -> None:
    app = create_app()
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    main()
