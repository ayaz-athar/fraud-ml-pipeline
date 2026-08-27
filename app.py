"""
Flask REST API for Real-Time Fraud Detection & Inference Logging.
Exposes /health, /predict, /logs, /drift-report, and /performance endpoints with automated
request/response logging, statistical drift dashboards, and rolling performance tracking.
"""

import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import time
import uuid
from datetime import datetime
from typing import Dict, Any, List
import pandas as pd
from flask import Flask, request, jsonify, Response

from src.config import load_config
from src.predict import FraudPredictor
from monitoring.logger import init_db, log_prediction, get_logs_dataframe
from monitoring.drift_detection import DriftDetector
from monitoring.performance_tracker import PerformanceTracker, DEFAULT_HISTORY_PATH


def create_app(config_path: str = "config.yaml") -> Flask:
    """Application factory for Flask API."""
    app = Flask(__name__)
    
    # Load configuration, predictor, and monitoring engines
    config = load_config(config_path)
    predictor = FraudPredictor(config)
    drift_detector = DriftDetector(config=config)
    perf_tracker = PerformanceTracker(config=config)
    init_db()

    app.config["CONFIG"] = config
    app.config["PREDICTOR"] = predictor
    app.config["DRIFT_DETECTOR"] = drift_detector
    app.config["PERF_TRACKER"] = perf_tracker

    @app.route("/", methods=["GET"])
    def index():
        """API Overview and Documentation."""
        return jsonify({
            "service": "Fraud Detection Machine Learning API",
            "status": "online",
            "version": "1.0.0",
            "endpoints": {
                "GET /health": "Health check and model readiness status",
                "POST /predict": "Fraud inference (accepts single object or array of objects)",
                "GET /logs": "Retrieve recently logged inference records",
                "GET /drift-report": "Feature drift analysis against baseline (?format=json or ?format=html)",
                "GET /performance": "Rolling window performance history (accuracy, precision, recall, F1, ROC-AUC)"
            }
        }), 200

    @app.route("/health", methods=["GET"])
    def health():
        """Health check endpoint confirming model status and expected schema."""
        model_ready = predictor.model is not None and predictor.pipeline is not None
        if not model_ready:
            return jsonify({
                "status": "unhealthy",
                "message": "Model artifacts not loaded",
                "timestamp": datetime.now().isoformat()
            }), 503

        return jsonify({
            "status": "healthy",
            "model_type": "XGBClassifier",
            "imbalance_handler": "SMOTE",
            "timestamp": datetime.now().isoformat(),
            "expected_schema": {
                "numerical_features": config.numerical_features,
                "categorical_features": config.categorical_features
            }
        }), 200

    @app.route("/predict", methods=["POST"])
    def predict():
        """
        Inference endpoint.
        Accepts:
          Single Object: {"amount": 150.0, "distance_from_home": 5.0, ...}
          Batch Array:   [{"amount": 150.0, ...}, {"amount": 3200.0, ...}]
          Batch Object:  {"transactions": [{"amount": 150.0, ...}]}
        """
        start_time = time.perf_counter()
        request_id = str(uuid.uuid4())
        timestamp = datetime.now().isoformat()

        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({
                "error": "Invalid JSON",
                "message": "Request body must be valid JSON."
            }), 400

        # Handle batch or single
        is_batch = False
        items: List[Dict[str, Any]] = []

        if isinstance(payload, list):
            is_batch = True
            items = payload
        elif isinstance(payload, dict):
            if "transactions" in payload and isinstance(payload["transactions"], list):
                is_batch = True
                items = payload["transactions"]
            else:
                items = [payload]
        else:
            return jsonify({
                "error": "Invalid Format",
                "message": "Payload must be a JSON object or array of objects."
            }), 400

        if not items:
            return jsonify({
                "error": "Empty Payload",
                "message": "No transaction records provided in request."
            }), 400

        # Validate required feature presence for each item
        required_features = config.get_all_feature_cols()
        predictions = []

        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                return jsonify({
                    "error": "Invalid Item Type",
                    "message": f"Item at index {idx} must be a dictionary object."
                }), 400

            missing = [f for f in required_features if f not in item]
            if missing:
                return jsonify({
                    "error": "Missing Required Features",
                    "missing_features": missing,
                    "item_index": idx
                }), 422

            # Perform prediction
            custom_thresh = request.args.get("threshold", default=None, type=float)
            pred_res = predictor.predict_single(item, threshold=custom_thresh)
            
            # Compute individual latency for logging
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0

            # Log to SQLite & CSV for drift monitoring
            log_prediction(
                request_id=request_id,
                timestamp=timestamp,
                inputs=item,
                outputs=pred_res,
                latency_ms=elapsed_ms
            )

            pred_entry = {
                "transaction_id": item.get(config.id_col, f"TXN_{idx:04d}"),
                "fraud_probability": pred_res["fraud_probability"],
                "is_fraud": pred_res["is_fraud"],
                "decision": pred_res["decision"],
                "risk_tier": pred_res["risk_tier"],
                "threshold_applied": pred_res["threshold_applied"]
            }
            predictions.append(pred_entry)

        total_latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        if not is_batch and len(predictions) == 1:
            response_data = {
                "request_id": request_id,
                "timestamp": timestamp,
                "latency_ms": total_latency_ms,
                "result": predictions[0]
            }
        else:
            response_data = {
                "request_id": request_id,
                "timestamp": timestamp,
                "total_processed": len(predictions),
                "latency_ms": total_latency_ms,
                "results": predictions
            }

        return jsonify(response_data), 200

    @app.route("/logs", methods=["GET"])
    def get_logs():
        """Retrieve recent prediction logs."""
        limit = request.args.get("limit", default=50, type=int)
        df_logs = get_logs_dataframe()
        if df_logs.empty:
            return jsonify({"total_logs": 0, "logs": []}), 200

        recent = df_logs.tail(limit).to_dict(orient="records")
        return jsonify({
            "total_logs": len(df_logs),
            "returned_count": len(recent),
            "logs": recent
        }), 200

    @app.route("/drift-report", methods=["GET"])
    def drift_report():
        """
        Run KS-test and PSI drift analysis on logged requests vs reference data.
        Supports ?format=json (default) and ?format=html.
        """
        df_logs = get_logs_dataframe()
        if len(df_logs) < 2:
            return jsonify({
                "status": "INSUFFICIENT_DATA",
                "message": f"At least 2 logged predictions required for drift analysis. Currently logged: {len(df_logs)}"
            }), 400

        ref_df = pd.read_csv(config.raw_data_path)
        report = drift_detector.run_detection(ref_df, df_logs)

        # Save report to monitoring/reports
        report_dir = config.monitoring_report_dir
        os.makedirs(str(report_dir), exist_ok=True)
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = os.path.join(str(report_dir), f"drift_report_{ts_str}.json")
        html_path = os.path.join(str(report_dir), f"drift_report_{ts_str}.html")
        
        drift_detector.save_json_report(report, json_path)
        drift_detector.save_html_report(report, html_path)

        fmt = request.args.get("format", default="json").lower()
        if fmt == "html":
            with open(html_path, "r", encoding="utf-8") as f:
                html_content = f.read()
            return Response(html_content, mimetype="text/html")

        return jsonify(report), 200

    @app.route("/performance", methods=["GET"])
    def get_performance():
        """Retrieve rolling time-window performance tracking history."""
        if not DEFAULT_HISTORY_PATH.exists():
            return jsonify({
                "status": "NO_HISTORY",
                "message": "No performance history recorded yet. Run monitoring/performance_tracker.py first."
            }), 404

        df_perf = pd.read_csv(DEFAULT_HISTORY_PATH)
        limit = request.args.get("limit", default=20, type=int)
        records = df_perf.tail(limit).to_dict(orient="records")

        return jsonify({
            "total_windows_recorded": len(df_perf),
            "returned_count": len(records),
            "history": records
        }), 200

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "Not Found", "message": "The requested endpoint does not exist."}), 404

    @app.errorhandler(405)
    def method_not_allowed(e):
        return jsonify({"error": "Method Not Allowed", "message": "HTTP method not supported on this endpoint."}), 405

    @app.errorhandler(500)
    def server_error(e):
        return jsonify({"error": "Internal Server Error", "message": str(e)}), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
