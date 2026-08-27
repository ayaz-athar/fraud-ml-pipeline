"""
Unit tests for the drift_detection module (Scipy KS-Test, PSI, HTML & JSON reports).
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import json
import pytest
import numpy as np
import pandas as pd

from src.config import load_config
from monitoring.drift_detection import DriftDetector, run_drift_analysis_cli


@pytest.fixture
def detector():
    config = load_config("config.yaml")
    return DriftDetector(config=config)


@pytest.fixture
def reference_and_current_data():
    np.random.seed(42)
    n = 1000
    
    # Reference data
    ref_df = pd.DataFrame({
        "amount": np.random.lognormal(3.5, 0.8, n),
        "distance_from_home": np.random.exponential(12.0, n),
        "distance_from_last_transaction": np.random.exponential(5.0, n),
        "ratio_to_median_amount": np.random.uniform(0.5, 2.0, n),
        "transactions_last_24h": np.random.poisson(2, n),
        "device_trust_score": np.random.beta(8, 2, n),
        "merchant_category": np.random.choice(["grocery", "dining", "retail"], n, p=[0.5, 0.3, 0.2]),
        "card_type": np.random.choice(["visa", "mastercard"], n, p=[0.6, 0.4]),
        "is_online_order": np.random.choice([0, 1], n, p=[0.7, 0.3])
    })

    # Shifted Current Data (Heavy drift in amount, distance, and merchant)
    curr_df = pd.DataFrame({
        "amount": np.random.lognormal(5.5, 1.2, n), # Extreme amount shift
        "distance_from_home": np.random.exponential(150.0, n), # Extreme distance shift
        "distance_from_last_transaction": np.random.exponential(5.0, n), # Unchanged
        "ratio_to_median_amount": np.random.uniform(0.5, 2.0, n), # Unchanged
        "transactions_last_24h": np.random.poisson(2, n), # Unchanged
        "device_trust_score": np.random.beta(8, 2, n), # Unchanged
        "merchant_category": np.random.choice(["crypto_gaming", "electronics"], n, p=[0.6, 0.4]), # Categorical drift
        "card_type": np.random.choice(["visa", "mastercard"], n, p=[0.6, 0.4]), # Unchanged
        "is_online_order": np.random.choice([0, 1], n, p=[0.7, 0.3]) # Unchanged
    })

    return ref_df, curr_df


def test_ks_numerical_no_drift(detector):
    np.random.seed(42)
    ref = np.random.normal(100, 15, 1000)
    curr = np.random.normal(100, 15, 1000)

    res = detector.test_numerical_feature("amount", ref, curr)
    assert res["status"] == "NO_DRIFT"
    assert res["is_drifted"] is False
    assert res["p_value"] > 0.05
    assert res["ks_statistic"] < 0.10


def test_ks_numerical_significant_drift(detector):
    np.random.seed(42)
    ref = np.random.normal(50, 10, 1000)
    curr = np.random.normal(180, 40, 1000) # Heavy shift

    res = detector.test_numerical_feature("amount", ref, curr)
    assert res["status"] == "DRIFT_DETECTED"
    assert res["is_drifted"] is True
    assert res["p_value"] < 0.001
    assert res["ks_statistic"] > 0.50


def test_categorical_drift(detector):
    ref_series = pd.Series(["grocery"] * 800 + ["dining"] * 200)
    curr_series = pd.Series(["crypto_gaming"] * 700 + ["electronics"] * 300)

    res = detector.test_categorical_feature("merchant_category", ref_series, curr_series)
    assert res["status"] == "DRIFT_DETECTED"
    assert res["is_drifted"] is True
    assert res["psi"] > 0.25


def test_full_detection_workflow(detector, reference_and_current_data):
    ref_df, curr_df = reference_and_current_data
    report = detector.run_detection(ref_df, curr_df)

    assert "summary" in report
    assert "features" in report
    assert "metadata" in report

    summary = report["summary"]
    assert summary["total_features_tested"] == 9
    assert summary["drifted_features_count"] >= 3 # amount, distance_from_home, merchant_category
    assert summary["drift_share_pct"] > 30.0

    # Check that amount was flagged
    assert report["features"]["amount"]["is_drifted"] is True
    assert report["features"]["distance_from_home"]["is_drifted"] is True
    assert report["features"]["merchant_category"]["is_drifted"] is True


def test_export_json_and_html(detector, reference_and_current_data, tmp_path):
    ref_df, curr_df = reference_and_current_data
    report = detector.run_detection(ref_df, curr_df)

    json_path = str(tmp_path / "test_report.json")
    html_path = str(tmp_path / "test_report.html")

    detector.save_json_report(report, json_path)
    detector.save_html_report(report, html_path)

    assert os.path.exists(json_path)
    assert os.path.exists(html_path)

    # Verify JSON content
    with open(json_path, "r", encoding="utf-8") as f:
        loaded_json = json.load(f)
    assert loaded_json["summary"]["total_features_tested"] == 9

    # Verify HTML content
    with open(html_path, "r", encoding="utf-8") as f:
        html_text = f.read()
    assert "<html" in html_text
    assert "Feature Drift Analysis Dashboard" in html_text
    assert "amount" in html_text


def test_api_drift_report_endpoint(tmp_path):
    from app import create_app
    app = create_app("config.yaml")
    app.config["TESTING"] = True
    client = app.test_client()

    # Request JSON drift report
    res_json = client.get("/drift-report?format=json")
    assert res_json.status_code == 200
    data = res_json.get_json()
    assert "summary" in data

    # Request HTML drift dashboard
    res_html = client.get("/drift-report?format=html")
    assert res_html.status_code == 200
    assert b"Feature Drift Analysis Dashboard" in res_html.data
