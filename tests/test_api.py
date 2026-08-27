"""
Unit tests for Flask REST API endpoints and inference logging.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import pytest
from app import create_app
from monitoring.logger import get_logs_dataframe, DB_PATH, CSV_PATH


@pytest.fixture
def client():
    app = create_app("config.yaml")
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


@pytest.fixture
def valid_transaction():
    return {
        "amount": 75.20,
        "distance_from_home": 4.5,
        "distance_from_last_transaction": 1.2,
        "ratio_to_median_amount": 1.05,
        "transactions_last_24h": 2,
        "device_trust_score": 0.94,
        "merchant_category": "dining",
        "card_type": "visa",
        "is_online_order": 0
    }


def test_index_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "online"
    assert "endpoints" in data


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["status"] == "healthy"
    assert data["model_type"] == "XGBClassifier"
    assert "expected_schema" in data


def test_predict_single_legitimate(client, valid_transaction):
    response = client.post(
        "/predict",
        data=json.dumps(valid_transaction),
        content_type="application/json"
    )
    assert response.status_code == 200
    data = response.get_json()
    assert "request_id" in data
    assert "latency_ms" in data
    assert "result" in data
    
    result = data["result"]
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["is_fraud"] in [0, 1]
    assert result["decision"] in ["APPROVED", "FRAUD_ALERT"]
    assert result["risk_tier"] in ["LOW", "MEDIUM", "HIGH"]


def test_predict_single_fraud(client):
    fraud_txn = {
        "amount": 3500.00,
        "distance_from_home": 550.0,
        "distance_from_last_transaction": 320.0,
        "ratio_to_median_amount": 25.0,
        "transactions_last_24h": 12,
        "device_trust_score": 0.02,
        "merchant_category": "crypto_gaming",
        "card_type": "mastercard",
        "is_online_order": 1
    }
    response = client.post(
        "/predict",
        data=json.dumps(fraud_txn),
        content_type="application/json"
    )
    assert response.status_code == 200
    data = response.get_json()
    result = data["result"]
    assert result["fraud_probability"] > 0.50
    assert result["is_fraud"] == 1
    assert result["decision"] == "FRAUD_ALERT"
    assert result["risk_tier"] == "HIGH"


def test_predict_batch(client, valid_transaction):
    batch = [
        valid_transaction,
        {
            "amount": 2900.0,
            "distance_from_home": 400.0,
            "distance_from_last_transaction": 250.0,
            "ratio_to_median_amount": 18.0,
            "transactions_last_24h": 8,
            "device_trust_score": 0.05,
            "merchant_category": "electronics",
            "card_type": "amex",
            "is_online_order": 1
        }
    ]
    response = client.post(
        "/predict",
        data=json.dumps(batch),
        content_type="application/json"
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["total_processed"] == 2
    assert len(data["results"]) == 2


def test_predict_missing_feature(client):
    bad_payload = {
        "amount": 100.0,
        "distance_from_home": 10.0
        # Missing other required features
    }
    response = client.post(
        "/predict",
        data=json.dumps(bad_payload),
        content_type="application/json"
    )
    assert response.status_code == 422
    data = response.get_json()
    assert data["error"] == "Missing Required Features"
    assert "missing_features" in data


def test_predict_invalid_json(client):
    response = client.post(
        "/predict",
        data="not-a-json-string",
        content_type="application/json"
    )
    assert response.status_code == 400


def test_inference_logging(client, valid_transaction):
    initial_logs = len(get_logs_dataframe())
    
    # Send a request
    client.post(
        "/predict",
        data=json.dumps(valid_transaction),
        content_type="application/json"
    )
    
    df_after = get_logs_dataframe()
    assert len(df_after) == initial_logs + 1
    assert "fraud_probability" in df_after.columns
    assert "amount" in df_after.columns


def test_logs_endpoint(client):
    response = client.get("/logs?limit=5")
    assert response.status_code == 200
    data = response.get_json()
    assert "total_logs" in data
    assert "logs" in data
