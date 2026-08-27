"""
Unit tests for inference and prediction engine.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import pandas as pd
from src.config import load_config
from src.predict import FraudPredictor


@pytest.fixture
def predictor():
    config = load_config("config.yaml")
    return FraudPredictor(config)


def test_predict_single(predictor):
    sample = {
        "amount": 120.50,
        "distance_from_home": 5.0,
        "distance_from_last_transaction": 2.0,
        "ratio_to_median_amount": 1.1,
        "transactions_last_24h": 3,
        "device_trust_score": 0.85,
        "merchant_category": "grocery",
        "card_type": "visa",
        "is_online_order": 0
    }

    result = predictor.predict_single(sample)

    assert "fraud_probability" in result
    assert "is_fraud" in result
    assert "decision" in result
    assert "risk_tier" in result
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["is_fraud"] in [0, 1]
    assert result["decision"] in ["APPROVED", "FRAUD_ALERT"]
    assert result["risk_tier"] in ["LOW", "MEDIUM", "HIGH"]


def test_predict_single_with_unseen_category(predictor):
    # Unseen merchant category should be handled safely by OneHotEncoder handle_unknown='ignore'
    sample = {
        "amount": 2500.00,
        "distance_from_home": 600.0,
        "distance_from_last_transaction": 450.0,
        "ratio_to_median_amount": 25.0,
        "transactions_last_24h": 15,
        "device_trust_score": 0.01,
        "merchant_category": "completely_new_unseen_category",
        "card_type": "unknown_card",
        "is_online_order": 1
    }

    result = predictor.predict_single(sample)
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["is_fraud"] == 1
    assert result["risk_tier"] == "HIGH"


def test_predict_batch(predictor):
    df = pd.DataFrame([
        {
            "transaction_id": "TX_001",
            "amount": 25.0,
            "distance_from_home": 2.0,
            "distance_from_last_transaction": 1.0,
            "ratio_to_median_amount": 0.8,
            "transactions_last_24h": 1,
            "device_trust_score": 0.95,
            "merchant_category": "dining",
            "card_type": "visa",
            "is_online_order": 0
        },
        {
            "transaction_id": "TX_002",
            "amount": 3500.0,
            "distance_from_home": 500.0,
            "distance_from_last_transaction": 300.0,
            "ratio_to_median_amount": 20.0,
            "transactions_last_24h": 10,
            "device_trust_score": 0.02,
            "merchant_category": "crypto_gaming",
            "card_type": "mastercard",
            "is_online_order": 1
        }
    ])

    results_df = predictor.predict_batch(df)

    assert "fraud_probability" in results_df.columns
    assert "is_fraud_prediction" in results_df.columns
    assert "decision" in results_df.columns
    assert "risk_tier" in results_df.columns
    assert len(results_df) == 2
