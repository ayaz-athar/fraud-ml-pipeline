"""
Unit tests for drift detection and monitoring.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import numpy as np
import pandas as pd
from monitoring.drift_detector import (
    calculate_psi,
    calculate_categorical_psi,
    calculate_ks_test,
    classify_drift_status
)
from monitoring.monitor import PipelineMonitor
from src.config import load_config


def test_psi_identical_distributions():
    np.random.seed(42)
    expected = np.random.normal(0, 1, 1000)
    actual = np.random.normal(0, 1, 1000)

    psi = calculate_psi(expected, actual)
    assert psi < 0.10
    assert classify_drift_status(psi) == "NO_DRIFT"


def test_psi_shifted_distribution():
    np.random.seed(42)
    expected = np.random.normal(0, 1, 1000)
    # Significant mean shift
    actual = np.random.normal(3.5, 1, 1000)

    psi = calculate_psi(expected, actual)
    assert psi > 0.25
    assert classify_drift_status(psi) == "SEVERE_DRIFT"


def test_categorical_psi_shift():
    expected = pd.Series(["visa"] * 500 + ["mastercard"] * 500)
    # Massive shift to amex and discover
    actual = pd.Series(["amex"] * 800 + ["discover"] * 200)

    psi = calculate_categorical_psi(expected, actual)
    assert psi > 0.25
    assert classify_drift_status(psi) == "SEVERE_DRIFT"


def test_ks_test():
    np.random.seed(42)
    sample1 = np.random.normal(0, 1, 500)
    sample2 = np.random.normal(2, 1, 500)

    ks_stat, p_val = calculate_ks_test(sample1, sample2)
    assert ks_stat > 0.5
    assert p_val < 0.001


def test_pipeline_monitor_run():
    config = load_config("config.yaml")
    monitor = PipelineMonitor(config)

    ref_df = pd.DataFrame({
        "amount": np.random.lognormal(3.5, 0.8, 500),
        "distance_from_home": np.random.exponential(12.0, 500),
        "distance_from_last_transaction": np.random.exponential(5.0, 500),
        "ratio_to_median_amount": np.random.uniform(0.5, 2.0, 500),
        "transactions_last_24h": np.random.poisson(2, 500),
        "device_trust_score": np.random.beta(8, 2, 500),
        "merchant_category": np.random.choice(["grocery", "electronics"], 500),
        "card_type": np.random.choice(["visa", "mastercard"], 500),
        "is_online_order": np.random.choice([0, 1], 500)
    })

    # Exact copy -> should be healthy
    report = monitor.run_drift_analysis(ref_df, ref_df.copy())
    assert report["overall_status"] == "HEALTHY_NO_DRIFT"
    assert len(report["feature_drift"]) == 9
