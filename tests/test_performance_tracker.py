"""
Unit tests for the performance_tracker module (Delayed Ground-Truth & Rolling Metrics).
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
from datetime import datetime, timedelta
import pytest
import numpy as np
import pandas as pd

from src.config import load_config
from monitoring.performance_tracker import (
    PerformanceTracker,
    simulate_delayed_labels,
    run_tracker_pipeline
)


@pytest.fixture
def tracker_config():
    return load_config("config.yaml")


@pytest.fixture
def synthetic_labeled_batch():
    np.random.seed(42)
    n = 200
    start = datetime(2026, 1, 1, 0, 0, 0)
    timestamps = [start + timedelta(hours=i*3) for i in range(n)]
    
    # Generate true labels (5% fraud)
    y_true = np.random.choice([0, 1], size=n, p=[0.95, 0.05])
    # Generate probabilities (well-calibrated)
    y_probs = np.where(y_true == 1, np.random.uniform(0.7, 0.99, n), np.random.uniform(0.01, 0.3, n))
    y_pred = (y_probs >= 0.5).astype(int)

    df = pd.DataFrame({
        "transaction_id": [f"TXN_{i:04d}" for i in range(n)],
        "timestamp": timestamps,
        "amount": np.random.exponential(50.0, n),
        "is_fraud": y_true,
        "fraud_probability": y_probs,
        "is_fraud_prediction": y_pred
    })
    return df


def test_simulate_delayed_labels(synthetic_labeled_batch):
    df_delayed = simulate_delayed_labels(synthetic_labeled_batch, target_col="is_fraud", mean_delay_days=5.0)
    
    assert "label_arrival_timestamp" in df_delayed.columns
    assert "ground_truth" in df_delayed.columns
    assert (df_delayed["label_arrival_timestamp"] >= df_delayed["timestamp"]).all()
    assert (df_delayed["ground_truth"] == synthetic_labeled_batch["is_fraud"]).all()


def test_compute_window_metrics(tracker_config, synthetic_labeled_batch):
    tracker = PerformanceTracker(config=tracker_config)
    df_delayed = simulate_delayed_labels(synthetic_labeled_batch)

    metrics = tracker.compute_window_metrics(
        df_delayed,
        y_true_col="ground_truth",
        y_prob_col="fraud_probability",
        y_pred_col="is_fraud_prediction"
    )

    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1_score" in metrics
    assert "roc_auc" in metrics
    assert "pr_auc" in metrics
    assert "status" in metrics

    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
    assert 0.0 <= metrics["f1_score"] <= 1.0
    assert metrics["status"] == "OPTIMAL"


def test_rolling_performance_computation(tracker_config, synthetic_labeled_batch):
    tracker = PerformanceTracker(config=tracker_config)
    df_delayed = simulate_delayed_labels(synthetic_labeled_batch)

    # 7-day rolling windows with 3-day steps
    rolling_df = tracker.compute_rolling_performance(
        df_delayed,
        window_size="7D",
        step_size="3D",
        timestamp_col="timestamp"
    )

    assert not rolling_df.empty
    assert "window_start" in rolling_df.columns
    assert "window_end" in rolling_df.columns
    assert "f1_score" in rolling_df.columns
    assert len(rolling_df) >= 3


def test_performance_history_persistence(tracker_config, synthetic_labeled_batch, tmp_path):
    out_csv = tmp_path / "test_perf_history.csv"
    tracker = PerformanceTracker(config=tracker_config, history_path=out_csv)
    df_delayed = simulate_delayed_labels(synthetic_labeled_batch)

    rolling_df = tracker.compute_rolling_performance(df_delayed, window_size="7D", step_size="7D")
    saved_path = tracker.log_performance_history(rolling_df, output_path=out_csv)

    assert os.path.exists(saved_path)
    loaded = pd.read_csv(saved_path)
    assert len(loaded) == len(rolling_df)
    assert "accuracy" in loaded.columns

    # Test appending deduplication
    tracker.log_performance_history(rolling_df, output_path=out_csv)
    loaded_again = pd.read_csv(saved_path)
    assert len(loaded_again) == len(rolling_df) # No duplicate rows


def test_api_performance_endpoint():
    from app import create_app
    app = create_app("config.yaml")
    app.config["TESTING"] = True
    client = app.test_client()

    response = client.get("/performance")
    assert response.status_code == 200
    data = response.get_json()
    assert "total_windows_recorded" in data
    assert "history" in data
    assert len(data["history"]) > 0
