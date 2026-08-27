"""
Unit tests for the alerts module (Threshold Evaluation, Logging, and Webhooks).
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
from unittest.mock import patch, MagicMock
import pytest
import pandas as pd

from src.config import load_config
from monitoring.alerts import AlertManager, run_alert_daemon


@pytest.fixture
def alert_manager(tmp_path):
    config = load_config("config.yaml")
    log_file = tmp_path / "test_alerts.log"
    config.alert_log_path = log_file
    return AlertManager(config=config)


def test_write_alert_log(alert_manager, tmp_path):
    alert_manager.write_alert_log("CRITICAL", "DATA_DRIFT", "Test drift alert", {"psi": 0.35})
    
    assert os.path.exists(str(alert_manager.log_path))
    with open(str(alert_manager.log_path), "r", encoding="utf-8") as f:
        content = f.read()
    assert "CRITICAL" in content
    assert "DATA_DRIFT" in content
    assert "Test drift alert" in content


def test_evaluate_drift_breaches(alert_manager):
    # Simulated drift report with breaches
    fake_report = {
        "summary": {
            "drift_share_pct": 45.0, # Exceeds 33% threshold
            "total_features_tested": 9,
            "drifted_features_count": 4
        },
        "features": {
            "amount": {
                "psi": 0.38, # Exceeds 0.25 threshold
                "status": "DRIFT_DETECTED",
                "p_value": 0.0001,
                "test_used": "KS-test"
            },
            "card_type": {
                "psi": 0.04,
                "status": "NO_DRIFT",
                "p_value": 0.85
            }
        }
    }

    breaches = alert_manager.evaluate_drift(fake_report)
    assert len(breaches) >= 2 # feature breach + dataset drift breach
    categories = [b["category"] for b in breaches]
    assert "DATA_DRIFT" in categories
    assert "DATASET_DRIFT" in categories


def test_evaluate_performance_breaches(alert_manager):
    fake_perf = pd.DataFrame([{
        "window": "2026-03-01 to 2026-03-08",
        "f1_score": 0.84, # Below 0.92 threshold
        "recall": 0.82,   # Below 0.90 threshold
        "precision": 0.80,# Below 0.85 threshold
        "roc_auc": 0.91   # Below 0.95 threshold
    }])

    breaches = alert_manager.evaluate_performance(fake_perf)
    assert len(breaches) == 4
    metrics_breached = [b["metric"] for b in breaches]
    assert "f1_score" in metrics_breached
    assert "recall" in metrics_breached


def test_send_webhook_notification_mocked(alert_manager):
    breaches = [{"category": "DATA_DRIFT", "message": "High PSI on amount"}]
    
    with patch("requests.post") as mock_post:
        mock_post.return_value.status_code = 200
        alert_manager.webhook_url = "https://hooks.slack.com/services/MOCK/WEBHOOK"
        
        success = alert_manager.send_webhook_notification("CRITICAL", "Incident", breaches)
        assert success is True
        assert mock_post.called


def test_run_check_workflow(alert_manager):
    res = alert_manager.run_check(simulate_breach=False)
    assert "timestamp" in res
    assert "status" in res
    assert "total_breaches" in res


def test_run_alert_daemon_single_iteration(alert_manager):
    # Test that daemon runs and stops after max_iterations=1 without crashing
    run_alert_daemon(interval_seconds=1, max_iterations=1, simulate_breach=False)
