"""
Unit tests for Streamlit Dashboard data loading and tab data integrity.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import pandas as pd
from dashboard import load_performance_data, load_logs_data, load_reference_data


def test_dashboard_performance_data_loading():
    df_perf = load_performance_data()
    assert not df_perf.empty
    assert "f1_score" in df_perf.columns
    assert "accuracy" in df_perf.columns
    assert "roc_auc" in df_perf.columns
    assert "precision" in df_perf.columns
    assert "recall" in df_perf.columns


def test_dashboard_logs_data_loading():
    df_logs = load_logs_data()
    assert not df_logs.empty
    assert "fraud_probability" in df_logs.columns
    assert "decision" in df_logs.columns
    assert "risk_tier" in df_logs.columns


def test_dashboard_reference_data_loading():
    df_ref = load_reference_data()
    assert not df_ref.empty
    assert "amount" in df_ref.columns
    assert "merchant_category" in df_ref.columns
    assert "device_trust_score" in df_ref.columns
