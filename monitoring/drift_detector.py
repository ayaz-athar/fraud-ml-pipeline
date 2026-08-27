"""
Drift Detection Statistical Algorithms.
Calculates Population Stability Index (PSI), Kolmogorov-Smirnov 2-sample tests,
and categorical frequency divergences for ML monitoring.
"""

from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from scipy import stats


def calculate_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    num_bins: int = 10,
    epsilon: float = 1e-4
) -> float:
    """
    Calculate Population Stability Index (PSI) for continuous numerical variables.

    Formula:
      PSI = sum( (Actual% - Expected%) * ln(Actual% / Expected%) )
    """
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    # Determine bin edges from expected (reference) dataset
    quantiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(expected, quantiles)
    bin_edges = np.unique(bin_edges)  # Handle duplicate quantile values
    
    if len(bin_edges) < 2:
        return 0.0

    # Ensure finite coverage
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    # Count samples per bin
    expected_counts = np.histogram(expected, bins=bin_edges)[0]
    actual_counts = np.histogram(actual, bins=bin_edges)[0]

    # Convert to proportions with smoothing epsilon
    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)

    expected_pct = np.where(expected_pct == 0, epsilon, expected_pct)
    actual_pct = np.where(actual_pct == 0, epsilon, actual_pct)

    # Calculate PSI components
    psi_values = (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)
    return float(np.sum(psi_values))


def calculate_categorical_psi(
    expected_series: pd.Series,
    actual_series: pd.Series,
    epsilon: float = 1e-4
) -> float:
    """
    Calculate PSI across discrete categorical categories.
    """
    expected_counts = expected_series.value_counts(normalize=True)
    actual_counts = actual_series.value_counts(normalize=True)

    all_categories = sorted(list(set(expected_counts.index).union(set(actual_counts.index))))
    
    expected_pct = np.array([expected_counts.get(cat, epsilon) for cat in all_categories])
    actual_pct = np.array([actual_counts.get(cat, epsilon) for cat in all_categories])

    # Normalize after adding epsilon
    expected_pct = expected_pct / expected_pct.sum()
    actual_pct = actual_pct / actual_pct.sum()

    psi_values = (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)
    return float(np.sum(psi_values))


def calculate_ks_test(
    expected: np.ndarray,
    actual: np.ndarray
) -> Tuple[float, float]:
    """
    Perform two-sample Kolmogorov-Smirnov test for continuous distributions.
    Returns: (ks_statistic, p_value)
    """
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    if len(expected) == 0 or len(actual) == 0:
        return 0.0, 1.0

    res = stats.ks_2samp(expected, actual)
    return float(res.statistic), float(res.pvalue)


def classify_drift_status(
    psi: float,
    warning_thresh: float = 0.10,
    alert_thresh: float = 0.25
) -> str:
    """
    Classify drift severity level based on industry standard PSI thresholds:
    - PSI < 0.10: NO_DRIFT (Green)
    - 0.10 <= PSI < 0.25: MODERATE_DRIFT (Yellow)
    - PSI >= 0.25: SEVERE_DRIFT (Red)
    """
    if psi < warning_thresh:
        return "NO_DRIFT"
    elif psi < alert_thresh:
        return "MODERATE_DRIFT"
    return "SEVERE_DRIFT"
