"""
Pipeline Monitoring Runner.
Compares reference baseline data against incoming production data
to detect distribution shifts, feature drift, and prediction drift.
"""

import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import argparse
from datetime import datetime
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np

from src.config import Config, load_config
from monitoring.drift_detector import (
    calculate_psi,
    calculate_categorical_psi,
    calculate_ks_test,
    classify_drift_status
)


class PipelineMonitor:
    """
    Monitors data quality, feature stability, and model predictions over time.
    """

    def __init__(self, config: Optional[Config] = None, config_path: str = "config.yaml"):
        self.config = config or load_config(config_path)
        self.mon_cfg = self.config.monitoring_params
        self.warn_thresh = self.mon_cfg.get("thresholds", {}).get("psi_warning", 0.10)
        self.alert_thresh = self.mon_cfg.get("thresholds", {}).get("psi_alert", 0.25)
        self.ks_alpha = self.mon_cfg.get("thresholds", {}).get("ks_alpha", 0.05)

    def run_drift_analysis(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        prediction_col: str = "fraud_probability"
    ) -> Dict[str, Any]:
        """
        Analyze drift across numerical features, categorical features, and output probabilities.
        """
        report = {
            "timestamp": datetime.now().isoformat(),
            "reference_sample_count": len(reference_df),
            "current_sample_count": len(current_df),
            "overall_status": "HEALTHY",
            "feature_drift": {},
            "prediction_drift": None,
            "missing_value_rates": {}
        }

        has_warning = False
        has_alert = False

        # 1. Numerical Feature Drift
        for num_col in self.config.numerical_features:
            if num_col in reference_df.columns and num_col in current_df.columns:
                ref_vals = reference_df[num_col].dropna().values
                curr_vals = current_df[num_col].dropna().values

                psi = calculate_psi(ref_vals, curr_vals, num_bins=self.mon_cfg.get("psi_num_bins", 10))
                ks_stat, ks_pval = calculate_ks_test(ref_vals, curr_vals)
                status = classify_drift_status(psi, self.warn_thresh, self.alert_thresh)

                if status == "SEVERE_DRIFT":
                    has_alert = True
                elif status == "MODERATE_DRIFT":
                    has_warning = True

                report["feature_drift"][num_col] = {
                    "type": "numerical",
                    "psi": round(psi, 4),
                    "ks_statistic": round(ks_stat, 4),
                    "ks_p_value": round(ks_pval, 6),
                    "is_statistically_significant": bool(ks_pval < self.ks_alpha),
                    "drift_status": status,
                    "ref_mean": round(float(np.mean(ref_vals)), 4) if len(ref_vals) > 0 else None,
                    "curr_mean": round(float(np.mean(curr_vals)), 4) if len(curr_vals) > 0 else None
                }

        # 2. Categorical Feature Drift
        for cat_col in self.config.categorical_features:
            if cat_col in reference_df.columns and cat_col in current_df.columns:
                ref_series = reference_df[cat_col].dropna().astype(str)
                curr_series = current_df[cat_col].dropna().astype(str)

                psi = calculate_categorical_psi(ref_series, curr_series)
                status = classify_drift_status(psi, self.warn_thresh, self.alert_thresh)

                if status == "SEVERE_DRIFT":
                    has_alert = True
                elif status == "MODERATE_DRIFT":
                    has_warning = True

                report["feature_drift"][cat_col] = {
                    "type": "categorical",
                    "psi": round(psi, 4),
                    "drift_status": status
                }

        # 3. Missing Value Rates
        for col in self.config.get_all_feature_cols():
            if col in current_df.columns:
                missing_pct = current_df[col].isna().mean() * 100
                report["missing_value_rates"][col] = round(float(missing_pct), 2)

        # 4. Prediction Drift
        if prediction_col in current_df.columns:
            curr_probs = current_df[prediction_col].dropna().values
            
            if prediction_col in reference_df.columns:
                ref_probs = reference_df[prediction_col].dropna().values
                pred_psi = calculate_psi(ref_probs, curr_probs, num_bins=10)
                pred_status = classify_drift_status(pred_psi, self.warn_thresh, self.alert_thresh)
                
                if pred_status == "SEVERE_DRIFT":
                    has_alert = True
                elif pred_status == "MODERATE_DRIFT":
                    has_warning = True

                report["prediction_drift"] = {
                    "psi": round(pred_psi, 4),
                    "drift_status": pred_status,
                    "current_mean_score": round(float(np.mean(curr_probs)), 4),
                    "reference_mean_score": round(float(np.mean(ref_probs)), 4),
                    "current_fraud_rate_pct": round(float((curr_probs >= self.config.default_threshold).mean() * 100), 2)
                }
            else:
                report["prediction_drift"] = {
                    "psi": None,
                    "drift_status": "REFERENCE_SCORES_NOT_AVAILABLE",
                    "current_mean_score": round(float(np.mean(curr_probs)), 4),
                    "current_fraud_rate_pct": round(float((curr_probs >= self.config.default_threshold).mean() * 100), 2)
                }

        # Overall Status
        if has_alert:
            report["overall_status"] = "DRIFT_ALERT_ACTION_REQUIRED"
        elif has_warning:
            report["overall_status"] = "WARNING_MODERATE_DRIFT"
        else:
            report["overall_status"] = "HEALTHY_NO_DRIFT"

        return report

    def print_report(self, report: Dict[str, Any]):
        """Pretty-print drift analysis results."""
        print("\n" + "=" * 70)
        print(f"             ML PIPELINE MONITORING & DRIFT REPORT             ")
        print("=" * 70)
        print(f"Timestamp       : {report['timestamp']}")
        print(f"Reference Count : {report['reference_sample_count']}")
        print(f"Current Count   : {report['current_sample_count']}")
        print(f"Overall Status  : {report['overall_status']}")
        print("-" * 70)
        print(f"{'Feature Name':<32} {'Type':<12} {'PSI':<10} {'Status':<15}")
        print("-" * 70)
        for feat, details in report["feature_drift"].items():
            status_indicator = details["drift_status"]
            print(f"{feat:<32} {details['type']:<12} {details['psi']:<10.4f} {status_indicator:<15}")
        
        if report["prediction_drift"]:
            pd_info = report["prediction_drift"]
            print("-" * 70)
            psi_str = f"{pd_info['psi']:.4f}" if pd_info['psi'] is not None else "N/A"
            print(f"Prediction Drift PSI : {psi_str} ({pd_info['drift_status']})")
            print(f"Avg Prediction Score : {pd_info['current_mean_score']:.4f}")
            print(f"Flagged Fraud Rate   : {pd_info['current_fraud_rate_pct']:.2f}%")
        print("=" * 70)

    def save_report(self, report: Dict[str, Any], output_path: Optional[str] = None):
        """Save report as JSON."""
        save_path = output_path or os.path.join(str(self.config.monitoring_report_dir), f"drift_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\n[Monitoring] Saved drift report to: '{save_path}'")


def main():
    parser = argparse.ArgumentParser(description="Run drift monitoring analysis.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--reference", type=str, default="data/raw/transactions.csv", help="Path to reference baseline CSV")
    parser.add_argument("--production", type=str, default="data/processed/batch_predictions.csv", help="Path to production batch CSV")
    parser.add_argument("--output", type=str, default=None, help="Output path for JSON drift report")
    args = parser.parse_args()

    monitor = PipelineMonitor(config_path=args.config)

    ref_df = pd.read_csv(args.reference)
    prod_df = pd.read_csv(args.production)

    report = monitor.run_drift_analysis(ref_df, prod_df)
    monitor.print_report(report)
    monitor.save_report(report, output_path=args.output)


if __name__ == "__main__":
    main()
