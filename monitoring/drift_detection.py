"""
Feature & Prediction Drift Detection Module.
Compares incoming production prediction requests (from monitoring/logs.csv)
against baseline training data distributions using scipy.stats (2-sample KS test,
Chi-square contingency) and Population Stability Index (PSI).
Outputs comprehensive JSON and interactive HTML drift reports.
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
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats

from src.config import Config, load_config
from monitoring.drift_detector import calculate_psi, calculate_categorical_psi


class DriftDetector:
    """
    Production Statistical Drift Detector using Scipy KS-Test and PSI.
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        config_path: str = "config.yaml",
        ks_alpha: float = 0.05,
        ks_stat_threshold: float = 0.10,
        psi_threshold: float = 0.10,
        dataset_drift_threshold: float = 0.33
    ):
        self.config = config or load_config(config_path)
        mon_cfg = self.config.monitoring_params.get("thresholds", {})
        self.ks_alpha = mon_cfg.get("ks_alpha", ks_alpha)
        self.ks_stat_threshold = ks_stat_threshold
        self.psi_threshold = mon_cfg.get("psi_warning", psi_threshold)
        self.dataset_drift_threshold = dataset_drift_threshold

    def test_numerical_feature(
        self,
        feature_name: str,
        ref_values: np.ndarray,
        curr_values: np.ndarray
    ) -> Dict[str, Any]:
        """
        Run Two-Sample Kolmogorov-Smirnov test and PSI for a continuous feature.
        """
        ref_clean = ref_values[~np.isnan(ref_values)]
        curr_clean = curr_values[~np.isnan(curr_values)]

        if len(ref_clean) == 0 or len(curr_clean) == 0:
            return {
                "feature": feature_name,
                "type": "numerical",
                "status": "INSUFFICIENT_DATA",
                "is_drifted": False,
                "drift_score": 0.0,
                "p_value": 1.0,
                "psi": 0.0
            }

        # 1. Scipy Kolmogorov-Smirnov Test
        ks_res = stats.ks_2samp(ref_clean, curr_clean)
        ks_stat = float(ks_res.statistic)
        p_val = float(ks_res.pvalue)

        # 2. Population Stability Index
        psi_val = calculate_psi(ref_clean, curr_clean, num_bins=10)

        # 3. Descriptive Stats
        ref_mean = float(np.mean(ref_clean))
        curr_mean = float(np.mean(curr_clean))
        ref_std = float(np.std(ref_clean))
        curr_std = float(np.std(curr_clean))
        mean_diff_pct = float(((curr_mean - ref_mean) / (ref_mean + 1e-6)) * 100.0)

        # Decision rule: Drift flagged if statistically significant AND noticeable effect size
        is_drifted = bool(p_val < self.ks_alpha and (ks_stat >= self.ks_stat_threshold or psi_val >= self.psi_threshold))
        
        if is_drifted:
            status = "DRIFT_DETECTED"
        elif psi_val >= 0.08 or p_val < self.ks_alpha:
            status = "WARNING"
        else:
            status = "NO_DRIFT"

        return {
            "feature": feature_name,
            "type": "numerical",
            "test_used": "Kolmogorov-Smirnov (2-sample)",
            "ks_statistic": round(ks_stat, 4),
            "p_value": round(p_val, 6),
            "psi": round(psi_val, 4),
            "is_drifted": is_drifted,
            "status": status,
            "reference_stats": {
                "count": len(ref_clean),
                "mean": round(ref_mean, 4),
                "std": round(ref_std, 4),
                "median": round(float(np.median(ref_clean)), 4),
                "min": round(float(np.min(ref_clean)), 4),
                "max": round(float(np.max(ref_clean)), 4)
            },
            "current_stats": {
                "count": len(curr_clean),
                "mean": round(curr_mean, 4),
                "std": round(curr_std, 4),
                "median": round(float(np.median(curr_clean)), 4),
                "min": round(float(np.min(curr_clean)), 4),
                "max": round(float(np.max(curr_clean)), 4)
            },
            "mean_shift_pct": round(mean_diff_pct, 2)
        }

    def test_categorical_feature(
        self,
        feature_name: str,
        ref_series: pd.Series,
        curr_series: pd.Series
    ) -> Dict[str, Any]:
        """
        Run Chi-Square Contingency Test & Categorical PSI for a discrete feature.
        """
        ref_clean = ref_series.dropna().astype(str)
        curr_clean = curr_series.dropna().astype(str)

        if len(ref_clean) == 0 or len(curr_clean) == 0:
            return {
                "feature": feature_name,
                "type": "categorical",
                "status": "INSUFFICIENT_DATA",
                "is_drifted": False,
                "p_value": 1.0,
                "psi": 0.0
            }

        # Value distributions
        ref_counts = ref_clean.value_counts()
        curr_counts = curr_clean.value_counts()
        all_cats = sorted(list(set(ref_counts.index).union(set(curr_counts.index))))

        # Build contingency table
        table = np.array([
            [ref_counts.get(cat, 0) for cat in all_cats],
            [curr_counts.get(cat, 0) for cat in all_cats]
        ])

        # Chi-Square Test
        try:
            chi2_stat, p_val, dof, _ = stats.chi2_contingency(table)
            chi2_stat = float(chi2_stat)
            p_val = float(p_val)
        except Exception:
            chi2_stat, p_val = 0.0, 1.0

        # Categorical PSI
        psi_val = calculate_categorical_psi(ref_clean, curr_clean)

        is_drifted = bool(p_val < self.ks_alpha and psi_val >= self.psi_threshold)
        status = "DRIFT_DETECTED" if is_drifted else ("WARNING" if psi_val >= 0.08 else "NO_DRIFT")

        ref_dist = (ref_counts / len(ref_clean)).round(4).to_dict()
        curr_dist = (curr_counts / len(curr_clean)).round(4).to_dict()

        return {
            "feature": feature_name,
            "type": "categorical",
            "test_used": "Chi-Square Contingency & Categorical PSI",
            "chi2_statistic": round(chi2_stat, 4),
            "p_value": round(p_val, 6),
            "psi": round(psi_val, 4),
            "is_drifted": is_drifted,
            "status": status,
            "reference_distribution": ref_dist,
            "current_distribution": curr_dist
        }

    def run_detection(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        prediction_col: str = "fraud_probability"
    ) -> Dict[str, Any]:
        """
        Execute full drift detection analysis comparing reference and current dataframes.
        """
        num_features = self.config.numerical_features
        cat_features = self.config.categorical_features
        
        feature_results = {}
        drifted_count = 0
        total_tested = 0

        # Numerical Features
        for col in num_features:
            if col in reference_df.columns and col in current_df.columns:
                res = self.test_numerical_feature(
                    col,
                    reference_df[col].values,
                    current_df[col].values
                )
                feature_results[col] = res
                total_tested += 1
                if res["is_drifted"]:
                    drifted_count += 1

        # Categorical Features
        for col in cat_features:
            if col in reference_df.columns and col in current_df.columns:
                res = self.test_categorical_feature(
                    col,
                    reference_df[col],
                    current_df[col]
                )
                feature_results[col] = res
                total_tested += 1
                if res["is_drifted"]:
                    drifted_count += 1

        drift_share = round((drifted_count / total_tested) if total_tested > 0 else 0.0, 4)
        dataset_drift_detected = bool(drift_share >= self.dataset_drift_threshold)

        # Output Prediction Drift (if present)
        prediction_drift_res = None
        if prediction_col in current_df.columns:
            curr_probs = current_df[prediction_col].dropna().values
            if prediction_col in reference_df.columns:
                ref_probs = reference_df[prediction_col].dropna().values
                prediction_drift_res = self.test_numerical_feature("output_prediction", ref_probs, curr_probs)
            else:
                # Approximate baseline comparison
                prediction_drift_res = {
                    "feature": "output_prediction",
                    "type": "probability",
                    "current_mean_probability": round(float(np.mean(curr_probs)), 4),
                    "current_flagged_rate_pct": round(float((curr_probs >= self.config.default_threshold).mean() * 100.0), 2),
                    "sample_count": len(curr_probs)
                }

        report = {
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "reference_samples": len(reference_df),
                "current_samples": len(current_df),
                "ks_alpha_threshold": self.ks_alpha,
                "ks_stat_threshold": self.ks_stat_threshold,
                "psi_threshold": self.psi_threshold,
                "dataset_drift_threshold": self.dataset_drift_threshold
            },
            "summary": {
                "total_features_tested": total_tested,
                "drifted_features_count": drifted_count,
                "drift_share_pct": round(drift_share * 100.0, 2),
                "dataset_drift_detected": dataset_drift_detected,
                "health_status": "CRITICAL_DRIFT" if dataset_drift_detected else ("WARNING_DRIFT" if drifted_count > 0 else "HEALTHY")
            },
            "features": feature_results,
            "prediction_drift": prediction_drift_res
        }

        return report

    def save_json_report(self, report: Dict[str, Any], output_path: str) -> str:
        """Export drift report as JSON."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        return output_path

    def save_html_report(self, report: Dict[str, Any], output_path: str) -> str:
        """Export drift report as a rich interactive HTML dashboard."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        
        summary = report["summary"]
        metadata = report["metadata"]
        features = report["features"]

        status_color = "#10b981" if summary["health_status"] == "HEALTHY" else ("#f59e0b" if summary["health_status"] == "WARNING_DRIFT" else "#ef4444")
        status_badge_text = summary["health_status"].replace("_", " ")

        # Build Table Rows
        rows_html = []
        for feat_name, feat in features.items():
            f_type = feat.get("type", "N/A")
            f_status = feat.get("status", "N/A")
            f_drifted = feat.get("is_drifted", False)
            f_psi = feat.get("psi", 0.0)

            if f_status == "DRIFT_DETECTED":
                badge = '<span class="badge badge-danger">DRIFTED</span>'
            elif f_status == "WARNING":
                badge = '<span class="badge badge-warning">WARNING</span>'
            else:
                badge = '<span class="badge badge-success">STABLE</span>'

            if f_type == "numerical":
                ks_val = feat.get("ks_statistic", "N/A")
                pval_val = feat.get("p_value", "N/A")
                ref_m = feat.get("reference_stats", {}).get("mean", "N/A")
                curr_m = feat.get("current_stats", {}).get("mean", "N/A")
                shift = f"{feat.get('mean_shift_pct', 0.0):+0.2f}%"
            else:
                ks_val = feat.get("chi2_statistic", "N/A")
                pval_val = feat.get("p_value", "N/A")
                ref_m = "Distr."
                curr_m = "Distr."
                shift = "Categorical"

            row = f"""
            <tr>
                <td><strong>{feat_name}</strong></td>
                <td><span class="type-pill">{f_type}</span></td>
                <td>{badge}</td>
                <td><code>{ks_val}</code></td>
                <td><code>{pval_val}</code></td>
                <td><code>{f_psi}</code></td>
                <td>{ref_m}</td>
                <td>{curr_m}</td>
                <td><strong>{shift}</strong></td>
            </tr>
            """
            rows_html.append(row)

        table_rows_str = "\n".join(rows_html)

        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ML Pipeline Feature Drift Report</title>
    <style>
        :root {{
            --bg-color: #0f172a;
            --card-bg: #1e293b;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --border-color: #334155;
            --accent: #38bdf8;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-main);
            margin: 0;
            padding: 30px 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        .header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid var(--border-color);
            padding-bottom: 20px;
            margin-bottom: 25px;
        }}
        .title h1 {{
            margin: 0;
            font-size: 26px;
            color: #ffffff;
        }}
        .title p {{
            margin: 5px 0 0 0;
            color: var(--text-muted);
            font-size: 14px;
        }}
        .status-hero {{
            display: inline-block;
            padding: 8px 16px;
            border-radius: 9999px;
            font-weight: 700;
            font-size: 14px;
            background: {status_color}22;
            color: {status_color};
            border: 1px solid {status_color};
        }}
        .grid-cards {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 16px;
            margin-bottom: 25px;
        }}
        .card {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 18px;
        }}
        .card-label {{
            font-size: 13px;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        .card-value {{
            font-size: 24px;
            font-weight: 700;
            margin-top: 8px;
            color: #ffffff;
        }}
        .table-container {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            overflow-x: auto;
            margin-bottom: 25px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            text-align: left;
            font-size: 14px;
        }}
        th {{
            background: #111827;
            padding: 14px 16px;
            font-weight: 600;
            color: var(--text-muted);
            border-bottom: 1px solid var(--border-color);
        }}
        td {{
            padding: 14px 16px;
            border-bottom: 1px solid var(--border-color);
            color: var(--text-main);
        }}
        tr:hover td {{
            background: #273549;
        }}
        .badge {{
            display: inline-block;
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 600;
        }}
        .badge-success {{ background: rgba(16, 185, 129, 0.2); color: #34d399; }}
        .badge-warning {{ background: rgba(245, 158, 11, 0.2); color: #fbbf24; }}
        .badge-danger {{ background: rgba(239, 68, 68, 0.2); color: #f87171; }}
        .type-pill {{
            background: #334155;
            color: #cbd5e1;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 11px;
            text-transform: uppercase;
        }}
        code {{
            background: #0f172a;
            padding: 2px 6px;
            border-radius: 4px;
            color: #38bdf8;
            font-size: 13px;
        }}
        .footer {{
            text-align: center;
            color: var(--text-muted);
            font-size: 13px;
            margin-top: 30px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="title">
                <h1>Feature Drift Analysis Dashboard</h1>
                <p>Generated on {metadata['generated_at']} | Baseline Reference: {metadata['reference_samples']:,} samples | Current Requests: {metadata['current_samples']:,} samples</p>
            </div>
            <div>
                <span class="status-hero">{status_badge_text}</span>
            </div>
        </div>

        <div class="grid-cards">
            <div class="card">
                <div class="card-label">Features Tested</div>
                <div class="card-value">{summary['total_features_tested']}</div>
            </div>
            <div class="card">
                <div class="card-label">Drifted Features</div>
                <div class="card-value" style="color: {status_color};">{summary['drifted_features_count']}</div>
            </div>
            <div class="card">
                <div class="card-label">Drift Share</div>
                <div class="card-value">{summary['drift_share_pct']}%</div>
            </div>
            <div class="card">
                <div class="card-label">Dataset Decision</div>
                <div class="card-value">{"DRIFT DETECTED" if summary['dataset_drift_detected'] else "STABLE"}</div>
            </div>
        </div>

        <div class="table-container">
            <table>
                <thead>
                    <tr>
                        <th>Feature Name</th>
                        <th>Type</th>
                        <th>Status</th>
                        <th>Stat (KS / Chi2)</th>
                        <th>p-value (alpha={metadata['ks_alpha_threshold']})</th>
                        <th>PSI (Thresh={metadata['psi_threshold']})</th>
                        <th>Ref Mean</th>
                        <th>Current Mean</th>
                        <th>Mean Shift</th>
                    </tr>
                </thead>
                <tbody>
                    {table_rows_str}
                </tbody>
            </table>
        </div>

        <div class="footer">
            <p>ML Pipeline Monitoring Suite &bull; Scipy Stats KS-Test &bull; PSI Drift Detection</p>
        </div>
    </div>
</body>
</html>
"""
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        return output_path


def run_drift_analysis_cli(
    reference_path: str = "data/raw/transactions.csv",
    current_path: str = "monitoring/logs.csv",
    config_path: str = "config.yaml",
    output_format: str = "both",
    output_dir: str = "monitoring/reports"
) -> Dict[str, Any]:
    """Execute drift analysis from CLI arguments."""
    detector = DriftDetector(config_path=config_path)

    if not os.path.exists(reference_path):
        raise FileNotFoundError(f"Reference dataset not found at '{reference_path}'.")
    if not os.path.exists(current_path):
        raise FileNotFoundError(f"Incoming requests log not found at '{current_path}'.")

    ref_df = pd.read_csv(reference_path)
    curr_df = pd.read_csv(current_path)

    if curr_df.empty:
        print(f"[Drift Detection] '{current_path}' is empty. No incoming inference records to analyze.")
        return {}

    report = detector.run_detection(ref_df, curr_df)

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(output_dir, exist_ok=True)

    json_path = None
    html_path = None

    if output_format in ["json", "both"]:
        json_path = os.path.join(output_dir, f"drift_report_{timestamp_str}.json")
        detector.save_json_report(report, json_path)
        print(f"[Drift Detection] Exported JSON report to: '{json_path}'")

    if output_format in ["html", "both"]:
        html_path = os.path.join(output_dir, f"drift_report_{timestamp_str}.html")
        detector.save_html_report(report, html_path)
        print(f"[Drift Detection] Exported HTML visual dashboard to: '{html_path}'")

    # Console Summary
    summary = report["summary"]
    print("\n" + "=" * 70)
    print("                    FEATURE DRIFT DETECTION SUMMARY                   ")
    print("=" * 70)
    print(f"Health Status          : {summary['health_status']}")
    print(f"Total Features Tested  : {summary['total_features_tested']}")
    print(f"Drifted Features Count : {summary['drifted_features_count']} ({summary['drift_share_pct']}%)")
    print(f"Dataset Level Drift    : {'ALERT - RETRAINING RECOMMENDED' if summary['dataset_drift_detected'] else 'NO (STABLE)'}")
    print("-" * 70)
    print(f"{'Feature':<30} {'Type':<12} {'KS / Chi2':<10} {'p-value':<12} {'PSI':<8} {'Status':<15}")
    print("-" * 70)
    for name, f in report["features"].items():
        stat_val = f.get("ks_statistic") if f.get("ks_statistic") is not None else f.get("chi2_statistic", 0.0)
        pval_str = f"{f['p_value']:.4e}" if f['p_value'] is not None else "N/A"
        psi_str = f"{f['psi']:.4f}" if f['psi'] is not None else "N/A"
        print(f"{name:<30} {f['type']:<12} {stat_val:<10.4f} {pval_str:<12} {psi_str:<8} {f['status']:<15}")
    print("=" * 70)

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run KS-test and PSI drift detection on incoming logs.")
    parser.add_argument("--reference", type=str, default="data/raw/transactions.csv", help="Path to reference baseline CSV")
    parser.add_argument("--current", type=str, default="monitoring/logs.csv", help="Path to incoming logs CSV")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--format", type=str, default="both", choices=["json", "html", "both"], help="Report output format")
    parser.add_argument("--output_dir", type=str, default="monitoring/reports", help="Output directory for reports")
    args = parser.parse_args()

    run_drift_analysis_cli(
        reference_path=args.reference,
        current_path=args.current,
        config_path=args.config,
        output_format=args.format,
        output_dir=args.output_dir
    )
