"""
Model Performance Tracker & Delayed Ground-Truth Evaluation.
Simulates delayed label arrivals (chargebacks / fraud disputes) and computes
rolling time-window performance metrics (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC),
persisting historical results to monitoring/performance_history.csv.
"""

import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from src.config import Config, load_config
from src.predict import FraudPredictor

DEFAULT_HISTORY_PATH = PROJECT_ROOT / "monitoring" / "performance_history.csv"


def simulate_delayed_labels(
    df: pd.DataFrame,
    target_col: str = "is_fraud",
    timestamp_col: str = "timestamp",
    mean_delay_days: float = 7.0,
    std_delay_days: float = 3.0,
    random_seed: int = 42
) -> pd.DataFrame:
    """
    Simulates real-world delayed ground truth arrival (e.g. bank chargebacks / disputes).
    Adds 'ground_truth_label' and 'label_arrival_timestamp' columns.
    """
    np.random.seed(random_seed)
    df_out = df.copy()

    if timestamp_col not in df_out.columns:
        # Generate synthetic timestamps if missing
        start = datetime(2026, 1, 1, 0, 0, 0)
        df_out[timestamp_col] = [start + timedelta(hours=i*2) for i in range(len(df_out))]
    
    df_out[timestamp_col] = pd.to_datetime(df_out[timestamp_col])

    # Legitimate transactions confirmed within 1-2 days
    # Fraud chargebacks arrive with 3-21 days delay
    delays_hours = []
    for _, row in df_out.iterrows():
        is_fraud = row.get(target_col, 0)
        if is_fraud == 1:
            delay_days = max(1.0, np.random.normal(mean_delay_days, std_delay_days))
        else:
            delay_days = max(0.5, np.random.exponential(scale=1.5))
        delays_hours.append(timedelta(hours=float(delay_days * 24.0)))

    df_out["label_arrival_timestamp"] = df_out[timestamp_col] + pd.Series(delays_hours, index=df_out.index)
    df_out["ground_truth"] = df_out[target_col].astype(int)

    return df_out


class PerformanceTracker:
    """
    Tracks and computes model evaluation metrics across rolling time windows.
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        config_path: str = "config.yaml",
        history_path: Union[str, Path] = DEFAULT_HISTORY_PATH,
        baseline_f1: float = 0.95,
        degradation_threshold: float = 0.10
    ):
        self.config = config or load_config(config_path)
        self.history_path = Path(history_path)
        self.baseline_f1 = baseline_f1
        self.degradation_threshold = degradation_threshold

    def compute_window_metrics(
        self,
        df_window: pd.DataFrame,
        y_true_col: str = "ground_truth",
        y_prob_col: str = "fraud_probability",
        y_pred_col: Optional[str] = "is_fraud_prediction",
        threshold: float = 0.50,
        window_label: str = "custom"
    ) -> Dict[str, Any]:
        """
        Compute full classification performance metrics for a single time window.
        """
        if len(df_window) == 0:
            return {}

        y_true = df_window[y_true_col].values.astype(int)
        
        # Probabilities
        if y_prob_col in df_window.columns:
            y_probs = df_window[y_prob_col].values.astype(float)
        else:
            y_probs = None

        # Binary Predictions
        if y_pred_col and y_pred_col in df_window.columns:
            y_pred = df_window[y_pred_col].values.astype(int)
        elif y_probs is not None:
            y_pred = (y_probs >= threshold).astype(int)
        else:
            raise ValueError("Either prediction column or probability column must be provided.")

        total_samples = len(y_true)
        true_fraud_count = int(y_true.sum())
        predicted_fraud_count = int(y_pred.sum())
        fraud_rate_pct = round((true_fraud_count / total_samples) * 100.0, 3)

        # Basic metrics
        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))

        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]

        # ROC-AUC and PR-AUC (requires both classes)
        has_both_classes = len(np.unique(y_true)) > 1
        if has_both_classes and y_probs is not None:
            try:
                roc_auc = float(roc_auc_score(y_true, y_probs))
            except Exception:
                roc_auc = np.nan
            try:
                pr_auc = float(average_precision_score(y_true, y_probs))
            except Exception:
                pr_auc = np.nan
        else:
            roc_auc = 1.0 if (true_fraud_count == 0 and predicted_fraud_count == 0) else np.nan
            pr_auc = 1.0 if (true_fraud_count == 0 and predicted_fraud_count == 0) else np.nan

        # Performance Status Assessment
        if f1 < (self.baseline_f1 - self.degradation_threshold):
            status = "DEGRADED"
        elif f1 < self.baseline_f1:
            status = "WARNING"
        else:
            status = "OPTIMAL"

        metrics = {
            "window": window_label,
            "sample_count": total_samples,
            "true_fraud_count": true_fraud_count,
            "predicted_fraud_count": predicted_fraud_count,
            "fraud_rate_pct": fraud_rate_pct,
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else None,
            "pr_auc": round(pr_auc, 4) if not np.isnan(pr_auc) else None,
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn,
            "status": status
        }
        return metrics

    def compute_rolling_performance(
        self,
        df: pd.DataFrame,
        window_size: str = "7D",
        step_size: str = "1D",
        timestamp_col: str = "timestamp",
        y_true_col: str = "ground_truth",
        y_prob_col: str = "fraud_probability",
        y_pred_col: Optional[str] = "is_fraud_prediction",
        threshold: float = 0.50
    ) -> pd.DataFrame:
        """
        Computes performance metrics over rolling time windows.
        window_size: e.g. '1D' (daily), '7D' (weekly), '14D'
        """
        df_sorted = df.copy()
        df_sorted[timestamp_col] = pd.to_datetime(df_sorted[timestamp_col])
        df_sorted = df_sorted.sort_values(by=timestamp_col).reset_index(drop=True)

        min_time = df_sorted[timestamp_col].min()
        max_time = df_sorted[timestamp_col].max()

        window_td = pd.to_timedelta(window_size)
        step_td = pd.to_timedelta(step_size)

        current_start = min_time
        records = []

        while current_start + window_td <= max_time + step_td:
            current_end = current_start + window_td
            mask = (df_sorted[timestamp_col] >= current_start) & (df_sorted[timestamp_col] < current_end)
            df_sub = df_sorted[mask]

            if len(df_sub) >= 5: # Minimum samples required to compute window statistics
                w_label = f"{current_start.strftime('%Y-%m-%d')} to {current_end.strftime('%Y-%m-%d')}"
                w_metrics = self.compute_window_metrics(
                    df_sub,
                    y_true_col=y_true_col,
                    y_prob_col=y_prob_col,
                    y_pred_col=y_pred_col,
                    threshold=threshold,
                    window_label=w_label
                )
                w_metrics["window_start"] = current_start.strftime("%Y-%m-%d %H:%M:%S")
                w_metrics["window_end"] = current_end.strftime("%Y-%m-%d %H:%M:%S")
                records.append(w_metrics)

            current_start += step_td

        if not records:
            # Fallback: compute entire dataset as a single window
            w_metrics = self.compute_window_metrics(
                df_sorted,
                y_true_col=y_true_col,
                y_prob_col=y_prob_col,
                y_pred_col=y_pred_col,
                threshold=threshold,
                window_label="all_time"
            )
            w_metrics["window_start"] = min_time.strftime("%Y-%m-%d %H:%M:%S")
            w_metrics["window_end"] = max_time.strftime("%Y-%m-%d %H:%M:%S")
            records.append(w_metrics)

        res_df = pd.DataFrame(records)
        return res_df

    def log_performance_history(
        self,
        metrics_df: pd.DataFrame,
        output_path: Optional[Union[str, Path]] = None
    ) -> Path:
        """
        Appends or updates calculated rolling metrics in monitoring/performance_history.csv.
        """
        save_path = Path(output_path or self.history_path)
        os.makedirs(save_path.parent, exist_ok=True)

        if save_path.exists():
            existing_df = pd.read_csv(save_path)
            # Combine and deduplicate based on window_start and window_end
            combined_df = pd.concat([existing_df, metrics_df], ignore_index=True)
            if "window_start" in combined_df.columns and "window_end" in combined_df.columns:
                combined_df = combined_df.drop_duplicates(subset=["window_start", "window_end"], keep="last")
            combined_df.to_csv(save_path, index=False)
            print(f"[Performance Tracker] Updated performance history -> '{save_path}' (Total entries: {len(combined_df)})")
        else:
            metrics_df.to_csv(save_path, index=False)
            print(f"[Performance Tracker] Created performance history -> '{save_path}' (Total entries: {len(metrics_df)})")

        return save_path


def run_tracker_pipeline(
    input_data_path: str = "data/raw/transactions.csv",
    window: str = "7D",
    step: str = "3D",
    history_output: str = "monitoring/performance_history.csv",
    config_path: str = "config.yaml"
) -> pd.DataFrame:
    """
    End-to-end execution:
    1. Loads dataset and scores predictions with trained model.
    2. Simulates delayed ground-truth arrival.
    3. Calculates rolling performance (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC).
    4. Persists to monitoring/performance_history.csv.
    """
    config = load_config(config_path)
    predictor = FraudPredictor(config)
    tracker = PerformanceTracker(config=config, history_path=history_output)

    print(f"\n[Performance Tracker] Loading transactions from '{input_data_path}'...")
    df_raw = pd.read_csv(input_data_path)

    # 1. Generate model predictions
    print("[Performance Tracker] Scoring transactions with trained XGBoost model...")
    df_scored = predictor.predict_batch(df_raw)

    # 2. Simulate delayed ground-truth labels
    print("[Performance Tracker] Simulating delayed ground-truth label arrivals (disputes/chargebacks)...")
    df_labeled = simulate_delayed_labels(df_scored, target_col=config.target_col, timestamp_col="timestamp")

    # 3. Compute rolling window metrics
    print(f"[Performance Tracker] Computing rolling performance metrics (Window: {window}, Step: {step})...")
    metrics_df = tracker.compute_rolling_performance(
        df_labeled,
        window_size=window,
        step_size=step,
        timestamp_col="timestamp",
        y_true_col="ground_truth",
        y_prob_col="fraud_probability",
        y_pred_col="is_fraud_prediction",
        threshold=config.default_threshold
    )

    # 4. Save to CSV
    tracker.log_performance_history(metrics_df, output_path=history_output)

    # 5. Display Summary Table
    print("\n" + "=" * 80)
    print("                 ROLLING WINDOW PERFORMANCE HISTORY SUMMARY                 ")
    print("=" * 80)
    display_cols = ["window", "sample_count", "true_fraud_count", "precision", "recall", "f1_score", "roc_auc", "status"]
    available_cols = [c for c in display_cols if c in metrics_df.columns]
    print(metrics_df[available_cols].to_string(index=False))
    print("=" * 80)

    return metrics_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Track rolling ML performance with delayed ground truth.")
    parser.add_argument("--input", type=str, default="data/raw/transactions.csv", help="Input transactions CSV")
    parser.add_argument("--window", type=str, default="7D", help="Rolling time window size (e.g. 1D, 7D, 14D)")
    parser.add_argument("--step", type=str, default="3D", help="Step interval between windows (e.g. 1D, 3D, 7D)")
    parser.add_argument("--output", type=str, default="monitoring/performance_history.csv", help="Output history CSV path")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    run_tracker_pipeline(
        input_data_path=args.input,
        window=args.window,
        step=args.step,
        history_output=args.output,
        config_path=args.config
    )
