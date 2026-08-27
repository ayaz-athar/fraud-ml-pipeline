"""
Model Evaluation Utilities.
Comprehensive performance metrics for highly imbalanced classification,
including PR-AUC, ROC-AUC, F1, Confusion Matrix, and Optimal Decision Threshold search.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from typing import Dict, Any, Tuple
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    metric: str = "f1",
    num_steps: int = 100
) -> Tuple[float, float]:
    """
    Search for optimal decision threshold maximizing target metric (e.g. F1).
    """
    thresholds = np.linspace(0.01, 0.99, num_steps)
    best_thresh = 0.50
    best_score = -1.0

    for thresh in thresholds:
        preds = (y_probs >= thresh).astype(int)
        if metric == "f1":
            score = f1_score(y_true, preds, zero_division=0)
        elif metric == "precision":
            score = precision_score(y_true, preds, zero_division=0)
        elif metric == "recall":
            score = recall_score(y_true, preds, zero_division=0)
        else:
            raise ValueError(f"Unsupported metric for threshold search: {metric}")

        if score > best_score:
            best_score = score
            best_thresh = thresh

    return float(best_thresh), float(best_score)


def evaluate_model(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float = 0.50
) -> Dict[str, Any]:
    """
    Compute full evaluation metrics for fraud classification.
    """
    y_true = np.asarray(y_true)
    y_probs = np.asarray(y_probs)
    y_pred = (y_probs >= threshold).astype(int)

    # Imbalanced classification primary metrics
    pr_auc = float(average_precision_score(y_true, y_probs))
    roc_auc = float(roc_auc_score(y_true, y_probs))
    
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    opt_thresh, opt_f1 = find_optimal_threshold(y_true, y_probs, metric="f1")

    report_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    metrics = {
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "f1_at_default_thresh": round(f1, 4),
        "precision_at_default_thresh": round(prec, 4),
        "recall_at_default_thresh": round(rec, 4),
        "threshold_used": round(threshold, 4),
        "optimal_threshold_f1": round(opt_thresh, 4),
        "optimal_f1_score": round(opt_f1, 4),
        "confusion_matrix": {
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp
        },
        "classification_report": report_dict
    }

    return metrics


def print_evaluation_summary(metrics: Dict[str, Any]):
    """Pretty-print evaluation summary to console."""
    print("=" * 60)
    print("           MODEL EVALUATION SUMMARY (TEST SET)           ")
    print("=" * 60)
    print(f"PR-AUC (Avg Precision) : {metrics['pr_auc']:.4f}  <-- Primary Metric for Imbalanced Data")
    print(f"ROC-AUC                : {metrics['roc_auc']:.4f}")
    print(f"Decision Threshold     : {metrics['threshold_used']:.2f}")
    print(f"Precision              : {metrics['precision_at_default_thresh']:.4f}")
    print(f"Recall (Catch Rate)    : {metrics['recall_at_default_thresh']:.4f}")
    print(f"F1-Score               : {metrics['f1_at_default_thresh']:.4f}")
    print("-" * 60)
    print(f"Optimal Threshold (F1) : {metrics['optimal_threshold_f1']:.2f} (Yields F1: {metrics['optimal_f1_score']:.4f})")
    print("-" * 60)
    cm = metrics["confusion_matrix"]
    print("Confusion Matrix:")
    print(f"  [TN: {cm['true_negatives']:5d} | FP: {cm['false_positives']:5d}]")
    print(f"  [FN: {cm['false_negatives']:5d} | TP: {cm['true_positives']:5d}]")
    print("=" * 60)
