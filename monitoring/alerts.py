"""
Alerting and Notification Engine for ML Pipeline.
Evaluates drift scores and rolling performance metrics against configurable thresholds.
When breaches occur, writes formatted incident alerts to monitoring/alerts.log and
optionally dispatches notifications via Slack/Teams webhooks or email.
Can run as a one-shot check or a recurring scheduled monitoring daemon.
"""

import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import time
import argparse
from datetime import datetime
from typing import Dict, Any, List, Optional
import requests
import pandas as pd

from src.config import Config, load_config
from monitoring.drift_detection import DriftDetector
from monitoring.performance_tracker import DEFAULT_HISTORY_PATH, PerformanceTracker


class AlertManager:
    """
    Evaluates ML system health and dispatches threshold breach alerts.
    """

    def __init__(self, config: Optional[Config] = None, config_path: str = "config.yaml", webhook_url: Optional[str] = None):
        self.config = config or load_config(config_path)
        self.alert_cfg = self.config.alert_params
        self.log_path = Path(self.config.alert_log_path)
        self.webhook_url = webhook_url or self.config.alert_webhook_url
        self.thresholds = self.config.alert_thresholds

        # Ensure directory exists for alerts.log
        os.makedirs(self.log_path.parent, exist_ok=True)

    def write_alert_log(self, level: str, category: str, message: str, details: Optional[Dict[str, Any]] = None):
        """
        Append timestamped alert entry to monitoring/alerts.log.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_line = f"[{timestamp}] [{level.upper():<8}] [{category:<14}] {message}"
        if details:
            log_line += f" | Details: {json.dumps(details)}"
        
        with open(str(self.log_path), "a", encoding="utf-8") as f:
            f.write(log_line + "\n")
        
        # Also print to stdout
        prefix = "[CRITICAL]" if level.upper() == "CRITICAL" else ("[WARNING]" if level.upper() == "WARNING" else "[INFO]")
        print(f"{prefix} {log_line}")

    def send_webhook_notification(self, level: str, title: str, breaches: List[Dict[str, Any]]) -> bool:
        """
        Send notification payload to Slack/Discord/Teams or generic webhook.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        color = "#ef4444" if level == "CRITICAL" else "#f59e0b"
        emoji = ":rotating_light:" if level == "CRITICAL" else ":warning:"

        # Format breach list for message
        breach_lines = "\n".join([f"• *[{b['category']}]* {b['message']}" for b in breaches])

        payload = {
            "text": f"{emoji} *ML Pipeline Incident Alert: {title}* [{level}]\n*Timestamp:* {timestamp}\n{breach_lines}",
            "attachments": [
                {
                    "color": color,
                    "title": f"Incident Summary - {level}",
                    "fields": [
                        {"title": "Category", "value": b.get("category", "N/A"), "short": True}
                        for b in breaches[:4]
                    ],
                    "footer": "Fraud ML Pipeline Monitor • Ayaz Athar MLOps",
                    "ts": int(time.time())
                }
            ]
        }

        if not self.webhook_url:
            self.write_alert_log("INFO", "WEBHOOK", f"Simulated Webhook Dispatch for '{title}' (No webhook_url configured)")
            return True

        try:
            resp = requests.post(self.webhook_url, json=payload, timeout=5)
            if resp.status_code in [200, 204]:
                self.write_alert_log("INFO", "WEBHOOK", f"Successfully dispatched webhook alert to {self.webhook_url}")
                return True
            else:
                self.write_alert_log("WARNING", "WEBHOOK", f"Webhook dispatch returned HTTP {resp.status_code}: {resp.text}")
                return False
        except Exception as e:
            self.write_alert_log("WARNING", "WEBHOOK", f"Failed to send webhook notification: {str(e)}")
            return False

    def evaluate_drift(self, drift_report: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Inspect drift report against configured thresholds.
        """
        breaches = []
        features = drift_report.get("features", {})
        summary = drift_report.get("summary", {})

        max_psi_thresh = self.thresholds.get("max_feature_psi", 0.25)
        max_share_thresh = self.thresholds.get("max_dataset_drift_share", 0.33)

        # 1. Individual Feature PSI Breaches
        for feat_name, f in features.items():
            psi = f.get("psi", 0.0)
            status = f.get("status", "NO_DRIFT")
            p_val = f.get("p_value", 1.0)

            if psi >= max_psi_thresh or status == "DRIFT_DETECTED":
                breaches.append({
                    "category": "DATA_DRIFT",
                    "level": "CRITICAL",
                    "feature": feat_name,
                    "message": f"Feature '{feat_name}' breached PSI threshold (PSI: {psi:.4f} >= {max_psi_thresh:.2f}, p-val: {p_val:.4e})",
                    "details": {"psi": psi, "p_value": p_val, "test_used": f.get("test_used")}
                })
            elif psi >= 0.10 or status == "WARNING":
                breaches.append({
                    "category": "DATA_DRIFT",
                    "level": "WARNING",
                    "feature": feat_name,
                    "message": f"Feature '{feat_name}' has moderate distribution shift (PSI: {psi:.4f})",
                    "details": {"psi": psi}
                })

        # 2. Overall Dataset Drift Share
        drift_share = summary.get("drift_share_pct", 0.0) / 100.0
        if drift_share >= max_share_thresh:
            breaches.append({
                "category": "DATASET_DRIFT",
                "level": "CRITICAL",
                "message": f"Dataset-level drift alert! {summary.get('drift_share_pct')}% of features drifted (Limit: {max_share_thresh*100:.0f}%)",
                "details": summary
            })

        return breaches

    def evaluate_performance(self, perf_df: Optional[pd.DataFrame] = None) -> List[Dict[str, Any]]:
        """
        Inspect rolling performance metrics against baseline thresholds.
        """
        breaches = []
        if perf_df is None or perf_df.empty:
            if DEFAULT_HISTORY_PATH.exists():
                perf_df = pd.read_csv(DEFAULT_HISTORY_PATH)
            else:
                return breaches

        if perf_df.empty:
            return breaches

        latest_window = perf_df.iloc[-1]
        
        min_f1 = self.thresholds.get("min_f1_score", 0.92)
        min_rec = self.thresholds.get("min_recall", 0.90)
        min_prec = self.thresholds.get("min_precision", 0.85)
        min_roc = self.thresholds.get("min_roc_auc", 0.95)

        w_name = latest_window.get("window", "latest")
        f1 = float(latest_window.get("f1_score", 1.0))
        rec = float(latest_window.get("recall", 1.0))
        prec = float(latest_window.get("precision", 1.0))
        roc = float(latest_window.get("roc_auc", 1.0)) if pd.notna(latest_window.get("roc_auc")) else 1.0

        # Check F1
        if f1 < min_f1:
            breaches.append({
                "category": "PERFORMANCE",
                "level": "CRITICAL" if f1 < (min_f1 - 0.05) else "WARNING",
                "metric": "f1_score",
                "message": f"F1-Score ({f1:.4f}) dropped below threshold ({min_f1:.2f}) in window [{w_name}]",
                "details": {"f1_score": f1, "threshold": min_f1}
            })

        # Check Recall (Catch Rate)
        if rec < min_rec:
            breaches.append({
                "category": "PERFORMANCE",
                "level": "CRITICAL",
                "metric": "recall",
                "message": f"Fraud Catch Rate / Recall ({rec*100:.1f}%) dropped below SLA ({min_rec*100:.0f}%) in window [{w_name}]",
                "details": {"recall": rec, "threshold": min_rec}
            })

        # Check Precision
        if prec < min_prec:
            breaches.append({
                "category": "PERFORMANCE",
                "level": "WARNING",
                "metric": "precision",
                "message": f"Precision ({prec*100:.1f}%) dropped below threshold ({min_prec*100:.0f}%) in window [{w_name}]",
                "details": {"precision": prec, "threshold": min_prec}
            })

        # Check ROC-AUC
        if roc < min_roc:
            breaches.append({
                "category": "PERFORMANCE",
                "level": "WARNING",
                "metric": "roc_auc",
                "message": f"ROC-AUC ({roc:.4f}) dropped below threshold ({min_roc:.2f}) in window [{w_name}]",
                "details": {"roc_auc": roc, "threshold": min_roc}
            })

        return breaches

    def run_check(self, simulate_breach: bool = False) -> Dict[str, Any]:
        """
        Execute full monitoring health check:
        1. Runs drift detection.
        2. Evaluates rolling performance.
        3. Identifies threshold breaches.
        4. Logs to monitoring/alerts.log and triggers notifications if breached.
        """
        print("\n" + "=" * 70)
        print(f"             RUNNING SCHEDULED MLOPS ALERT MONITOR CHECK             ")
        print(f"                     {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}                    ")
        print("=" * 70)

        # 1. Run Drift Detection
        ref_df = pd.read_csv(self.config.raw_data_path)
        log_csv = PROJECT_ROOT / "monitoring" / "logs.csv"
        
        if log_csv.exists() and os.path.getsize(str(log_csv)) > 50:
            curr_df = pd.read_csv(log_csv)
        else:
            curr_df = ref_df.sample(n=50, random_state=42)

        if simulate_breach:
            # Artificially inject severe drift in amount & distance
            curr_df = curr_df.copy()
            curr_df["amount"] = curr_df["amount"] * 8.5 + 500.0
            curr_df["distance_from_home"] = curr_df["distance_from_home"] * 12.0 + 300.0

        detector = DriftDetector(config=self.config)
        drift_report = detector.run_detection(ref_df, curr_df)

        # 2. Check for breaches
        all_breaches: List[Dict[str, Any]] = []
        drift_breaches = self.evaluate_drift(drift_report)
        all_breaches.extend(drift_breaches)

        # Performance evaluation
        if simulate_breach:
            # Artificially simulate degraded F1
            fake_perf = pd.DataFrame([{
                "window": "2026-04-01 to 2026-04-08",
                "sample_count": 500,
                "true_fraud_count": 25,
                "f1_score": 0.7820,
                "recall": 0.7200,
                "precision": 0.8550,
                "roc_auc": 0.8950,
                "status": "DEGRADED"
            }])
            perf_breaches = self.evaluate_performance(fake_perf)
        else:
            perf_breaches = self.evaluate_performance()
        
        all_breaches.extend(perf_breaches)

        # 3. Incident Classification & Action
        has_critical = any(b["level"] == "CRITICAL" for b in all_breaches)
        has_warning = any(b["level"] == "WARNING" for b in all_breaches)

        if has_critical:
            overall_severity = "CRITICAL"
        elif has_warning:
            overall_severity = "WARNING"
        else:
            overall_severity = "HEALTHY"

        if all_breaches:
            print(f"\n[ALERT] {len(all_breaches)} Threshold Breach(es) Detected! Severity: {overall_severity}")
            for b in all_breaches:
                self.write_alert_log(
                    level=b["level"],
                    category=b["category"],
                    message=b["message"],
                    details=b.get("details")
                )
            
            # Send Notification
            self.send_webhook_notification(
                level=overall_severity,
                title="Threshold Breach Alert",
                breaches=all_breaches
            )
        else:
            msg = "All data drift and model performance metrics are within normal parameters."
            self.write_alert_log("INFO", "HEALTH_CHECK", msg)
            print("[HEALTHY] System Status: OK. No threshold breaches detected.")

        return {
            "timestamp": datetime.now().isoformat(),
            "status": overall_severity,
            "total_breaches": len(all_breaches),
            "breaches": all_breaches
        }


def run_alert_daemon(
    interval_seconds: int = 10,
    max_iterations: Optional[int] = None,
    simulate_breach: bool = False,
    webhook_url: Optional[str] = None
):
    """
    Scheduled job daemon simulation (while-loop runner).
    """
    manager = AlertManager(webhook_url=webhook_url)
    iteration = 0

    print(f"[Alert Daemon] Starting periodic monitoring loop (Interval: {interval_seconds}s)...")
    print(f"[Alert Daemon] Press Ctrl+C to terminate.\n")

    try:
        while True:
            iteration += 1
            print(f"\n--- [Iteration {iteration}] ---")
            
            # Injects simulated breach on iteration 2 if simulate_breach is True
            should_breach = simulate_breach and (iteration % 2 == 0)
            manager.run_check(simulate_breach=should_breach)

            if max_iterations and iteration >= max_iterations:
                print(f"\n[Alert Daemon] Reached maximum iterations ({max_iterations}). Exiting cleanly.")
                break

            time.sleep(interval_seconds)
    except KeyboardInterrupt:
        print("\n[Alert Daemon] Monitoring daemon stopped by user.")


def main():
    parser = argparse.ArgumentParser(description="ML Pipeline Drift & Performance Alerting System.")
    parser.add_argument("--once", action="store_true", help="Run a single health check and exit")
    parser.add_argument("--loop", action="store_true", help="Run as periodic while-loop daemon")
    parser.add_argument("--interval", type=int, default=10, help="Check interval in seconds for loop mode")
    parser.add_argument("--iterations", type=int, default=3, help="Max iterations for loop mode (default: 3 for demo)")
    parser.add_argument("--simulate-breach", action="store_true", help="Inject artificial drift and performance breach")
    parser.add_argument("--webhook-url", type=str, default=None, help="Webhook URL for Slack/Teams alerts")
    args = parser.parse_args()

    if args.once or (not args.loop and not args.simulate_breach):
        manager = AlertManager(webhook_url=args.webhook_url)
        manager.run_check(simulate_breach=args.simulate_breach)
    else:
        run_alert_daemon(
            interval_seconds=args.interval,
            max_iterations=args.iterations,
            simulate_breach=args.simulate_breach,
            webhook_url=args.webhook_url
        )


if __name__ == "__main__":
    main()
